"""Extract PhysicalAI-AV LiDAR into the NCore-format native range images + lidar JSON.

Mirrors ``extract_ncore_lidar.py`` but for the FULL PhysicalAI dataset (HF parquet + draco
in ~30 GB chunk zips, read via :class:`PhysicalAIClip` — NO SDK). For each of OUR corpus
clips it re-derives the SAME 57-frame / 12 fps windows as ``extract_ncore_clips.py`` (so
stems align with the RGB precompute) and, for each **kept** window, writes:

  <tree>/train/.precomputed/lidar_range_images/<stem>.pt   (T, 3, 128, 1024) native fp16
  physicalai_clips[_balanced]_train_lidar.json entry        (T_ego_lidar, T_ego0_ego, ...)

Only OUR windows are built (``--classes_json`` = physicalai_balanced_classes.json, the 900k
kept stems across both trees) — we never compute LiDAR for windows we discarded. Each clip's
LiDAR lives in a chunk zip that is TRANSIENT (the colleague strips+deletes it), so we race:
only clips whose chunk zip is present now are processed, restrict with ``--chunks`` for a pilot.

Clips route to the correct tree automatically: a uuid in ``physicalai_balanced_split.json`` is a
NEW clip -> physicalai_clips_balanced; otherwise it is a reuse clip -> physicalai_clips.

Draco decode is CPU-bound (~40 s/clip single-threaded), so ``--workers N`` runs N clips in
parallel per node (Linux fork; workers inherit the read-only maps). Each clip is independent
(writes its own .pt, returns its JSON entries), so this scales ~linearly with cores.

Run inside physicalai_venv (needs ``ml Python/3.11.5-GCCcore-13.2.0`` for libffi/scipy).
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.physicalai_io import FRONT_WIDE, LIDAR_TOP, PhysicalAIClip  # noqa: E402
from src.range_image import RangeImageConfig, save_ring_lut, sweep_to_range_tensor  # noqa: E402

PAI_RING_LUT = REPO_ROOT / "src" / "physicalai_lidar_ring_lut.npz"
H_NATIVE = 128
W = 1024
STEM_RX = re.compile(r"physicalai-pai_(.+)_clip(\d+)$")

# ---- read-only state shared with fork()ed workers (set in main before the Pool) ----
_KEEP: dict = {}
_U2CHUNK: dict = {}
_BAL: set = set()
_CFG: dict = {}


def resample_indices(ts_us: np.ndarray, fps: float) -> np.ndarray:
    t0, t1 = float(ts_us[0]), float(ts_us[-1])
    dt = 1e6 / fps
    ticks = np.arange(t0, t1 + 1e-3, dt)
    pos = np.clip(np.searchsorted(ts_us, ticks), 1, len(ts_us) - 1)
    take_left = (ticks - ts_us[pos - 1]) <= (ts_us[pos] - ticks)
    return np.where(take_left, pos - 1, pos).astype(np.int64)


def windows(seq: np.ndarray, clip_frames: int, step: int) -> list[np.ndarray]:
    out, start = [], 0
    while start + clip_frames <= len(seq):
        out.append(seq[start:start + clip_frames])
        start += step
    return out


def nearest_indices(query_ts: np.ndarray, ref_ts: np.ndarray) -> np.ndarray:
    pos = np.clip(np.searchsorted(ref_ts, query_ts), 1, len(ref_ts) - 1)
    take_left = (query_ts - ref_ts[pos - 1]) <= (ref_ts[pos] - query_ts)
    return np.where(take_left, pos - 1, pos).astype(np.int64)


def present_chunks(lidar_dir: Path) -> set:
    out = set()
    for f in lidar_dir.glob(f"{LIDAR_TOP}.chunk_*.zip"):
        m = re.search(r"chunk_(\d+)\.zip$", f.name)
        if m:
            out.add(int(m.group(1)))
    return out


def _process_clip(uuid: str):
    """Worker: build native range images + JSON entries for ONE clip's kept windows.
    Returns (tree, entries, n_windows, n_skipped, status). Reads the module globals set in main."""
    cfg = _CFG
    tree = "balanced" if uuid in _BAL else "original"
    out_root = cfg["out_b"] if tree == "balanced" else cfg["out_o"]
    pre = out_root / "train" / ".precomputed" / "lidar_range_images"
    pre.mkdir(parents=True, exist_ok=True)
    try:
        clip = PhysicalAIClip(uuid, cfg["data_root"], camera_id=cfg["camera"],
                              lidar_id=cfg["lidar"], chunk=_U2CHUNK[uuid])
        rgb_ts = clip.timestamps_us()
        lidar_ts = clip.lidar_timestamps_us()          # triggers the zip read
        row_of_ring, _ = clip.lidar_ring_lut()
        T_ego_lidar = clip.T_ego_lidar()
    except Exception as e:  # noqa: BLE001
        return (tree, [], 0, 0, "no_lidar" if "chunk zip absent" in repr(e) else f"fail:{repr(e)[:120]}")

    resampled = resample_indices(rgb_ts, cfg["fps"])
    wins = windows(resampled, cfg["clip_frames"], cfg["step"])
    scene_name = f"physicalai-pai_{uuid}"
    keep_idxs = _KEEP[uuid]
    ri_cache: dict = {}

    def native_ri(li: int):
        t = ri_cache.get(li)
        if t is None:
            t = sweep_to_range_tensor(clip.lidar_points(li), row_of_ring, cfg["ricfg"], upsample=False)
            ri_cache[li] = t
        return t

    entries, n_win, n_skip = [], 0, 0
    for clip_idx, win in enumerate(wins):
        if clip_idx not in keep_idxs:
            continue
        stem = f"{scene_name}_clip{clip_idx:03d}"
        out_path = pre / f"{stem}.pt"
        rgb_win_ts = rgb_ts[win]
        lidar_idx = nearest_indices(rgb_win_ts, lidar_ts)
        T_w0_inv = np.linalg.inv(clip.T_world_rig(np.array([win[0]]))[0])
        T_ego0_ego = T_w0_inv @ clip.T_world_rig_at_lidar(lidar_idx)
        if out_path.exists() and not cfg["overwrite"]:
            n_skip += 1
        else:
            seq = torch.stack([native_ri(int(i)) for i in lidar_idx], dim=0)
            torch.save({"range_image": seq.to(cfg["out_dtype"]).contiguous(),
                        "num_frames": int(seq.shape[0]), "height": H_NATIVE, "width": W,
                        "fps": float(cfg["fps"])}, out_path)
        entries.append({
            "scene_name": scene_name, "clip_idx": clip_idx, "num_frames": int(len(win)),
            "lidar_timestamps": lidar_ts[lidar_idx].astype(np.int64).tolist(),
            "dt_us": (rgb_win_ts - lidar_ts[lidar_idx]).astype(np.int64).tolist(),
            "T_ego_lidar": T_ego_lidar.tolist(),
            "T_ego0_ego": [T.astype(np.float64).tolist() for T in T_ego0_ego],
            "dataset": "physicalai",
        })
        n_win += 1
    return (tree, entries, n_win, n_skip, "ok")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--classes_json", type=Path, required=True, help="physicalai_balanced_classes.json (900k kept stems).")
    p.add_argument("--split_json", type=Path, required=True, help="physicalai_split.json (uuid->chunk).")
    p.add_argument("--balanced_split_json", type=Path, required=True, help="physicalai_balanced_split.json (routing).")
    p.add_argument("--out_root_original", type=Path, required=True)
    p.add_argument("--out_root_balanced", type=Path, required=True)
    p.add_argument("--camera", type=str, default=FRONT_WIDE)
    p.add_argument("--lidar", type=str, default=LIDAR_TOP)
    p.add_argument("--clip_duration", type=float, default=4.75)
    p.add_argument("--overlap", type=float, default=3.0)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--save_dtype", type=str, default="float16", choices=["float16", "float32"])
    p.add_argument("--chunks", type=str, default=None, help="Comma list of chunk numbers (pilot).")
    p.add_argument("--shard", type=str, default=None, help="'i/N': process clip k iff k %% N == i.")
    p.add_argument("--json_suffix", type=str, default="")
    p.add_argument("--workers", type=int, default=1, help="clips processed in parallel per node (fork).")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_clips", type=int, default=None)
    args = p.parse_args()

    global _KEEP, _U2CHUNK, _BAL, _CFG
    lidar_dir = args.data_root / "lidar" / args.lidar

    keep = defaultdict(set)
    for s in json.load(open(args.classes_json))["by_split"]["train"]:
        m = STEM_RX.match(s)
        if m:
            keep[m.group(1)].add(int(m.group(2)))
    _KEEP = keep
    print(f"[*] kept clips: {len(keep)}  windows: {sum(len(v) for v in keep.values())}")

    for k, v in json.load(open(args.balanced_split_json))["by_clip"].items():
        _U2CHUNK[v["uuid"]] = v["chunk"]; _BAL.add(v["uuid"])
    for k, v in json.load(open(args.split_json))["by_clip"].items():
        _U2CHUNK.setdefault(v["uuid"], v["chunk"])

    have = present_chunks(lidar_dir)
    pilot = set(int(c) for c in args.chunks.split(",")) if args.chunks else None
    todo = []
    for u in sorted(keep):
        c = _U2CHUNK.get(u)
        if c is None or c not in have or (pilot is not None and c not in pilot):
            continue
        todo.append(u)
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        todo = [u for k, u in enumerate(todo) if k % sn == si]
    if args.max_clips:
        todo = todo[: args.max_clips]
    print(f"[*] clips to process (present{' + pilot' if pilot else ''}): {len(todo)}  workers={args.workers}")

    _CFG = {
        "data_root": args.data_root, "camera": args.camera, "lidar": args.lidar,
        "fps": args.fps, "clip_frames": int(args.clip_duration * args.fps),
        "step": int((args.clip_duration - args.overlap) * args.fps),
        "out_o": args.out_root_original, "out_b": args.out_root_balanced,
        "out_dtype": torch.float16 if args.save_dtype == "float16" else torch.float32,
        "overwrite": args.overwrite, "ricfg": RangeImageConfig(H_native=H_NATIVE, H_up=256, W=W),
    }

    # Freeze the ring LUT once (from the first loadable clip) for downstream ray_geom(lidar)/rabeam.
    if not PAI_RING_LUT.exists():
        for u in todo:
            try:
                ror, eor = PhysicalAIClip(u, args.data_root, camera_id=args.camera,
                                          lidar_id=args.lidar, chunk=_U2CHUNK[u]).lidar_ring_lut()
                save_ring_lut(ror, eor, PAI_RING_LUT)
                print(f"[*] froze ring LUT ({len(eor)} rows, elev "
                      f"[{np.degrees(eor[0]):.1f},{np.degrees(eor[-1]):.1f}] deg) -> {PAI_RING_LUT}")
                break
            except Exception:  # noqa: BLE001
                continue

    torch.set_num_threads(1)  # avoid oversubscription when many workers each use torch
    entries = {"original": [], "balanced": []}
    stats = {"clips": 0, "windows": 0, "skipped": 0, "no_lidar": 0, "failed": 0}

    def consume(res):
        tree, ent, nw, ns, status = res
        if status == "no_lidar":
            stats["no_lidar"] += 1; return
        if status.startswith("fail"):
            stats["failed"] += 1
            if stats["failed"] <= 10:
                print(f"[warn] {status}")
            return
        entries[tree].extend(ent); stats["clips"] += 1
        stats["windows"] += nw; stats["skipped"] += ns

    if args.workers <= 1:
        for u in tqdm(todo, desc="PhysicalAI LiDAR"):
            consume(_process_clip(u))
    else:
        with mp.Pool(args.workers) as pool:
            for res in tqdm(pool.imap_unordered(_process_clip, todo, chunksize=1),
                            total=len(todo), desc="PhysicalAI LiDAR"):
                consume(res)

    for tree, out_root in (("original", args.out_root_original), ("balanced", args.out_root_balanced)):
        sp = out_root / "train"; sp.mkdir(parents=True, exist_ok=True)
        name = f"physicalai_clips{'_balanced' if tree == 'balanced' else ''}_train_lidar{args.json_suffix}.json"
        with open(sp / name, "w") as f:
            json.dump(entries[tree], f)
        print(f"  {tree}: {len(entries[tree])} lidar entries -> {sp / name}")

    print(f"\n=== PhysicalAI LiDAR extraction === {stats}")


if __name__ == "__main__":
    main()
