"""Extract NCore V4 clips into the nuScenes-format ``ncore_clips/`` tree.

ONE pass per source clip (NCore zarr.itar I/O + frame decode + FTheta rectification
are expensive, so we don't open each clip three times like the nuScenes scripts).
For each ~20 s / 30 fps NCore source clip it:
  1. resamples the front-wide camera 30 -> 12 fps by nearest timestamp,
  2. windows into 57-frame / 4.75 s clips with 3 s overlap (== nuScenes
     ``frames_to_clips``), placing each into its train/val/test dir per ncore_split.json,
  3. rectifies the FTheta wide view to a nuScenes-matched ideal pinhole
     (1600x900, HFOV ~64.6 deg) and writes ``<stem>.mp4`` (cv2 mp4v, BGR, 12 fps,
     identical to extract_nuscenes_clips.py),
  4. emits per-split ``ncore_clips_{split}_traj.json`` and ``ncore_clips_{split}_cam.json``
     with the SAME schema as the nuScenes extractors, so all downstream precompute
     (caption / latents / raxel / ray_geom / classify) is reused unchanged.

Stem: ``ncore-<clip_uuid>_clip{idx:03d}`` (the ``ncore-`` prefix keeps stems disjoint
from nuScenes ``scene-XXXX_clipYYY`` for the merged clip_classes / ConcatDataset).

Run inside ``ncore_venv`` (needs the NCore SDK + opencv-python-headless).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

try:
    import cv2
except ImportError as e:  # pragma: no cover
    raise SystemExit("opencv is required: pip install opencv-python-headless (into ncore_venv)") from e

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.ncore_io import (  # noqa: E402
    FRONT_WIDE,
    NUSCENES_H,
    NUSCENES_HFOV_DEG,
    NUSCENES_W,
    NCoreClip,
    list_clip_dirs,
)

TRAJ_CONVENTION = {
    "traj": "flat [x0,y0,...,xN-1,yN-1], meters, ego at frame 0, "
            "Vista convention: x=right, y=forward",
    "traj_xyz_ego": "nuScenes ego convention: x=forward, y=left, z=up",
}


def resample_indices(ts_us: np.ndarray, fps: float) -> np.ndarray:
    """Source frame indices nearest to a regular ``fps`` timeline over [t0, t_end]."""
    t0, t1 = float(ts_us[0]), float(ts_us[-1])
    dt = 1e6 / fps
    ticks = np.arange(t0, t1 + 1e-3, dt)
    pos = np.searchsorted(ts_us, ticks)
    pos = np.clip(pos, 1, len(ts_us) - 1)
    take_left = (ticks - ts_us[pos - 1]) <= (ts_us[pos] - ticks)
    return np.where(take_left, pos - 1, pos).astype(np.int64)


def windows(seq: np.ndarray, clip_frames: int, step: int) -> list[np.ndarray]:
    out, start = [], 0
    while start + clip_frames <= len(seq):
        out.append(seq[start:start + clip_frames])
        start += step
    return out


def build_entries(clip, src_idx: np.ndarray, ts_us: np.ndarray, K: np.ndarray,
                  T_ego_cam: np.ndarray, scene_name: str, clip_idx: int, mp4_rel: str,
                  out_h: int, out_w: int, dataset_prefix: str = "ncore") -> tuple[dict, dict]:
    """Build the (traj_entry, cam_entry) for one 57-frame window, mirroring the
    nuScenes extract_nuscenes_{traj,cameras}.py math (ego-0 at window frame 0)."""
    T_we = clip.T_world_rig(src_idx)                  # (T,4,4) ego->world
    T_ego0_global = np.linalg.inv(T_we[0])
    T_ego0_ego = T_ego0_global @ T_we                 # (T,4,4)
    xyz = T_ego0_ego[:, :3, 3]                         # (T,3) x=fwd,y=left,z=up
    yaw = np.arctan2(T_ego0_ego[:, 1, 0], T_ego0_ego[:, 0, 0])
    ts = ts_us[src_idx].astype(np.int64)
    t0 = int(ts[0])

    traj_flat = []
    for x_ego, y_ego in xyz[:, :2]:
        traj_flat.extend([float(-y_ego), float(x_ego)])  # Vista: x=right, y=forward

    traj_entry = {
        "frames": [f"{clip.clip_id}#{int(i)}" for i in src_idx],
        "traj": traj_flat,
        "scene_name": scene_name,
        "clip_idx": clip_idx,
        "mp4": mp4_rel,
        "num_frames": int(len(src_idx)),
        "timestamps_us": ts.tolist(),
        "dt_from_start_s": [float((t - t0) * 1e-6) for t in ts],
        "traj_xyz_ego": xyz.astype(np.float64).tolist(),
        "yaw_ego": yaw.astype(np.float64).tolist(),
        "traj_convention": TRAJ_CONVENTION,
        "dataset": dataset_prefix,
    }
    cam_entry = {
        "scene_name": scene_name,
        "clip_idx": clip_idx,
        "mp4": mp4_rel,
        "num_frames": int(len(src_idx)),
        "cam_intrinsics": K.tolist(),
        "src_hw": [int(out_h), int(out_w)],
        "T_ego_cam": T_ego_cam.tolist(),
        "T_ego0_ego": [T.astype(np.float64).tolist() for T in T_ego0_ego],
        "dataset": dataset_prefix,
    }
    return traj_entry, cam_entry


def write_mp4(clip: NCoreClip, rect, src_idx: np.ndarray, out_path: Path, out_hw: tuple[int, int],
              fps: int, frame_cache: dict) -> bool:
    out_h, out_w = out_hw
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # Encode to a sidecar, then atomically rename: cv2.VideoWriter creates the file on
    # open, so writing <stem>.mp4 directly would leave a truncated-but-present mp4 if the
    # process is killed mid-encode (e.g. Karolina walltime SIGKILL). The resume then skips
    # it as "done" and appends a bogus num_frames=57 entry. os.replace only publishes the
    # final name once the whole clip is written, so a partial encode is never seen as complete.
    tmp_path = out_path.with_suffix(".mp4.tmp")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (out_w, out_h))
    try:
        for i in src_idx:
            i = int(i)
            # Cache decoded+rectified frames: with 3 s overlap each frame falls in
            # ~2.7 windows, so caching avoids re-decoding/re-rectifying it (~3x speedup).
            rgb = frame_cache.get(i)
            if rgb is None:
                rgb = clip.rectified_frame(rect, i, out_hw)   # HxWx3 uint8 RGB
                frame_cache[i] = rgb
            writer.write(rgb[:, :, ::-1])                      # RGB -> BGR for cv2
    finally:
        writer.release()
    if not tmp_path.exists():
        return False
    tmp_path.replace(out_path)                                 # atomic publish
    return out_path.exists()


def iter_clips(args, split: dict, stats: dict):
    """Yield ``(clip, split_label)`` for each source clip, reader-agnostic.

    ``ncore``: walk the download tree, open each ``NCoreClip``, look up its split.
    ``physicalai``: iterate the split's ``by_clip`` entries (uuid + chunk) and open a
    ``PhysicalAIClip`` directly (the split already restricts to the selected clips)."""
    if args.reader == "ncore":
        dirs = list_clip_dirs(args.data_root)
        if args.num_shards > 1:
            dirs = dirs[args.shard_id::args.num_shards]
        if args.max_clips:
            dirs = dirs[: args.max_clips]
        for d in tqdm(dirs, desc="ncore clips"):
            try:
                clip = NCoreClip(d, camera_id=args.camera)
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                print(f"[warn] failed to open {d.name}: {repr(e)[:160]}")
                continue
            meta = split.get(clip.clip_id)
            if meta is None:
                stats["no_split"] += 1
                continue
            yield clip, meta["split"]
    else:  # physicalai
        from src.physicalai_io import PhysicalAIClip
        items = sorted(split.items())          # deterministic order for stable sharding
        if args.num_shards > 1:
            items = items[args.shard_id::args.num_shards]
        if args.max_clips:
            items = items[: args.max_clips]
        for clip_id, meta in tqdm(items, desc="physicalai clips"):
            try:
                clip = PhysicalAIClip(meta["uuid"], args.data_root, camera_id=args.camera,
                                      chunk=meta.get("chunk"))
            except Exception as e:  # noqa: BLE001
                stats["failed"] += 1
                print(f"[warn] failed to open {clip_id}: {repr(e)[:160]}")
                continue
            yield clip, meta["split"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reader", choices=["ncore", "physicalai"], default="ncore",
                   help="Source dataset front-end (both expose the NCoreClip interface).")
    p.add_argument("--data_root", "--ncore_root", dest="data_root", type=Path, required=True,
                   help="Dataset root: NCore download root (ncore) or PhysicalAI-AV root (physicalai).")
    p.add_argument("--split_json", type=Path, required=True,
                   help="{ncore,physicalai}_split.json (by_clip -> {split, ...}).")
    p.add_argument("--out_dir", type=Path, required=True, help="Output clips/ root.")
    p.add_argument("--dataset_prefix", type=str, default="ncore",
                   help="JSON filename prefix + 'dataset' tag (e.g. ncore, physicalai).")
    p.add_argument("--scene_prefix", type=str, default="ncore-",
                   help="Stem prefix, kept disjoint across datasets (e.g. ncore-, physicalai-).")
    p.add_argument("--camera", type=str, default=FRONT_WIDE)
    p.add_argument("--clip_duration", type=float, default=4.75)
    p.add_argument("--overlap", type=float, default=3.0)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--out_w", type=int, default=NUSCENES_W)
    p.add_argument("--out_h", type=int, default=NUSCENES_H)
    p.add_argument("--hfov_deg", type=float, default=NUSCENES_HFOV_DEG)
    p.add_argument("--overwrite", action="store_true", help="Re-encode mp4s even if present.")
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--window_filter", type=Path, default=None,
                   help="Optional JSON {uuid: {clip_idxs:[…]}} — extract ONLY those clip_idx per clip "
                        "(targeted window extraction; e.g. physicalai_balanced_extract.json). Others skipped.")
    p.add_argument("--num_shards", type=int, default=1, help="Split the clip list across this many array tasks.")
    p.add_argument("--shard_id", type=int, default=0, help="Which shard (0..num_shards-1) this task handles.")
    p.add_argument("--merge", action="store_true",
                   help="Don't extract — just merge per-shard {prefix}_clips_{sp}_*.shard*.json into the canonical file.")
    args = p.parse_args()

    if args.merge:
        merge_shard_jsons(args.out_dir, args.dataset_prefix)
        return

    with open(args.split_json) as f:
        split = json.load(f)["by_clip"]

    # Optional targeted window extraction: only write the listed clip_idx per uuid.
    window_filter: dict[str, set] | None = None
    if args.window_filter is not None:
        with open(args.window_filter) as f:
            spec = json.load(f)
        window_filter = {u: set(v["clip_idxs"]) for u, v in spec.items()}
        print(f"[*] window_filter: {len(window_filter)} clips, "
              f"{sum(len(s) for s in window_filter.values())} target windows")

    clip_frames = int(args.clip_duration * args.fps)
    step = int((args.clip_duration - args.overlap) * args.fps)
    out_hw = (args.out_h, args.out_w)

    entries: dict[str, dict[str, list]] = {
        s: {"traj": [], "cam": []} for s in ("train", "val", "test")
    }
    stats = {"clips": 0, "subclips": 0, "skipped_mp4": 0, "no_split": 0, "failed": 0}

    for clip, sp in iter_clips(args, split, stats):
        out_split = args.out_dir / sp
        out_split.mkdir(parents=True, exist_ok=True)

        ts_us = clip.timestamps_us()
        resampled = resample_indices(ts_us, args.fps)
        wins = windows(resampled, clip_frames, step)
        if not wins:
            continue

        rect, K, _ = clip.build_rectifier(args.out_w, args.out_h, args.hfov_deg)
        T_ego_cam = clip.T_ego_cam()
        scene_name = f"{args.scene_prefix}{clip.clip_id}"
        stats["clips"] += 1
        frame_cache: dict = {}   # per-clip: decode/rectify each unique frame once across overlapping windows
        allowed_idxs = None
        if window_filter is not None:
            uuid = getattr(clip, "uuid", None) or clip.clip_id.removeprefix("pai_")
            allowed_idxs = window_filter.get(uuid, set())

        for clip_idx, win in enumerate(wins):
            if allowed_idxs is not None and clip_idx not in allowed_idxs:
                continue
            stem = f"{scene_name}_clip{clip_idx:03d}"
            mp4_path = out_split / f"{stem}.mp4"
            mp4_rel = str(mp4_path.relative_to(args.out_dir))
            if mp4_path.exists() and not args.overwrite:
                stats["skipped_mp4"] += 1
            else:
                if not write_mp4(clip, rect, win, mp4_path, out_hw, args.fps, frame_cache):
                    print(f"[warn] mp4 write failed: {stem}")
                    continue
            traj_e, cam_e = build_entries(
                clip, win, ts_us, K, T_ego_cam, scene_name, clip_idx, mp4_rel,
                args.out_h, args.out_w, dataset_prefix=args.dataset_prefix,
            )
            entries[sp]["traj"].append(traj_e)
            entries[sp]["cam"].append(cam_e)
            stats["subclips"] += 1
        if hasattr(clip, "close"):
            clip.close()

    sharded = args.num_shards > 1
    suffix = f".shard{args.shard_id:03d}" if sharded else ""
    for sp in ("train", "val", "test"):
        if not entries[sp]["traj"]:
            continue
        out_split = args.out_dir / sp
        out_split.mkdir(parents=True, exist_ok=True)
        with open(out_split / f"{args.dataset_prefix}_clips_{sp}_traj{suffix}.json", "w") as f:
            json.dump(entries[sp]["traj"], f)
        with open(out_split / f"{args.dataset_prefix}_clips_{sp}_cam{suffix}.json", "w") as f:
            json.dump(entries[sp]["cam"], f)
        print(f"  {sp}: {len(entries[sp]['traj'])} sub-clips")

    print(f"\n=== {args.dataset_prefix} extraction summary === {stats}")
    if sharded:
        print(f"[shard {args.shard_id}/{args.num_shards}] wrote *{suffix}.json — run --merge after all shards.")
    print(f"Output: {args.out_dir}")


def merge_shard_jsons(out_dir: Path, dataset_prefix: str) -> None:
    """Concatenate per-shard ``{prefix}_clips_{sp}_{traj,cam}.shard*.json`` into the canonical
    file the downstream precompute reads. **Dedups by mp4 stem** so overlapping shards collapse to
    one entry per clip. STREAMING: holds only ONE shard's entries + a set of seen stem strings in
    memory at a time (the full merged array can be tens of GB at ~1M windows), writing entries out
    incrementally. Idempotent."""
    for sp in ("train", "val", "test"):
        d = out_dir / sp
        if not d.is_dir():
            continue
        for kind in ("traj", "cam"):
            shards = sorted(d.glob(f"{dataset_prefix}_clips_{sp}_{kind}.shard*.json"))
            if not shards:
                continue
            out = d / f"{dataset_prefix}_clips_{sp}_{kind}.json"
            seen: set[str] = set()
            n, dups = 0, 0
            with open(out, "w") as fo:
                fo.write("[")
                for s in shards:
                    with open(s) as f:
                        entries = json.load(f)     # one shard (~200 MB) at a time
                    for e in entries:
                        key = e.get("mp4") or f"{e['scene_name']}_clip{e['clip_idx']:03d}"
                        if key in seen:
                            dups += 1
                            continue
                        seen.add(key)
                        if n:
                            fo.write(",")
                        json.dump(e, fo)
                        n += 1
                    del entries
                fo.write("]")
            print(f"  {sp}/{kind}: {len(shards)} shards -> {n} unique entries "
                  f"({dups} dup dropped) -> {out.name}")


if __name__ == "__main__":
    main()
