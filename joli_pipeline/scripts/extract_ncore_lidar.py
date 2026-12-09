"""Extract NCore LiDAR into the nuScenes-format LiDAR artifacts.

Mirrors extract_nuscenes_lidar.py + precompute_lidar_range_images.py in ONE SDK pass
(NCore LiDAR lives in zarr, not .bin, so we read it via the SDK and project on the fly).
For each clip it re-derives the SAME 57-frame / 12 fps windows as extract_ncore_clips.py
(so stems align), and for each window writes:

  .precomputed/lidar_range_images/<stem>.pt   (T, 3, 128, 1024) native fp16, RangeLDM s50
  ncore_clips_{split}_lidar.json entry         (T_ego_lidar, T_ego0_ego, timestamps, ...)

The 128-row ring LUT is frozen once from the LiDAR model's row_elevations_rad ->
src/ncore_lidar_ring_lut.npz (used downstream by precompute_ray_geom --modalities lidar
and rabeam). Poses are anchored to the RGB clip's frame-0 ego (cross-modal RRE requirement).

Downstream (trainer venv): precompute_lidar_range_latents (--vae_dir lidar_vae_kar_v2_circ,
--range_images_dir) upsamples 128->256 and VAE-v2 encodes -> lidar_range_latents_vae_v2.

Run inside ncore_venv (SDK). Native 128-row range images keep the same (3,256,1024) input
to the v2 VAE after a 128->256 upsample at encode time -> identical (8,8,32)=2048 token grid
as nuScenes, so the joint dual-branch LiDAR latent grid matches across both datasets.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.ncore_io import FRONT_WIDE, LIDAR_TOP, NCoreClip, list_clip_dirs  # noqa: E402
from src.range_image import (  # noqa: E402
    RangeImageConfig,
    get_ring_lut,
    save_ring_lut,
    sweep_to_range_tensor,
)

NCORE_RING_LUT = REPO_ROOT / "src" / "ncore_lidar_ring_lut.npz"
H_NATIVE = 128   # Hesai 128-beam (vs nuScenes 32); upsampled 128->256 at VAE-encode time
W = 1024


def resample_indices(ts_us: np.ndarray, fps: float) -> np.ndarray:
    """Identical to extract_ncore_clips.resample_indices (keeps stems aligned)."""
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
    """Nearest ref frame index for each query timestamp."""
    pos = np.clip(np.searchsorted(ref_ts, query_ts), 1, len(ref_ts) - 1)
    take_left = (query_ts - ref_ts[pos - 1]) <= (ref_ts[pos] - query_ts)
    return np.where(take_left, pos - 1, pos).astype(np.int64)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ncore_root", type=Path, required=True)
    p.add_argument("--split_json", type=Path, required=True, help="ncore_split.json from build_ncore_split.py.")
    p.add_argument("--out_dir", type=Path, required=True, help="ncore_clips/ root (same as extract_ncore_clips).")
    p.add_argument("--camera", type=str, default=FRONT_WIDE)
    p.add_argument("--lidar", type=str, default=LIDAR_TOP)
    p.add_argument("--clip_duration", type=float, default=4.75)
    p.add_argument("--overlap", type=float, default=3.0)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--save_dtype", type=str, default="float16", choices=["float16", "float32"])
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--rebuild_lut", action="store_true", help="Re-freeze the ring LUT from clip 0.")
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--shard", type=str, default=None,
                   help="'i/N': process only clips with index %% N == i (multi-job sharding). "
                        "Range images all land in the same dir (disjoint stems); use a distinct "
                        "--lidar_json_suffix per shard, then merge the JSONs.")
    p.add_argument("--lidar_json_suffix", type=str, default="",
                   help="Suffix for the per-split lidar JSON (e.g. '_shard3'). Default '' = the "
                        "merged ncore_clips_{split}_lidar.json.")
    args = p.parse_args()

    with open(args.split_json) as f:
        split = json.load(f)["by_clip"]
    clip_dirs = list_clip_dirs(args.ncore_root)
    if args.max_clips:
        clip_dirs = clip_dirs[: args.max_clips]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        clip_dirs = [d for k, d in enumerate(clip_dirs) if k % sn == si]
        print(f"Shard {si}/{sn}: {len(clip_dirs)} clips")

    cfg = RangeImageConfig(H_native=H_NATIVE, H_up=256, W=W)
    clip_frames = int(args.clip_duration * args.fps)
    step = int((args.clip_duration - args.overlap) * args.fps)
    out_dtype = torch.float16 if args.save_dtype == "float16" else torch.float32

    # Freeze the 128-row ring LUT once (from the first loadable clip's model params).
    if args.rebuild_lut or not NCORE_RING_LUT.exists():
        for d in clip_dirs:
            try:
                c0 = NCoreClip(d, camera_id=args.camera, lidar_id=args.lidar)
                row_of_ring, elev_of_row = c0.lidar_ring_lut()
                save_ring_lut(row_of_ring, elev_of_row, NCORE_RING_LUT)
                print(f"Froze NCore ring LUT ({len(elev_of_row)} rows, "
                      f"elev [{np.degrees(elev_of_row[0]):.1f},{np.degrees(elev_of_row[-1]):.1f}] deg) "
                      f"-> {NCORE_RING_LUT}")
                break
            except Exception:  # noqa: BLE001
                continue
    row_of_ring, _ = get_ring_lut(NCORE_RING_LUT)

    entries = {sp: [] for sp in ("train", "val", "test")}
    stats = {"clips": 0, "subclips": 0, "skipped": 0, "no_split": 0, "failed": 0}

    for d in tqdm(clip_dirs, desc="NCore LiDAR"):
        try:
            clip = NCoreClip(d, camera_id=args.camera, lidar_id=args.lidar)
        except Exception as e:  # noqa: BLE001
            stats["failed"] += 1
            print(f"[warn] open failed {d.name}: {repr(e)[:140]}")
            continue
        meta = split.get(clip.clip_id)
        if meta is None:
            stats["no_split"] += 1
            continue
        sp = meta["split"]
        pre = args.out_dir / sp / ".precomputed" / "lidar_range_images"
        pre.mkdir(parents=True, exist_ok=True)

        rgb_ts = clip.timestamps_us()
        resampled = resample_indices(rgb_ts, args.fps)
        wins = windows(resampled, clip_frames, step)
        if not wins:
            continue
        lidar_ts = clip.lidar_timestamps_us()
        T_ego_lidar = clip.T_ego_lidar()
        scene_name = f"ncore-{clip.clip_id}"
        stats["clips"] += 1

        # Cache native range image + world pose per lidar frame (shared across overlapping windows).
        ri_cache: dict[int, torch.Tensor] = {}

        def native_ri(lidar_idx: int) -> torch.Tensor:
            t = ri_cache.get(lidar_idx)
            if t is None:
                pts = clip.lidar_points(lidar_idx)                       # (N,5)
                t = sweep_to_range_tensor(pts, row_of_ring, cfg, upsample=False)  # (3,128,1024)
                ri_cache[lidar_idx] = t
            return t

        for clip_idx, win in enumerate(wins):
            stem = f"{scene_name}_clip{clip_idx:03d}"
            out_path = pre / f"{stem}.pt"
            rgb_win_ts = rgb_ts[win]                                     # (57,)
            lidar_idx = nearest_indices(rgb_win_ts, lidar_ts)           # (57,) nearest lidar frame per RGB frame

            # Poses: anchor to the RGB window's frame-0 ego (cross-modal RRE requirement).
            T_world_rig_rgb0 = clip.T_world_rig(np.array([win[0]]))[0]  # ego->world at RGB frame 0
            T_w0_inv = np.linalg.inv(T_world_rig_rgb0)
            T_world_rig_lidar = clip.T_world_rig_at_lidar(lidar_idx)    # (57,4,4) at the matched lidar frames
            T_ego0_ego = T_w0_inv @ T_world_rig_lidar                   # (57,4,4)

            if not (out_path.exists() and not args.overwrite):
                seq = torch.stack([native_ri(int(i)) for i in lidar_idx], dim=0)  # (57,3,128,1024)
                torch.save(
                    {"range_image": seq.to(out_dtype).contiguous(),
                     "num_frames": int(seq.shape[0]), "height": H_NATIVE, "width": W,
                     "fps": float(args.fps)},
                    out_path,
                )
            else:
                stats["skipped"] += 1

            entries[sp].append({
                "scene_name": scene_name,
                "clip_idx": clip_idx,
                "num_frames": int(len(win)),
                "lidar_timestamps": lidar_ts[lidar_idx].astype(np.int64).tolist(),
                "dt_us": (rgb_win_ts - lidar_ts[lidar_idx]).astype(np.int64).tolist(),
                "T_ego_lidar": T_ego_lidar.tolist(),
                "T_ego0_ego": [T.astype(np.float64).tolist() for T in T_ego0_ego],
                "dataset": "ncore",
            })
            stats["subclips"] += 1

    for sp in ("train", "val", "test"):
        out_split = args.out_dir / sp
        out_split.mkdir(parents=True, exist_ok=True)
        with open(out_split / f"ncore_clips_{sp}_lidar{args.lidar_json_suffix}.json", "w") as f:
            json.dump(entries[sp], f)
        print(f"  {sp}: {len(entries[sp])} lidar entries")

    print(f"\n=== NCore LiDAR extraction === {stats}")
    print(f"Ring LUT: {NCORE_RING_LUT} | range images: {args.out_dir}/<split>/.precomputed/lidar_range_images")


if __name__ == "__main__":
    main()
