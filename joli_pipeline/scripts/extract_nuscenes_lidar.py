"""
Extract, per clip, the LIDAR_TOP sweeps that best match each RGB frame, aligned
with the SAME clips as ``extract_nuscenes_cameras.py`` (same scene filtering,
clip windowing and CAM_FRONT frame ordering, hence identical stems).

For each of the 57 RGB-frame timestamps in a clip we pick the LiDAR sweep with
the nearest timestamp (from the dense ``sweeps/LIDAR_TOP`` + keyframe timeline),
so the LiDAR sequence is temporally synced to the RGB clip for cross-attention.

Range images are built in the LiDAR sensor frame, but the JSON now ALSO stores the
poses needed to place each beam in the shared per-clip ego-0 frame (for UCPE Relative
Ray Encoding in the dual-branch model): the LiDAR sensor->ego extrinsic and the
per-frame ego_t->ego_0 transforms, anchored to the SAME ego_0 as the cam JSON (the
CAM_FRONT clip frame-0 ego pose) so RGB and LiDAR rays share one frame:

    [
        {
            "scene_name":       "scene-0003",
            "clip_idx":         0,
            "num_frames":       57,
            "lidar_filenames":  ["sweeps/LIDAR_TOP/....pcd.bin", ...],   # rel to dataroot
            "lidar_timestamps": [ts_us, ...],
            "dt_us":            [rgb_ts - lidar_ts, ...],                # sync QA
            "T_ego_lidar":      [[...]],                                 # 4x4, lidar -> ego
            "T_ego0_ego":       [[[...]], ...]                          # N x 4x4, ego_t -> ego_0
        },
        ...
    ]

It also freezes the ring->elevation LUT (``src/nuscenes_lidar_ring_lut.npz``)
from a sample of sweeps, which the precompute/eval scripts load.

Usage:
    python scripts/extract_nuscenes_lidar.py \
        --dataroot data/nuscenes \
        --clips_dir data/nuscenes_clips
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from tqdm import tqdm

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

# Reuse the EXACT RGB clip windowing so stems line up 1:1 with the cam JSON.
from extract_nuscenes_cameras import (  # noqa: E402
    get_scene_cam_frames,
    frames_to_clips,
    ego_pose_matrix,
    calib_to_T_ego_cam,
)
from src.range_image import (  # noqa: E402
    RangeImageConfig,
    RING_LUT_PATH,
    compute_ring_elevation_lut,
    load_sweep,
    save_ring_lut,
)

LIDAR_CHANNEL = "LIDAR_TOP"


def get_scene_lidar_frames(nusc, scene):
    """Full LIDAR_TOP timeline for a scene (keyframes + sweeps), sorted by ts.

    ``get_scene_cam_frames`` already walks ``sample_data`` via ``next`` for an
    arbitrary channel, so we reuse it for LIDAR_TOP and get back dicts with
    ``sd_token`` / ``filename`` (rel to dataroot) / ``timestamp``.
    """
    return get_scene_cam_frames(nusc, scene, camera=LIDAR_CHANNEL)


def nearest_index(sorted_ts: np.ndarray, t: int) -> int:
    """Index of the entry in ``sorted_ts`` closest to ``t`` (microseconds)."""
    idx = int(np.searchsorted(sorted_ts, t))
    if idx <= 0:
        return 0
    if idx >= len(sorted_ts):
        return len(sorted_ts) - 1
    return idx if (sorted_ts[idx] - t) < (t - sorted_ts[idx - 1]) else idx - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=str, default="data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--clips_dir", type=str,
                        default=str(Path("data/nuscenes_clips")),
                        help="Root of the extracted .mp4 clips (gates on mp4 existence "
                             "so stems match the cam JSON exactly).")
    parser.add_argument("--output_dir", type=str,
                        default=str(Path("data/nuscenes_clips")))
    parser.add_argument("--clip_duration", type=float, default=4.75)
    parser.add_argument("--overlap", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--scenes_subset", type=int, default=None,
                        help="If set, only process the first N scenes (debug).")
    parser.add_argument("--lut_samples", type=int, default=32,
                        help="Number of sweeps sampled to freeze the ring LUT.")
    parser.add_argument("--rebuild_lut", action="store_true",
                        help="Rebuild the ring LUT even if it already exists.")
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir).expanduser()
    assert clips_dir.exists(), f"{clips_dir} does not exist"
    output_dir = Path(args.output_dir).expanduser()
    dataroot = Path(args.dataroot)

    print(f"Loading NuScenes {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    splits = create_splits_scenes()
    train_scenes = set(splits["train"])
    val_scenes = set(splits["val"])
    scene_by_name = {s["name"]: s for s in nusc.scene}
    if args.scenes_subset is not None:
        scene_by_name = dict(list(scene_by_name.items())[:args.scenes_subset])

    train_entries, val_entries = [], []
    stats = {"train": 0, "val": 0, "missing_mp4": 0}
    lut_sample_files: list[str] = []          # rel paths sampled for the ring LUT
    dt_all_us: list[int] = []                 # sync QA across all clips

    for scene_name, scene in tqdm(scene_by_name.items(), desc="Scenes"):
        if scene_name in train_scenes:
            split, out_subdir, target = "train", clips_dir / "train", train_entries
        elif scene_name in val_scenes:
            split, out_subdir, target = "val", clips_dir / "val", val_entries
        else:
            continue

        cam_frames = get_scene_cam_frames(nusc, scene, camera="CAM_FRONT")
        if len(cam_frames) < int(2.0 * args.fps):
            continue
        clips = frames_to_clips(cam_frames, clip_duration_s=args.clip_duration,
                                overlap_s=args.overlap, fps=args.fps)

        lidar_frames = get_scene_lidar_frames(nusc, scene)
        lidar_ts = np.asarray([f["timestamp"] for f in lidar_frames], dtype=np.int64)

        for clip_idx, clip_frames in enumerate(clips):
            clip_name = f"{scene_name}_clip{clip_idx:03d}"
            if not (out_subdir / f"{clip_name}.mp4").exists():
                stats["missing_mp4"] += 1
                continue

            # Anchor ego_0 to the SAME pose as the cam JSON: the CAM_FRONT clip frame-0
            # ego pose. This is REQUIRED so the LiDAR rays land in the *identical* ego-0
            # frame as the RGB rays — a constant per-clip frame offset between the two
            # branches would NOT cancel under the relative ray encoding (it shifts every
            # cross-modal query/key pair) and would silently misalign the cross-attn.
            first_cam_sd = nusc.get("sample_data", clip_frames[0]["sd_token"])
            T_ego0_global = np.linalg.inv(
                ego_pose_matrix(nusc.get("ego_pose", first_cam_sd["ego_pose_token"]))
            )

            files, ts, dts, sd_tokens = [], [], [], []
            for fr in clip_frames:
                j = nearest_index(lidar_ts, int(fr["timestamp"]))
                lf = lidar_frames[j]
                files.append(lf["filename"])
                ts.append(int(lf["timestamp"]))
                dts.append(int(fr["timestamp"]) - int(lf["timestamp"]))
                sd_tokens.append(lf["sd_token"])
            dt_all_us.extend(dts)

            # LiDAR sensor->ego extrinsic from the first chosen sweep's calibrated_sensor
            # (constant per scene; read per-clip to be safe). T_ego_lidar mirrors T_ego_cam.
            first_lidar_sd = nusc.get("sample_data", sd_tokens[0])
            T_ego_lidar = calib_to_T_ego_cam(
                nusc.get("calibrated_sensor", first_lidar_sd["calibrated_sensor_token"])
            )
            # Per-frame chosen-sweep ego pose, expressed in the shared ego_0 frame. The
            # sweep's OWN ego pose is used (capturing the ~14 ms sync offset correctly).
            T_ego0_ego_list = []
            for sd_tok in sd_tokens:
                sd = nusc.get("sample_data", sd_tok)
                T_global_ego = ego_pose_matrix(nusc.get("ego_pose", sd["ego_pose_token"]))
                T_ego0_ego_list.append((T_ego0_global @ T_global_ego).tolist())

            if len(lut_sample_files) < args.lut_samples:
                lut_sample_files.append(files[0])

            target.append({
                "scene_name": scene_name,
                "clip_idx": clip_idx,
                "num_frames": len(clip_frames),
                "lidar_filenames": files,
                "lidar_timestamps": ts,
                "dt_us": dts,
                "T_ego_lidar": T_ego_lidar.tolist(),   # 4x4, lidar -> ego (constant per scene)
                "T_ego0_ego": T_ego0_ego_list,         # N x 4x4, ego_t -> ego_0 (shared anchor w/ cam JSON)
            })
            stats[split] += 1

    # ---- Write JSONs (mirror extract_nuscenes_cameras layout) ---------------
    train_subdir = output_dir / "train"
    val_subdir = output_dir / "val"
    train_subdir.mkdir(parents=True, exist_ok=True)
    val_subdir.mkdir(parents=True, exist_ok=True)
    suffix = "_subset" if args.scenes_subset is not None else ""
    train_out = train_subdir / f"nuscenes_clips_train_lidar{suffix}.json"
    val_out = val_subdir / f"nuscenes_clips_val_lidar{suffix}.json"
    with open(train_out, "w") as f:
        json.dump(train_entries, f)
    with open(val_out, "w") as f:
        json.dump(val_entries, f)

    # ---- Freeze the ring->elevation LUT -------------------------------------
    if (args.rebuild_lut or not RING_LUT_PATH.exists()) and lut_sample_files:
        cfg = RangeImageConfig()
        sweeps = [load_sweep(dataroot / rel) for rel in lut_sample_files]
        row_of_ring, elev_of_row = compute_ring_elevation_lut(sweeps, n_rings=cfg.H_native)
        save_ring_lut(row_of_ring, elev_of_row, RING_LUT_PATH)
        print(f"\nFroze ring LUT ({len(sweeps)} sweeps) -> {RING_LUT_PATH}")
        print(f"  row_of_ring = {row_of_ring.tolist()}")
    elif RING_LUT_PATH.exists():
        print(f"\nRing LUT already present -> {RING_LUT_PATH} (use --rebuild_lut to refresh)")

    # ---- Summary ------------------------------------------------------------
    dt_arr = np.abs(np.asarray(dt_all_us, dtype=np.float64)) / 1e3  # ms
    print("\n=== LiDAR extraction summary ===")
    print(f"Train clips: {stats['train']}  ->  {train_out}")
    print(f"Val   clips: {stats['val']}  ->  {val_out}")
    print(f"Missing mp4: {stats['missing_mp4']}")
    if dt_arr.size:
        print(f"|dt| sync (ms): mean={dt_arr.mean():.1f} p50={np.percentile(dt_arr,50):.1f} "
              f"p95={np.percentile(dt_arr,95):.1f} max={dt_arr.max():.1f}")


if __name__ == "__main__":
    main()
