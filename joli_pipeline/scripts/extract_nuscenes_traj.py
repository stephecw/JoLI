"""
Extract per-frame ego trajectories from NuScenes, aligned with the existing
camera clips, and saved in the Vista/OccAny annotation format.

Defaults to CAM_FRONT (legacy behaviour). For multi-camera datasets, pass
--camera CAM_FRONT_LEFT --cam_suffix left to produce trajectory entries that
match the corresponding ``scene-XXXX_clipYYY_left.mp4`` clips. Note: the ego
trajectory itself is camera-independent (it is the vehicle pose), but we still
emit one entry per camera so that the per-clip stem (which does encode the
camera) maps to a valid trajectory entry.

The output JSON matches the structure consumed by OccAny's
`infer_trajectory.py` (via `NuscenesVistaDataset`) so that we can directly
compare our ground-truth trajectories against the ones inferred by OccAny
from generated videos.

Vista/OccAny format (one list of sample dicts):
    [
        {
            "frames": [<relative/path/to/frame.jpg>, ...],  # N frames
            "traj":   [x0, y0, x1, y1, ..., xN-1, yN-1],    # 2*N floats, meters
            ...
        },
        ...
    ]

Frame of reference:
    Ego-centric, relative to the ego pose at frame 0 of the clip.
    Convention (matching Vista issue #30):
        x = lateral (positive = right)
        y = longitudinal (positive = forward)
    Derived from the standard nuScenes ego frame (x=forward, y=left) by
    (x_vista, y_vista) = (-y_ego, x_ego).

Additionally saved (extra keys ignored by OccAny but useful for us):
    - "traj_xyz_ego": full (x, y, z) in raw nuScenes ego convention
    - "yaw_ego":      per-frame yaw relative to first frame (rad)
    - "timestamps_us": per-frame microsecond timestamps
    - "dt_from_start_s": per-frame time offset from frame 0
    - "scene_name", "clip_idx", "mp4_name"

Mirrors exactly the clip-building logic of the mp4 extraction script so that
the i-th element of "frames" and "traj[2i:2i+2]" corresponds to the i-th
frame of the .mp4 clip.

Usage:
    python extract_trajectories_occany_format.py \
        --dataroot data/nuscenes \
        --clips_dir data/nuscenes_clips
"""

import os
import json
import argparse
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from pyquaternion import Quaternion
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.multicam_anchor import (  # noqa: E402
    RING_CHANNEL_TO_SHORT,
    anchor_ego0_matrix,
    anchored_clips,
)


# frame listing (must match mp4 script)

def get_scene_cam_frames(nusc, scene, camera="CAM_FRONT"):
    """All sample_data of ``camera`` for a scene, ordered by timestamp."""
    sample_token = scene["first_sample_token"]
    last_sample_token = scene["last_sample_token"]

    frames = []
    sample = nusc.get("sample", sample_token)
    while True:
        cam_token = sample["data"][camera]
        cam_data = nusc.get("sample_data", cam_token)
        frames.append({
            "sd_token": cam_token,
            "filename": cam_data["filename"],
            "timestamp": cam_data["timestamp"],
        })

        next_sd_token = cam_data["next"]
        while next_sd_token:
            next_sd = nusc.get("sample_data", next_sd_token)
            if next_sd["is_key_frame"]:
                break
            frames.append({
                "sd_token": next_sd_token,
                "filename": next_sd["filename"],
                "timestamp": next_sd["timestamp"],
            })
            next_sd_token = next_sd["next"]

        if sample["token"] == last_sample_token:
            break
        sample = nusc.get("sample", sample["next"])

    frames.sort(key=lambda x: x["timestamp"])
    return frames


# Backwards-compatible alias for any external caller.
get_scene_cam_front_frames = get_scene_cam_frames


def frames_to_clips(frames, clip_duration_s=4.75, overlap_s=3.0, fps=12.0):
    """Identical to the mp4 extraction script."""
    clip_frames = int(clip_duration_s * fps)
    step_frames = int((clip_duration_s - overlap_s) * fps)
    clips = []
    start = 0
    while start + clip_frames <= len(frames):
        clips.append(frames[start:start + clip_frames])
        start += step_frames
    return clips


# pose helpers

def ego_pose_matrix(ego_pose):
    """ego_pose dict -> 4x4 T_global_ego."""
    M = np.eye(4)
    M[:3, :3] = Quaternion(ego_pose["rotation"]).rotation_matrix
    M[:3, 3] = np.asarray(ego_pose["translation"])
    return M


def yaw_from_ego_matrix(T):
    """Yaw around world-z assuming ego convention x=forward."""
    return float(np.arctan2(T[1, 0], T[0, 0]))


def ego_to_vista_xy(x_ego, y_ego):
    """
    Convert (x, y) in standard nuScenes ego frame (x=forward, y=left)
    to Vista/OccAny convention (x=right, y=forward).
    """
    return (-y_ego, x_ego)


# per-clip extraction

def build_clip_entry(nusc, clip_frames, scene_name, clip_idx, mp4_rel_path,
                     camera=None, cam_short=None, T_global_ego0=None):
    """Build one entry of the Vista/OccAny JSON for a single clip.

    ``T_global_ego0`` (multi-camera ring only) overrides the ego-0 anchor with the shared anchor
    pose, so every view's trajectory is expressed in ONE frame -- see ``src/multicam_anchor.py``.
    """
    # Fetch ego_pose for every frame (camera sample_data -> ego_pose)
    T_global_egos = []
    timestamps = []
    filenames = []
    for fr in clip_frames:
        sd = nusc.get("sample_data", fr["sd_token"])
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        T_global_egos.append(ego_pose_matrix(ep))
        timestamps.append(int(fr["timestamp"]))
        filenames.append(sd["filename"])

    # Reference = this clip's first frame, or the shared ring anchor when given.
    T_ego0_global = np.linalg.inv(T_global_egos[0] if T_global_ego0 is None else T_global_ego0)
    t0 = timestamps[0]

    traj_flat = []          # Vista format [x0, y0, x1, y1, ...]
    traj_xyz_ego = []       # full (x, y, z) in raw ego convention
    yaws = []
    dts = []

    for T_global_ego, ts in zip(T_global_egos, timestamps):
        T_ego0_ego = T_ego0_global @ T_global_ego
        x_ego, y_ego, z_ego = T_ego0_ego[:3, 3].tolist()
        yaw = yaw_from_ego_matrix(T_ego0_ego)

        x_vista, y_vista = ego_to_vista_xy(x_ego, y_ego)

        traj_flat.extend([x_vista, y_vista])
        traj_xyz_ego.append([x_ego, y_ego, z_ego])
        yaws.append(yaw)
        dts.append((ts - t0) * 1e-6)

    entry = {
        # Vista/OccAny expected fields
        "frames": filenames,
        "traj": traj_flat,

        # extras (ignored by OccAny, useful for us)
        "scene_name": scene_name,
        "clip_idx": clip_idx,
        "mp4": mp4_rel_path,
        "num_frames": len(filenames),
        "timestamps_us": timestamps,
        "dt_from_start_s": dts,
        "traj_xyz_ego": traj_xyz_ego,
        "yaw_ego": yaws,
        "traj_convention": {
            "traj": "flat [x0,y0,...,xN-1,yN-1], meters, ego at frame 0, "
                    "Vista convention: x=right, y=forward",
            "traj_xyz_ego": "nuScenes ego convention: x=forward, y=left, z=up",
        },
    }
    if cam_short is not None:
        entry["camera"] = camera
        entry["cam_short"] = cam_short
    return entry


# main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default="data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--clips_dir", type=str,
                        default="data/nuscenes_clips",
                        help="Root containing train/ and val/ subfolders with "
                             ".mp4 clips already extracted.")
    parser.add_argument("--clip_duration", type=float, default=4.75)
    parser.add_argument("--overlap", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Where to save the JSON annotation files "
                             "(default: <clips_dir>).")
    parser.add_argument("--camera", type=str, default="CAM_FRONT",
                        choices=["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                                 "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"],
                        help="Which nuScenes camera channel to align with.")
    parser.add_argument("--cam_suffix", type=str, default=None,
                        help="Suffix appended to mp4 filename probes and to the output "
                             "JSON (e.g. 'front', 'left', 'right'). When set, each entry "
                             "also carries 'camera' and 'cam_short' keys.")
    parser.add_argument("--skip_mp4_check", action="store_true",
                        help="Emit an entry per clip window without requiring the .mp4 to "
                             "exist on disk. Needed by the mp4-less pipeline "
                             "(jobs/build_aug_dataset_back.sh), where clips are materialised "
                             "transiently in a staging dir and only the .pt files are kept.")
    parser.add_argument("--anchor_camera", type=str, default=None,
                        choices=list(RING_CHANNEL_TO_SHORT),
                        help="6-CAMERA RING mode. Window --camera against THIS camera's clips "
                             "(nearest sample_data in time per anchor frame) instead of its own "
                             "sweep stream, and anchor the trajectory's ego-0 on the ANCHOR clip's "
                             "frame-0 ego pose. MUST be passed with the SAME value as the companion "
                             "extract_nuscenes_cameras.py run, or the cam and traj JSONs describe "
                             "different windows (see src/multicam_anchor.py).")
    parser.add_argument("--max_anchor_dt_ms", type=float, default=110.0,
                        help="Alignment gate for --anchor_camera: DROP a clip whose worst "
                             "per-frame residual exceeds this. The nuScenes cameras run at ~10 Hz "
                             "(measured median interval 100.0 ms, NOT 1/12 s), so the ideal residual "
                             "is <= 50 ms and a dropped sweep in the target camera forces the "
                             "adjacent one, i.e. up to ~1 interval. 110 ms covers that; anything "
                             "beyond is a real sensor dropout and the clip is discarded.")
    parser.add_argument("--max_drop_frac", type=float, default=0.05,
                        help="Abort if MORE than this fraction of clips is dropped by the alignment "
                             "gate. A few per mille is sensor dropouts; several percent means the "
                             "anchoring itself is mis-wired and must not be papered over.")
    args = parser.parse_args()
    if args.anchor_camera is not None and args.cam_suffix is None:
        parser.error("--anchor_camera requires --cam_suffix (the ring stems are camera-suffixed)")

    clips_dir = Path(args.clips_dir)
    assert clips_dir.exists(), f"{clips_dir} does not exist"
    output_dir = Path(args.output_dir) if args.output_dir else clips_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading NuScenes {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    splits = create_splits_scenes()
    train_scenes = set(splits["train"])
    val_scenes = set(splits["val"])
    scene_by_name = {s["name"]: s for s in nusc.scene}

    train_entries, val_entries = [], []
    stats = {"train": 0, "val": 0, "missing_mp4": 0, "dropped_dt": 0,
             "worst_dropped_ms": 0.0, "dt_ms_all": []}

    for scene_name, scene in tqdm(scene_by_name.items(), desc="Scenes"):
        if scene_name in train_scenes:
            split = "train"
            out_subdir = clips_dir / "train"
            target = train_entries
        elif scene_name in val_scenes:
            split = "val"
            out_subdir = clips_dir / "val"
            target = val_entries
        else:
            continue

        # Ring mode: the ANCHOR camera owns the clip list and the ego-0 frame (see
        # src/multicam_anchor.py). Legacy: this camera's own stream, windowed by index.
        if args.anchor_camera is not None:
            anchor_frames = get_scene_cam_frames(nusc, scene, camera=args.anchor_camera)
            if len(anchor_frames) < int(2.0 * args.fps):
                continue
            anchor_clips = frames_to_clips(
                anchor_frames, clip_duration_s=args.clip_duration,
                overlap_s=args.overlap, fps=args.fps)
            target_frames = (None if args.camera == args.anchor_camera
                             else get_scene_cam_frames(nusc, scene, camera=args.camera))
            clips, worst_dt_list = anchored_clips(anchor_clips, target_frames)
            # A clip whose worst per-frame residual exceeds the gate is DROPPED, not fatal: at ~10 Hz
            # the ideal residual is <= 50 ms, and the occasional dropped sweep in the target camera
            # pushes a handful of clips past it. Aborting would kill an 850-scene extraction on one
            # missing sweep. Every drop is counted and reported at the end -- never silent.
            anchor_poses = [anchor_ego0_matrix(nusc, c, ego_pose_matrix) for c in anchor_clips]
            stats["dt_ms_all"].extend(worst_dt_list)
            keep = [i for i, w in enumerate(worst_dt_list) if w <= args.max_anchor_dt_ms]
            stats["dropped_dt"] += len(clips) - len(keep)
            if len(keep) < len(clips):
                stats["worst_dropped_ms"] = max(stats["worst_dropped_ms"],
                                                max(worst_dt_list[i] for i in range(len(clips))
                                                    if i not in set(keep)))
            drop_idx = set(range(len(clips))) - set(keep)
        else:
            frames = get_scene_cam_frames(nusc, scene, camera=args.camera)
            if len(frames) < int(2.0 * args.fps):
                continue
            clips = frames_to_clips(
                frames,
                clip_duration_s=args.clip_duration,
                overlap_s=args.overlap,
                fps=args.fps,
            )
            anchor_poses = [None] * len(clips)
            drop_idx = set()

        cam_suffix = f"_{args.cam_suffix}" if args.cam_suffix else ""
        for clip_idx, clip_frames in enumerate(clips):
            if clip_idx in drop_idx:
                continue
            clip_name = f"{scene_name}_clip{clip_idx:03d}{cam_suffix}"
            mp4_path = out_subdir / f"{clip_name}.mp4"
            if not (args.skip_mp4_check or mp4_path.exists()):
                stats["missing_mp4"] += 1
                continue

            entry = build_clip_entry(
                nusc=nusc,
                clip_frames=clip_frames,
                scene_name=scene_name,
                clip_idx=clip_idx,
                mp4_rel_path=str(mp4_path.relative_to(clips_dir)),
                camera=args.camera if args.cam_suffix else None,
                T_global_ego0=anchor_poses[clip_idx],
                cam_short=args.cam_suffix,
            )
            target.append(entry)
            stats[split] += 1

    # Write one JSON per split, inside its own subfolder, same top-level
    # layout as vista_nuscenes_val_traj.json (a list of dicts).
    train_subdir = output_dir / "train"
    val_subdir = output_dir / "val"
    train_subdir.mkdir(parents=True, exist_ok=True)
    val_subdir.mkdir(parents=True, exist_ok=True)

    cam_tag = f"_{args.cam_suffix}" if args.cam_suffix else ""
    train_out = train_subdir / f"nuscenes_clips_train_traj{cam_tag}.json"
    val_out = val_subdir / f"nuscenes_clips_val_traj{cam_tag}.json"
    with open(train_out, "w") as f:
        json.dump(train_entries, f)
    with open(val_out, "w") as f:
        json.dump(val_entries, f)

    print("\n=== Trajectory extraction summary ===")
    print(f"Train clips written: {stats['train']}  ->  {train_out}")
    print(f"Val   clips written: {stats['val']}  ->  {val_out}")
    print(f"Missing mp4:         {stats['missing_mp4']}")
    if args.anchor_camera is not None:
        import statistics as _st
        _d = stats["dt_ms_all"]
        _n = stats["train"] + stats["val"] + stats["dropped_dt"]
        _frac = stats["dropped_dt"] / max(1, _n)
        print(f"Ring anchor:         {args.anchor_camera}")
        if _d:
            _s = sorted(_d)
            print(f"  worst per-frame offset per clip: median {_st.median(_s):.1f} ms | "
                  f"p99 {_s[int(0.99 * (len(_s) - 1))]:.1f} ms | max {max(_s):.1f} ms")
        print(f"  clips DROPPED over {args.max_anchor_dt_ms} ms : {stats['dropped_dt']} "
              f"({100 * _frac:.3f} %), worst dropped {stats['worst_dropped_ms']:.1f} ms")
        if _frac > args.max_drop_frac:
            raise SystemExit(
                f"ERROR: {100 * _frac:.2f} % of clips dropped by the alignment gate "
                f"(> --max_drop_frac {100 * args.max_drop_frac:.2f} %). That is not sensor "
                f"dropouts — the anchoring is mis-wired. Refusing to write a half-broken ring."
            )


if __name__ == "__main__":
    main()