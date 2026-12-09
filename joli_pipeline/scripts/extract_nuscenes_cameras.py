"""
Extract per-clip camera parameters from NuScenes, aligned with the same clips
as `extract_nuscenes_traj.py` (same scene filtering, clip windowing, and frame
ordering). Output is a parallel JSON file containing only what is needed to
compute Plücker / raxel embeddings on the fly:

    [
        {
            "scene_name":    "scene-0003",
            "clip_idx":      0,
            "mp4":           "val/scene-0003_clip000.mp4",
            "num_frames":    60,
            "cam_intrinsics": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            "src_hw":        [900, 1600],
            "T_ego_cam":     [[...]],              # 4x4, camera -> ego (constant per scene)
            "T_ego0_ego":    [[[...]], ...],       # N x 4x4, ego_t -> ego_0 (full 6-DoF)
            # Optional (only when --cam_suffix is set):
            "camera":        "CAM_FRONT_LEFT",
            "cam_short":     "left"
        },
        ...
    ]

Defaults to CAM_FRONT (legacy behaviour, no camera suffix in mp4 filenames or
JSON). For multi-camera datasets, pass --camera CAM_FRONT_LEFT --cam_suffix left.

Usage:
    python extract_nuscenes_cameras.py \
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
from pyquaternion import Quaternion
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.multicam_anchor import (  # noqa: E402
    RING_CHANNEL_TO_SHORT,
    anchor_ego0_matrix,
    anchored_clips,
)


# frame listing (must match extract_nuscenes_traj.py exactly)

def get_scene_cam_frames(nusc, scene, camera="CAM_FRONT"):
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
    M = np.eye(4)
    M[:3, :3] = Quaternion(ego_pose["rotation"]).rotation_matrix
    M[:3, 3] = np.asarray(ego_pose["translation"])
    return M


def calib_to_T_ego_cam(calib):
    T = np.eye(4)
    T[:3, :3] = Quaternion(calib["rotation"]).rotation_matrix
    T[:3, 3] = np.asarray(calib["translation"])
    return T


# per-clip extraction

def build_clip_entry_cam(nusc, clip_frames, scene_name, clip_idx, mp4_rel_path,
                         camera=None, cam_short=None, T_global_ego0=None):
    """Per-clip camera parameters.

    ``T_global_ego0`` (multi-camera ring only) overrides the ego-0 anchor: instead of this camera's
    OWN frame 0, the poses are expressed against the shared anchor pose, so all six views and the
    LiDAR live in ONE ego-0 frame. See ``src/multicam_anchor.py`` for why that is load-bearing.
    """
    first_sd = nusc.get("sample_data", clip_frames[0]["sd_token"])
    calib = nusc.get("calibrated_sensor", first_sd["calibrated_sensor_token"])
    K = np.asarray(calib["camera_intrinsic"], dtype=np.float64)
    assert K.shape == (3, 3), f"expected 3x3 intrinsics, got {K.shape}"
    T_ego_cam = calib_to_T_ego_cam(calib)
    src_h, src_w = int(first_sd["height"]), int(first_sd["width"])

    T_global_egos = []
    for fr in clip_frames:
        sd = nusc.get("sample_data", fr["sd_token"])
        ep = nusc.get("ego_pose", sd["ego_pose_token"])
        T_global_egos.append(ego_pose_matrix(ep))

    anchor = T_global_egos[0] if T_global_ego0 is None else T_global_ego0
    T_ego0_global = np.linalg.inv(anchor)
    T_ego0_ego_list = [T_ego0_global @ T_g for T_g in T_global_egos]

    entry = {
        "scene_name": scene_name,
        "clip_idx": clip_idx,
        "mp4": mp4_rel_path,
        "num_frames": len(clip_frames),
        "cam_intrinsics": K.tolist(),
        "src_hw": [src_h, src_w],
        "T_ego_cam": T_ego_cam.tolist(),
        "T_ego0_ego": [T.tolist() for T in T_ego0_ego_list],
    }
    if cam_short is not None:
        entry["camera"] = camera
        entry["cam_short"] = cam_short
    return entry


# main

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=str, default="data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--clips_dir", type=str,
                        default=str(Path("data/nuscenes_clips")),
                        help="Root of the extracted .mp4 clips (used only to "
                             "check mp4 existence and build relative paths).")
    parser.add_argument("--clip_duration", type=float, default=4.75)
    parser.add_argument("--overlap", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output_dir", type=str,
                        default=str(Path("data/nuscenes_clips")),
                        help="Where to save the JSON annotation files "
                             "(defaults to the DAF network storage).")
    parser.add_argument("--scenes_subset", type=int, default=None,
                        help="If set, only process the first N scenes (debug).")
    parser.add_argument("--camera", type=str, default="CAM_FRONT",
                        choices=["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                                 "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"],
                        help="Which nuScenes camera channel to extract.")
    parser.add_argument("--cam_suffix", type=str, default=None,
                        help="Suffix appended to mp4 filenames and to the output JSON "
                             "(e.g. 'front', 'left', 'right'). When set, each entry also "
                             "carries 'camera' and 'cam_short' keys for stem reconstruction.")
    parser.add_argument("--skip_mp4_check", action="store_true",
                        help="Emit an entry per clip window without requiring the .mp4 to "
                             "exist on disk. Needed by the mp4-less pipeline "
                             "(jobs/build_aug_dataset_back.sh), where clips are materialised "
                             "transiently in a staging dir and only the .pt files are kept.")
    parser.add_argument("--anchor_camera", type=str, default=None,
                        choices=list(RING_CHANNEL_TO_SHORT),
                        help="6-CAMERA RING mode. Window --camera against THIS camera's clips "
                             "(nearest sample_data in time per anchor frame) instead of its own "
                             "sweep stream, and anchor T_ego0_ego on the ANCHOR clip's frame-0 ego "
                             "pose. Gives all cameras one clip list, one clip count and ONE shared "
                             "ego-0 frame -- required for joint 6-camera generation (see "
                             "src/multicam_anchor.py). Without it, each camera is windowed "
                             "independently and the views desync by ~300 ms median.")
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

    clips_dir = Path(args.clips_dir).expanduser()
    assert clips_dir.exists(), f"{clips_dir} does not exist"
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading NuScenes {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    splits = create_splits_scenes()
    train_scenes = set(splits["train"])
    val_scenes = set(splits["val"])
    scene_by_name = {s["name"]: s for s in nusc.scene}
    if args.scenes_subset is not None:
        scene_by_name = dict(list(scene_by_name.items())[:args.scenes_subset])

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

        # --- clip windows --------------------------------------------------------------------
        # Ring mode: the ANCHOR camera owns the clip list; this camera contributes, per anchor
        # frame, its nearest sample_data in time. Otherwise (legacy): this camera's own stream,
        # windowed by index.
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

            entry = build_clip_entry_cam(
                nusc=nusc,
                clip_frames=clip_frames,
                scene_name=scene_name,
                clip_idx=clip_idx,
                mp4_rel_path=str(mp4_path.relative_to(clips_dir)),
                camera=args.camera if args.cam_suffix else None,
                cam_short=args.cam_suffix,
                T_global_ego0=anchor_poses[clip_idx],
            )
            target.append(entry)
            stats[split] += 1

    train_subdir = output_dir / "train"
    val_subdir = output_dir / "val"
    train_subdir.mkdir(parents=True, exist_ok=True)
    val_subdir.mkdir(parents=True, exist_ok=True)

    cam_tag = f"_{args.cam_suffix}" if args.cam_suffix else ""
    suffix = "_subset" if args.scenes_subset is not None else ""
    train_out = train_subdir / f"nuscenes_clips_train_cam{cam_tag}{suffix}.json"
    val_out = val_subdir / f"nuscenes_clips_val_cam{cam_tag}{suffix}.json"
    with open(train_out, "w") as f:
        json.dump(train_entries, f)
    with open(val_out, "w") as f:
        json.dump(val_entries, f)

    print("\n=== Camera extraction summary ===")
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
