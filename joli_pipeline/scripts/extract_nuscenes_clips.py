"""
Extract NuScenes camera frames into MP4 video clips.

- Uses official train/val split
- Clips of ~5 seconds with ~3 seconds overlap
- Frames ordered by timestamp (not filename)
- Native ~12 Hz framerate preserved
- Output: nuscenes_clips/train/ and nuscenes_clips/val/

Defaults to CAM_FRONT (legacy behaviour, no filename suffix). For multi-camera
datasets, pass --camera CAM_FRONT_LEFT --cam_suffix left to produce
``scene-XXXX_clipYYY_left.mp4`` files alongside the front ones.
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from tqdm import tqdm


def get_scene_cam_frames(nusc, scene, camera="CAM_FRONT"):
    """Get all sample_data entries of ``camera`` for a scene, ordered by timestamp."""
    sample_token = scene["first_sample_token"]
    last_sample_token = scene["last_sample_token"]

    frames = []

    sample = nusc.get("sample", sample_token)
    while True:
        cam_token = sample["data"][camera]
        cam_data = nusc.get("sample_data", cam_token)
        frames.append({
            "filename": os.path.join(nusc.dataroot, cam_data["filename"]),
            "timestamp": cam_data["timestamp"],
        })

        next_sd_token = cam_data["next"]
        while next_sd_token:
            next_sd = nusc.get("sample_data", next_sd_token)
            if next_sd["is_key_frame"]:
                break
            frames.append({
                "filename": os.path.join(nusc.dataroot, next_sd["filename"]),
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
    """Split a list of frames into uniform clips.

    Args:
        frames: list of frame dicts with 'filename' and 'timestamp'
        clip_duration_s: target clip duration in seconds (4.75s = 57 frames @ 12Hz, LTX bucket 8n+1)
        overlap_s: overlap between consecutive clips in seconds
        fps: framerate for the output video

    Returns:
        list of lists of frame dicts (all of length clip_frames)
    """
    clip_frames = int(clip_duration_s * fps)  # 57 frames at 12Hz
    step_frames = int((clip_duration_s - overlap_s) * fps)

    clips = []
    start = 0
    while start + clip_frames <= len(frames):
        clips.append(frames[start : start + clip_frames])
        start += step_frames

    return clips


def write_clip_to_mp4(frame_list, output_path, fps=12):
    """Write a list of frame file paths to an MP4 video."""
    if not frame_list:
        return False

    # Read first frame to get dimensions
    first_frame = cv2.imread(frame_list[0]["filename"])
    if first_frame is None:
        print(f"  Warning: Could not read {frame_list[0]['filename']}")
        return False
    h, w = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    writer.write(first_frame)
    for frame_info in frame_list[1:]:
        img = cv2.imread(frame_info["filename"])
        if img is not None:
            writer.write(img)
        else:
            print(f"  Warning: Could not read {frame_info['filename']}")

    writer.release()
    return True


def main():
    parser = argparse.ArgumentParser(description="Extract NuScenes camera clips")
    parser.add_argument(
        "--dataroot",
        type=str,
        default="data/nuscenes",
        help="Path to NuScenes dataset root",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="CAM_FRONT",
        choices=["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                 "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"],
        help="Which nuScenes camera channel to extract.",
    )
    parser.add_argument(
        "--cam_suffix",
        type=str,
        default=None,
        help="Suffix appended to clip filenames (e.g. 'front', 'left', 'right'). "
             "If None, no suffix is added (legacy single-camera behaviour).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1.0-trainval",
        help="NuScenes version",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/nuscenes_clips",
        help="Output directory for clips",
    )
    parser.add_argument(
        "--clip_duration",
        type=float,
        default=4.75,
        help="Clip duration in seconds (4.75s = 57 frames @ 12Hz, LTX bucket 8n+1)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=3.0,
        help="Overlap between clips in seconds",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=12,
        help="Output video FPS (NuScenes native is ~12Hz)",
    )
    args = parser.parse_args()

    # Create output directories
    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Load NuScenes
    print(f"Loading NuScenes {args.version} from {args.dataroot}...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    # Get official train/val splits
    splits = create_splits_scenes()
    train_scenes = set(splits["train"])
    val_scenes = set(splits["val"])

    print(f"Official split: {len(train_scenes)} train scenes, {len(val_scenes)} val scenes")

    # Build scene name -> scene mapping
    scene_by_name = {scene["name"]: scene for scene in nusc.scene}

    # Stats
    stats = {"train": {"scenes": 0, "clips": 0}, "val": {"scenes": 0, "clips": 0}}

    # Process each scene
    all_scenes = list(scene_by_name.keys())
    for scene_name in tqdm(all_scenes, desc="Processing scenes"):
        scene = scene_by_name[scene_name]

        # Determine split
        if scene_name in train_scenes:
            split = "train"
            out_dir = train_dir
        elif scene_name in val_scenes:
            split = "val"
            out_dir = val_dir
        else:
            continue  # Skip test scenes or unknown

        # Extract camera frames
        frames = get_scene_cam_frames(nusc, scene, camera=args.camera)
        if len(frames) < int(2.0 * args.fps):
            print(f"  Skipping {scene_name}: only {len(frames)} frames")
            continue

        # Split into clips
        clips = frames_to_clips(
            frames,
            clip_duration_s=args.clip_duration,
            overlap_s=args.overlap,
            fps=args.fps,
        )

        stats[split]["scenes"] += 1

        # Write each clip (skip if mp4 already exists, for idempotent reruns).
        cam_suffix = f"_{args.cam_suffix}" if args.cam_suffix else ""
        for clip_idx, clip_frames in enumerate(clips):
            clip_name = f"{scene_name}_clip{clip_idx:03d}{cam_suffix}.mp4"
            clip_path = out_dir / clip_name
            if clip_path.exists():
                stats[split]["clips"] += 1
                continue
            success = write_clip_to_mp4(clip_frames, clip_path, fps=args.fps)
            if success:
                stats[split]["clips"] += 1

    # Print summary
    print("\n=== Extraction Summary ===")
    print(f"Train: {stats['train']['scenes']} scenes -> {stats['train']['clips']} clips")
    print(f"Val:   {stats['val']['scenes']} scenes -> {stats['val']['clips']} clips")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()