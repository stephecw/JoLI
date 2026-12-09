"""
Materialise a *slice* of clips as .mp4 files in a staging directory, straight
from the nuScenes JPEGs listed in a trajectory JSON.

Rationale — the mp4-less preprocessing pipeline
-----------------------------------------------
The legacy `build_aug_dataset.sh` wrote every clip as a permanent .mp4 next to
its .pt files (~187 GB for 3 cameras). Nothing downstream of preprocessing ever
reads those mp4s again: training consumes only `.precomputed/{latents,
conditions,raxel_latents}/<stem>.pt`. So `build_aug_dataset_back.sh` instead
materialises clips CHUNK BY CHUNK into a staging dir (tmpfs by default),
captions + VAE-encodes the chunk, and deletes it. Only the .pt files persist.

This script is the "materialise" step. It deliberately does NOT import the
nuScenes devkit: the trajectory JSON produced by `extract_nuscenes_traj.py`
already carries, per clip, the ordered list of source frame paths (relative to
the nuScenes dataroot) under the "frames" key — everything needed to rebuild
the exact same video.

Encoding matches `extract_nuscenes_clips.py::write_clip_to_mp4` exactly (same
mp4v FourCC, same fps, same frame order) so the resulting latents are
statistically identical to those of the already-built front/left/right cameras,
which were encoded through that same lossy path.

Usage:
    python materialize_clip_mp4s.py \
        --traj_json <aug>/train/nuscenes_clips_train_traj_back.json \
        --dataroot data/nuscenes \
        --out_dir /dev/shm/aug_stage \
        --start 0 --end 512 --num_workers 16
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
from tqdm import tqdm


def entry_stem(entry: dict) -> str:
    """Canonical .pt / .mp4 basename — must match src.plucker.entry_stem."""
    base = f"{entry['scene_name']}_clip{entry['clip_idx']:03d}"
    cam_short = entry.get("cam_short")
    return f"{base}_{cam_short}" if cam_short else base


def write_clip_to_mp4(frame_paths: list[str], output_path: Path, fps: int = 12) -> bool:
    """Write a list of frame image paths to an MP4.

    Byte-for-byte the same encoder settings as
    extract_nuscenes_clips.py::write_clip_to_mp4.
    """
    if not frame_paths:
        return False

    first_frame = cv2.imread(frame_paths[0])
    if first_frame is None:
        print(f"  Warning: Could not read {frame_paths[0]}")
        return False
    h, w = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    writer.write(first_frame)
    for fp in frame_paths[1:]:
        img = cv2.imread(fp)
        if img is not None:
            writer.write(img)
        else:
            print(f"  Warning: Could not read {fp}")

    writer.release()
    return True


def _materialize_one(task: tuple[str, list[str], str, int]) -> tuple[str, bool]:
    stem, frame_paths, out_path, fps = task
    # OpenCV spawns its own thread pool per process; with N worker processes that
    # oversubscribes the node badly. One thread per worker is faster here.
    cv2.setNumThreads(1)
    ok = write_clip_to_mp4(frame_paths, Path(out_path), fps=fps)
    return stem, ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj_json", type=Path, required=True,
                   help="Per-camera trajectory JSON (carries the 'frames' lists).")
    p.add_argument("--dataroot", type=str, default="data/nuscenes",
                   help="nuScenes root the 'frames' paths are relative to.")
    p.add_argument("--out_dir", type=Path, required=True,
                   help="Staging directory the .mp4 files are written to.")
    p.add_argument("--start", type=int, default=0,
                   help="First clip index of the slice (inclusive).")
    p.add_argument("--end", type=int, default=-1,
                   help="Last clip index of the slice (exclusive); -1 = to the end.")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--num_workers", type=int, default=8,
                   help="Parallel encoder processes.")
    p.add_argument("--skip_existing_pt", type=Path, default=None,
                   help="If given, a clip whose <stem>.pt already exists in this "
                        "directory is not materialised (idempotent reruns).")
    p.add_argument("--manifest", type=Path, default=None,
                   help="Where to write the list of stems actually materialised "
                        "(JSON list). Defaults to <out_dir>/_manifest.json.")
    p.add_argument("--expect_frames", type=int, default=57,
                   help="Refuse to encode a clip that does not have exactly this many "
                        "frames (0 disables). Every camera must yield full 57-frame "
                        "windows — frames_to_clips already drops the short trailing "
                        "window of each scene — and a short clip would silently break "
                        "the 768x448x57 LTX resolution bucket downstream.")
    args = p.parse_args()

    with open(args.traj_json) as f:
        entries = json.load(f)

    end = len(entries) if args.end < 0 else min(args.end, len(entries))
    sliced = entries[args.start:end]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataroot = Path(args.dataroot)

    tasks = []
    skipped = 0
    wrong_len = []
    for e in sliced:
        stem = entry_stem(e)
        if args.skip_existing_pt is not None and (args.skip_existing_pt / f"{stem}.pt").exists():
            skipped += 1
            continue
        frame_paths = [str(dataroot / fn) for fn in e["frames"]]
        if args.expect_frames and len(frame_paths) != args.expect_frames:
            wrong_len.append((stem, len(frame_paths)))
            continue
        tasks.append((stem, frame_paths, str(args.out_dir / f"{stem}.mp4"), args.fps))

    if wrong_len:
        print(f"[ERROR] {len(wrong_len)} clip(s) do not have {args.expect_frames} frames "
              f"(would break the 768x448x57 bucket): {wrong_len[:5]}")
        raise SystemExit(1)

    print(f"slice [{args.start}:{end}) of {len(entries)} clips "
          f"-> {len(tasks)} to encode ({skipped} already precomputed)")

    done: list[str] = []
    failed: list[str] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futures = [ex.submit(_materialize_one, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="encoding"):
                stem, ok = fut.result()
                (done if ok else failed).append(stem)

    manifest = args.manifest or (args.out_dir / "_manifest.json")
    with open(manifest, "w") as f:
        json.dump(sorted(done), f)

    print(f"materialised {len(done)} mp4 -> {args.out_dir}")
    print(f"manifest: {manifest}")
    if failed:
        print(f"[ERROR] {len(failed)} clips failed to encode, e.g. {failed[:5]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
