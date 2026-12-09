"""Materialise the OpenDV val clips chosen by ``build_opendv_clip_index.py``.

Writes the sibling tree ``data/opendv_clips/val/`` in the layout the
existing scripts consume, so ``--dataset opendv`` can be wired the way ``vista`` was:

    <root>/val/<stem>.mp4                    57 frames @ 12 fps, 1280x704, h264/yuv420p
    <root>/val/opendv_clips_val_traj.json    the GRID only (frames/timestamps/dt), no trajectory
    <root>/val/opendv_clips_val_cam.json     T_ego_cam = IDENTITY, src_hw, intrinsics left null
    <root>/val/dataset.json

**1280x704 is not arbitrary**: it is the canvas MAD's ``OpenDV_Poses`` were extracted on, and the
overlay gate proved their canvas is a plain resize of the full frame (skeletons land on the cars
with no crop). Storing at that size makes the published keypoint coordinates directly usable.

**Why the traj json carries no trajectory.** OpenDV has no ego poses. ``build_entry`` in
``extract_traj_from_generated.py`` only reads ``frames`` / ``timestamps_us`` / ``dt_from_start_s`` /
``scene_name`` / ``clip_idx`` / ``mp4`` / ``traj_convention`` from the GT entry, so a grid-only file
is enough to run the OccAny+ pass. The extracted poses come back in the OccAny output json and are
folded into ``opendv_clips_val_cam.json`` (``T_ego0_ego``) afterwards, which is what the raxel needs.

**Why T_ego_cam is the identity.** nuScenes ships a CAM_FRONT->ego extrinsic; OpenDV has no rig and
the camera IS the ego reference. ``extract_traj_from_generated.py --cam-json`` already supports a
per-clip extrinsic (added for NCore), so no code change is needed.

**`--split train`** writes the same layout under ``<root>/train/`` (manifests
``opendv_clips_train_*.json``) from another index: the clips of the train-vs-val floor
(``build_opendv_floor.py``), cut with exactly the same ffmpeg command as val.

Runs in the **v3dpa venv** (cv2 + ffmpeg). CPU only, shardable.

Usage:
    python scripts/build_opendv_segments.py --self-test
    python scripts/build_opendv_segments.py --phase json
    python scripts/build_opendv_segments.py --phase mp4 --limit 8          # pilot
    python scripts/build_opendv_segments.py --phase mp4 --num-shards 12 --shard-idx 0
    python scripts/build_opendv_segments.py --gate 4                       # timing check
    python scripts/build_opendv_segments.py --split train --index data/opendv_floor_train_index.json \
        --which full --phase mp4 --num-shards 14 --shard-idx 0             # floor pool
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INDEX = REPO_ROOT / "data/opendv_val_mad5k_clip_index.json"
DEFAULT_OUT_ROOT = Path("data/opendv_clips")

POSE_FPS = 12.0
OUT_W, OUT_H = 1280, 704


def ffmpeg_bin() -> str:
    """Conda's ffmpeg is built WITHOUT libx264 (it rejects even `-preset`), so prefer the
    binary imageio-ffmpeg bundles -- the same one `src.viz_dual.write_mp4` relies on."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return "ffmpeg"

TRAJ_CONVENTION = {
    "traj": "flat [x0,y0,...,xN-1,yN-1], meters, ego at frame 0, "
            "Vista convention: x=right, y=forward",
    "traj_xyz_ego": "nuScenes ego convention: x=forward, y=left, z=up",
}

IDENTITY_4X4 = [[1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]]


def source_path(video: dict, videos_root: str | None) -> str:
    """Absolute path of the source video, optionally re-rooted.

    The index may store either a relative video path or an absolute path from another machine.
    `--videos-root <dir>` re-roots it onto a staged copy (same `<channel>/<file>` layout).
    """
    if not videos_root:
        return video["path"]
    parts = video["path"].split("/videos/", 1)
    rel = parts[1] if len(parts) == 2 else video["path"].removeprefix("videos/")
    return str(Path(videos_root).expanduser() / rel)


def select_clips(index: dict, which: str) -> list[dict]:
    clips = index["clips"]
    if which == "full":
        return [c for c in clips if c["in_full"]]
    if which == "h25":
        return list(clips)
    return list(clips)


def n_frames_for(index: dict, which: str) -> int:
    """Frames to decode. We always cut the 25-frame pass out of the 57-frame clips."""
    return int(index["meta"]["frames_full"]) if which != "h25only" \
        else int(index["meta"]["frames_h25"])


def ffmpeg_cmd(src: str, t0: float, n: int, out: Path, out_w: int, out_h: int,
               crf: int) -> list[str]:
    """Decode `n` frames on a 12 fps grid starting at `t0`, resized to out_w x out_h.

    ``-ss`` BEFORE ``-i`` is the accurate-and-fast form in modern ffmpeg (it decodes from the
    preceding keyframe), and the ``fps`` filter's grid is then anchored on the seek point.
    Output frame k is the LAST source frame with round(12 (t - t0)) <= k, i.e. the last one
    before ``t0 + (k + 0.5)/12`` -- not the nearest to ``t0 + k/12`` (checked against ffmpeg 7.0.2
    by frame checksum, errors.md 2026-10-12): frames lag the nominal grid by up to 1/24 s.
    """
    return [
        ffmpeg_bin(), "-nostdin", "-loglevel", "error",
        "-ss", f"{t0:.6f}", "-i", src,
        "-vf", f"fps={POSE_FPS:g},scale={out_w}:{out_h}:flags=bicubic",
        "-frames:v", str(n),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-an", "-y", str(out),
    ]


def count_frames(path: Path) -> int:
    """Frame count via ffmpeg, NOT ffprobe.

    imageio-ffmpeg ships only `ffmpeg`, and the containerised pools (impala/lada/mustang) have
    neither ffprobe nor the original video directory -- so anything that must run there uses `ffmpeg` alone.
    """
    import imageio_ffmpeg
    n, _secs = imageio_ffmpeg.count_frames_and_secs(str(path))
    return int(n)


# ------------------------------------------------------------------------- phases ----

def phase_mp4(index: dict, args) -> None:
    out_dir = Path(args.out_root).expanduser() / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / ".tmp"
    tmp_dir.mkdir(exist_ok=True)

    clips = select_clips(index, args.which)
    clips = clips[args.shard_idx::args.num_shards]
    if args.limit:
        clips = clips[:args.limit]
    n = n_frames_for(index, args.which)

    done = skipped = failed = 0
    for i, c in enumerate(clips):
        out = out_dir / f"{c['stem']}.mp4"
        if out.is_file() and out.stat().st_size > 0 and not args.overwrite:
            skipped += 1
            continue
        v = index["videos"][c["scene"]]
        tmp = tmp_dir / f"{c['stem']}.mp4"
        try:
            subprocess.run(ffmpeg_cmd(source_path(v, args.videos_root),
                                      c["start_time_s"], n, tmp,
                                      args.out_hw[1], args.out_hw[0], args.crf), check=True)
            got = count_frames(tmp)
            if got != n:
                raise RuntimeError(f"{got} frames written, expected {n}")
            tmp.replace(out)
            done += 1
        except Exception as e:  # noqa: BLE001 - one bad clip must not kill a shard
            print(f"[fail] {c['stem']}: {e}")
            tmp.unlink(missing_ok=True)
            failed += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(clips)}  done={done} skipped={skipped} failed={failed}")
    print(f"[mp4] shard {args.shard_idx}/{args.num_shards}: "
          f"done={done} skipped={skipped} failed={failed} (of {len(clips)})")


def grid_manifests(index: dict, which: str, split: str,
                   out_hw: tuple[int, int]) -> tuple[list[dict], list[dict], int]:
    """The grid-only traj/cam manifests of the selected clips, in memory.

    Split out of `phase_json` so that `build_opendv_floor.py` can fold from a fresh grid instead of
    re-reading manifests a previous fold may already have overwritten."""
    clips = select_clips(index, which)
    n = n_frames_for(index, which)

    traj, cam = [], []
    for c in clips:
        v = index["videos"][c["scene"]]
        dt = [k / POSE_FPS for k in range(n)]
        traj.append({
            "frames": [f"{v['video_id']}#{c['start_pose_frame'] + k}" for k in range(n)],
            "traj": None,
            "scene_name": c["scene"],
            "clip_idx": int(c["clip_idx"]),
            "mp4": f"{split}/{c['stem']}.mp4",
            "num_frames": n,
            "timestamps_us": [int(round((c["start_time_s"] + d) * 1e6)) for d in dt],
            "dt_from_start_s": dt,
            "traj_xyz_ego": None,
            "yaw_ego": None,
            "traj_convention": TRAJ_CONVENTION,
            "dataset": "opendv",
            "video_id": v["video_id"],
            "start_pose_frame": c["start_pose_frame"],
            "start_time_s": c["start_time_s"],
        })
        cam.append({
            "scene_name": c["scene"],
            "clip_idx": int(c["clip_idx"]),
            "mp4": f"{split}/{c['stem']}.mp4",
            "num_frames": n,
            # Filled by the OccAny+ pass (focal from `pts3d_local`, poses from `c2w`).
            "cam_intrinsics": None,
            "src_hw": [out_hw[0], out_hw[1]],
            "T_ego_cam": IDENTITY_4X4,
            "T_ego0_ego": None,
            "dataset": "opendv",
        })
    return traj, cam, n


def phase_json(index: dict, args) -> None:
    out_dir = Path(args.out_root).expanduser() / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    traj, cam, n = grid_manifests(index, args.which, args.split, tuple(args.out_hw))

    for name, payload in ((f"opendv_clips_{args.split}_traj.json", traj),
                          (f"opendv_clips_{args.split}_cam.json", cam),
                          ("dataset.json", {"name": "opendv", "split": args.split,
                                            "fps": POSE_FPS, "num_frames": n,
                                            "resolution_hw": list(args.out_hw),
                                            "n_clips": len(traj),
                                            "n_full": index["meta"]["n_full"],
                                            "index": str(Path(args.index).name)})):
        p = out_dir / name
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.rename(p)
        print(f"[write] {p}")


def phase_gate(index: dict, args) -> None:
    """Check that frame k of a written mp4 IS the source frame at `t0 + k/12`.

    Decodes frame k out of the clip and, separately, seeks the source video to `t0 + k/12`;
    the two must match. This is what proves the `fps` filter's grid is anchored on the seek
    point rather than on the source's own timeline.
    """
    import cv2
    import numpy as np

    out_dir = Path(args.out_root).expanduser() / args.split
    clips = [c for c in select_clips(index, args.which)
             if (out_dir / f"{c['stem']}.mp4").is_file()][:args.gate]
    if not clips:
        print("[gate] no mp4 written yet")
        return
    for c in clips:
        v = index["videos"][c["scene"]]
        cap = cv2.VideoCapture(str(out_dir / f"{c['stem']}.mp4"))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        for k in (0, len(frames) // 2, len(frames) - 1):
            t = c["start_time_s"] + k / POSE_FPS
            # The 12 fps grid never lands exactly on a 29.97/59.94 fps source instant, so the
            # `fps` filter and this probe can round a tie to opposite neighbours. Search +-1
            # SOURCE frame and report which one matched: what must not happen is drift, i.e. an
            # offset that grows along the clip or exceeds one source frame.
            best = (1e9, None)
            for d in (0, -1, 1):
                tt = t + d / v["avg_fps"]
                tmp = out_dir / ".gate.png"
                subprocess.run([ffmpeg_bin(), "-nostdin", "-loglevel", "error", "-ss",
                                f"{tt:.6f}", "-i", v["path"], "-frames:v", "1", "-y", str(tmp)],
                               check=True)
                ref = cv2.resize(cv2.imread(str(tmp)), (args.out_hw[1], args.out_hw[0]),
                                 interpolation=cv2.INTER_AREA)
                tmp.unlink(missing_ok=True)
                mae = float(np.abs(frames[k].astype(np.float32) - ref.astype(np.float32)).mean())
                if mae < best[0]:
                    best = (mae, d)
            mae, d = best
            print(f"  {c['stem']} frame {k:>2}  best MAE = {mae:5.2f} at source offset {d:+d} "
                  f"({d / v['avg_fps'] * 1000:+.0f} ms)   "
                  f"{'OK' if mae < 12 else '*** MISMATCH ***'}")


def self_test() -> None:
    cmd = ffmpeg_cmd("/x.mp4", 12.5, 57, Path("/o.mp4"), 1280, 704, 18)
    assert Path(cmd[0]).name.startswith("ffmpeg")
    assert cmd[cmd.index("-ss") + 1] == "12.500000"
    assert cmd.index("-ss") < cmd.index("-i"), "-ss must precede -i (accurate fast seek)"
    assert "fps=12,scale=1280:704:flags=bicubic" in cmd
    assert cmd[cmd.index("-frames:v") + 1] == "57"
    idx = {"meta": {"frames_full": 57, "frames_h25": 25},
           "clips": [{"in_full": True}, {"in_full": False}]}
    assert len(select_clips(idx, "full")) == 1
    assert len(select_clips(idx, "h25")) == 2
    assert n_frames_for(idx, "full") == 57
    dt = [k / POSE_FPS for k in range(57)]
    assert abs(dt[-1] - 56 / 12) < 1e-9 and abs(dt[-1] - 4.6667) < 1e-3
    v = {"path": "/example/videos/Ch/a.mp4"}
    assert source_path(v, None) == v["path"]
    assert source_path(v, "/d/opendv_videos") == "/d/opendv_videos/Ch/a.mp4"
    assert source_path({"path": "/nested/videos/A/videos/b.mp4"}, "/r") == "/r/A/videos/b.mp4"
    gidx = {"meta": {"frames_full": 57, "frames_h25": 25},
            "videos": {"scene-9101": {"video_id": "abc"}},
            "clips": [{"in_full": True, "scene": "scene-9101", "clip_idx": 3, "stem": "scene-9101_clip003",
                       "start_pose_frame": 10, "start_time_s": 100.0}]}
    traj, cam, n = grid_manifests(gidx, "full", "train", (OUT_H, OUT_W))
    assert n == 57 and traj[0]["mp4"] == cam[0]["mp4"] == "train/scene-9101_clip003.mp4"
    assert cam[0]["T_ego_cam"] == IDENTITY_4X4 and cam[0]["src_hw"] == [OUT_H, OUT_W]
    assert traj[0]["frames"][0] == "abc#10" and traj[0]["timestamps_us"][0] == 100_000_000
    print("build_opendv_segments self-test: OK")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", default=str(DEFAULT_INDEX))
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    p.add_argument("--phase", choices=["mp4", "json"], default=None)
    p.add_argument("--which", choices=["full", "h25"], default="h25",
                   help="'full' = the 1348 only; 'h25' = all 5369 (the 1348 are a subset)")
    p.add_argument("--split", default="val",
                   help="sub-directory of --out-root and manifest name: 'val', or 'train' for the "
                        "floor pool built by build_opendv_floor.py")
    p.add_argument("--out-hw", type=int, nargs=2, default=(OUT_H, OUT_W), metavar=("H", "W"))
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--videos-root", default=None,
                   help="re-root the source videos (a staged copy with the "
                        "same channel/file layout)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--gate", type=int, default=0)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test()
        return
    index = json.load(open(Path(args.index).expanduser()))
    if args.phase == "json":
        phase_json(index, args)
    elif args.phase == "mp4":
        phase_mp4(index, args)
    if args.gate:
        phase_gate(index, args)
    if not args.phase and not args.gate:
        sys.exit("nothing to do: pass --phase json|mp4 and/or --gate N")


if __name__ == "__main__":
    main()
