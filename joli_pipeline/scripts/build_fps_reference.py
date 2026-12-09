"""Re-cut a directory of mp4 clips onto a target fps / frame-count grid (FPS matching).

The temporal twin of ``crop_gt_fov.py`` (which matches *aspect* for MAD): GEM generates on
a **10 fps / 47-frame** grid, while our GT clips are **12 fps / 57 frames**. To score GEM's
distributional metrics (FVD/FID/cd-FVD/FDD) fairly we build a GT reference (and the
train-vs-val floor) re-cut to the SAME 10 fps / 47-frame grid, then run ``compute_fvd.sh``
with ``DATA_DIR``/``CDFVD_CACHE_DIR``/``REFERENCE_RUN_NAME`` pointed at it (mirrors the fov32
override mechanism). The resampling is applied symmetrically to GT and the GEM-comparison
grid, so it cancels as a systematic bias.

Default ``--mode nearest``: each output frame is a *real* source frame nearest the target
time (no pixel blending -> no ghosting, faithful for a reference). ``--mode linear`` blends
the two bracketing source frames (closer to a true 12->10 resample, slight blur).

**Cosmos extension (``--duration-s`` / ``--crop`` / ``--face-blur``).** For a baseline whose output is
also FOV-cropped and/or face-blurred (Cosmos: 1280x704 cropped to 16:9, guardrail face-blur), the
reference must get the **identical** crop + blur, else the ÷floor doesn't cancel. These reuse the SAME
``src/video_grid.py`` helpers that ``adapt_cosmos_outputs.py`` uses on the generated side — pass the same
``--crop`` / ``--face-blur`` to both. ``--duration-s`` derives ``target_frames = round(duration_s *
target_fps)`` so the reference spans the SAME time window as the duration-cut generations (overrides
``--target-frames``).

Stems are preserved verbatim ({stem}.mp4) so the metric scripts' real<->fake stem pairing and
clip_classes subgrouping keep working. Runs in the **LTX trainer venv** (decord + cv2 +
imageio-ffmpeg), CPU only.

Usage:
    # GT val/train -> fps10 reference (for compute_fvd.sh DATA_DIR override + floor)
    python scripts/build_fps_reference.py --in-dir  data/nuscenes_clips/val \
                                          --out-dir data/nuscenes_clips_fps10/val \
                                          --target-fps 10 --target-frames 47

    # Cosmos fps16 reference (4.75s window, same crop + blur as adapt_cosmos_outputs.py)
    python scripts/build_fps_reference.py --in-dir  data/nuscenes_clips/val \
                                          --out-dir data/nuscenes_clips_fps16/val \
                                          --target-fps 16 --duration-s 4.75 \
                                          --crop aspect_resize:1024x576 --face-blur
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from src.viz_dual import write_mp4  # noqa: E402
from src.video_grid import apply_crop, face_blur, parse_crop  # noqa: E402


def resample_clip(frames: np.ndarray, src_fps: float, target_fps: float,
                  target_frames: int, mode: str = "nearest") -> np.ndarray:
    """Resample (T,H,W,3) onto a uniform ``target_fps`` grid of ``target_frames`` frames.

    Target time of output frame k is ``k / target_fps``. If that exceeds the source span,
    the clip is shorter than requested and we stop early (return < target_frames). Even dims
    are required for yuv420p (asserted).
    """
    t, h, w, c = frames.shape
    assert c == 3, f"expected RGB, got {c}"
    assert h % 2 == 0 and w % 2 == 0, f"odd dims {(h, w)} not yuv420p-safe"
    src_t_max = (t - 1) / src_fps
    out = []
    for k in range(target_frames):
        tk = k / target_fps
        if tk > src_t_max + 1e-6:
            break
        pos = tk * src_fps  # fractional source index
        if mode == "nearest":
            out.append(frames[min(int(round(pos)), t - 1)])
        else:  # linear
            j0 = int(np.floor(pos))
            j1 = min(j0 + 1, t - 1)
            a = pos - j0
            blend = (1 - a) * frames[j0].astype(np.float32) + a * frames[j1].astype(np.float32)
            out.append(np.clip(np.round(blend), 0, 255).astype(np.uint8))
    return np.ascontiguousarray(np.stack(out))


def _read(mp4: Path):
    from decord import VideoReader, cpu
    vr = VideoReader(str(mp4), ctx=cpu(0))
    return vr.get_batch(list(range(len(vr)))).asnumpy(), float(vr.get_avg_fps())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--target-fps", type=float, default=10.0)
    p.add_argument("--target-frames", type=int, default=47)
    p.add_argument("--duration-s", type=float, default=None,
                   help="If set, target_frames = round(duration_s * target_fps) (overrides --target-frames). "
                        "Use to span the SAME time window as duration-cut generations (Cosmos: 4.75 s).")
    p.add_argument("--mode", choices=["nearest", "linear"], default="nearest")
    p.add_argument("--src-fps", type=float, default=None, help="Override source fps (default: avg fps).")
    p.add_argument("--crop", default="none",
                   help="FOV crop (MUST match the generated side, e.g. adapt_cosmos_outputs.py --crop).")
    p.add_argument("--face-blur", action="store_true",
                   help="Apply the shared face-blur (MUST match the generated side --face-blur).")
    p.add_argument("--face-blur-ksize", type=int, default=31)
    p.add_argument("--glob", default="*.mp4")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", type=int, default=None, help="Strided shard i (i%%num_shards) for fan-out.")
    p.add_argument("--num-shards", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    in_dir = Path(args.in_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_frames = (int(round(args.duration_s * args.target_fps))
                     if args.duration_s is not None else args.target_frames)
    crop = parse_crop(args.crop)
    mp4s = sorted(in_dir.glob(args.glob))
    if args.shard is not None:
        assert args.num_shards and 0 <= args.shard < args.num_shards, (args.shard, args.num_shards)
        mp4s = [m for i, m in enumerate(mp4s) if i % args.num_shards == args.shard]
    if args.limit is not None:
        mp4s = mp4s[: args.limit]
    assert mp4s, f"no {args.glob} under {in_dir}"

    processed = skipped = failed = 0
    n_out = set()
    for src in tqdm(mp4s, desc=f"fps->{args.target_fps} ({args.mode})"):
        out_path = out_dir / src.name
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            frames, fps = _read(src)
            src_fps = args.src_fps or fps
            out = resample_clip(frames, src_fps, args.target_fps, target_frames, args.mode)
            out = apply_crop(out, crop)
            if args.face_blur:
                out = face_blur(out, ksize=args.face_blur_ksize)
            n_out.add(out.shape[0])
            # Atomic write: a killed job leaves a .tmp (ignored by skip-existing), never a
            # truncated out_path (which would survive skip-existing and silently bias the
            # fps10/fps16 floor + GEM/VISTA/Cosmos reference). Mirrors crop_gt_fov.py.
            tmp = out_path.with_suffix(".tmp.mp4")
            write_mp4((f for f in out), tmp, fps=args.target_fps)
            tmp.replace(out_path)
            processed += 1
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {src.name}: {e}")
            failed += 1

    print(f"\n=== build_fps_reference -> {args.target_fps} fps / {target_frames} f ({args.mode}) ===")
    print(f"processed/skipped/failed: {processed}/{skipped}/{failed}")
    print(f"out frames per clip     : {sorted(n_out)} (target {target_frames})")
    print(f"crop={args.crop} face_blur={args.face_blur}")
    print(f"out dir                 : {out_dir}")
    if n_out and n_out != {target_frames}:
        print(f"[warn] some clips shorter than target: {sorted(n_out)}")


# ----------------------------------------------------------------- tests ------

def _self_test():
    H, W = 448, 768
    # ramp content so we can check nearest/linear behavior deterministically
    frames = np.stack([np.full((H, W, 3), i, np.uint8) for i in range(57)])  # 57f @ 12fps
    out = resample_clip(frames, 12.0, 10.0, 47, "nearest")
    # 47th target time = 46/10 = 4.6s <= 56/12=4.667s -> full 47 frames
    assert out.shape == (47, H, W, 3), out.shape
    # nearest: k=0 -> src round(0)=0; k=1 -> round(0.1*12=1.2)=1; k=10 -> round(12)=12
    assert out[0, 0, 0, 0] == 0
    assert out[1, 0, 0, 0] == 1
    assert out[10, 0, 0, 0] == 12
    # linear: k=1 pos=1.2 -> 0.8*1 + 0.2*2 = 1.2 -> round 1
    outl = resample_clip(frames, 12.0, 10.0, 47, "linear")
    assert outl.shape == (47, H, W, 3)
    assert abs(int(outl[1, 0, 0, 0]) - 1) <= 1
    # short source -> fewer than target frames, no crash
    short = frames[:30]  # 2.5s @ 12fps
    outs = resample_clip(short, 12.0, 10.0, 47, "nearest")
    assert outs.shape[0] < 47 and outs.shape[1:] == (H, W, 3)
    # even-dim guard
    try:
        resample_clip(np.zeros((5, 449, 768, 3), np.uint8), 12, 10, 47); assert False
    except AssertionError as e:
        assert "odd dims" in str(e)
    # --duration-s on the REAL GT extent: 57f@12fps span 56/12=4.667s -> round(*16)=75 frames
    # (matches adapt_cosmos duration_cut; the 57/12=4.75 off-by-one would give a 76-vs-75 mismatch).
    dur = (57 - 1) / 12.0
    tgt = int(round(dur * 16))
    assert tgt == 75, tgt
    gt57 = np.stack([np.full((900, 1600, 3), i % 256, np.uint8) for i in range(57)])  # 57f@12fps
    out16 = resample_clip(gt57, 12.0, 16.0, tgt, "nearest")
    assert out16.shape[0] == 75, out16.shape  # all real frames, none past the GT extent
    cropped = apply_crop(out16, parse_crop("aspect_resize:1024x576"))
    assert cropped.shape == (75, 576, 1024, 3), cropped.shape
    print("build_fps_reference self-test: OK (12fps/57f->10fps/47f; +duration-s 75f@16fps GT-extent; +crop)")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _self_test()
    else:
        main()
