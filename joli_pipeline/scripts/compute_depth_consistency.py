"""SC-Depth geometric consistency of generated videos under their conditioning ego motion.

For every adjacent pair of frames (t, t+1) of a clip, the depth of frame t is back-projected,
moved by the relative camera pose the video was CONDITIONED on (the nuScenes ego trajectory, the
one the raxels are built from), projected into frame t+1 and compared with the depth frame t+1
has there: |D_warped - D_target| / (D_warped + D_target). Mean over the valid pixels of a pair,
then over the 56 pairs of a clip, then over the clips. In [0, 1), LOWER IS BETTER. The metric
comes from the geometry consistency loss of SC-Depth (Bian et al., NeurIPS 2019 / IJCV 2021);
the math lives in src/depth_consistency.py (self-test: python -m src.depth_consistency).

Unlike Dyn-MEt3R, a frozen video is PUNISHED here: the trajectory says the car moved, so depth
maps that did not move disagree with it.

Decisions (user, 2026-09-10):
  * Depth = OccAny+ (the project's reconstruction checkpoint) on the WHOLE CLIP in one forward
    (`--depth-mode clip`, the default), chosen after a 200-clip pilot of both modes:
      - `clip`: the 57 frames in one forward, OccAny+'s normal mode. Stable (+-1 % on a still
        clip). On the pilot it puts cfg_cadrop gs15 at the GT overall but worse in turns and
        lane changes, the weakness VBench found.
      - `frame` (kept for reference): each frame is its own one-view clip, as in SC-Depth. But
        OccAny+ is not trained for that and its scale jumps (18 -> 28 m between nearly identical
        frames of a still real clip); on the pilot it called the generated run 17 % MORE
        consistent than reality, a gap that tracks the estimator being steadier on generated
        images (Spearman 0.915), not geometry.
  * Protocol: the SAME 200 clips for every run, data/depth_consistency_pilot_selection_n200.json
    (tag pilot_n200: a seeded random draw proportional over the manoeuvres, containing the 100
    Dyn-MEt3R clips). jobs/compute_depth_consistency.sh uses it by default.
  * NO sky mask, and no model other than OccAny+. OccAny+ has no sky output and paints the sky
    at a finite depth (~20-27 m, always under 55 m), so the sky pixels are scored like the rest,
    with that painted depth. It is not small: on the test clip the sky was ~30 % of the pixels,
    and the score was 0.040 with it against 0.028 without. The real footage goes through the
    same, so the ground-truth row carries it too.
  * Valid depth = at most 80 m (inert with OccAny+, whose depth never passed 55 m). Moving
    objects are NOT masked (SC-Depth's recipe; the ground-truth row carries that floor too).

Frames: every clip is brought to 448x768, the generation size (real 900x1600 clips are
downscaled with bicubic + antialias, the convention of the object metrics), then to OccAny+'s
nuScenes working size 294x518. K is the nuScenes intrinsic scaled to that size, which is exact
for both sides since each resize is a pure scaling of the full frame.

Precision: fp32 with TF32 OFF by default, so a number does not depend on the card it was
computed on (runs are compared at the fourth decimal). --allow-tf32 trades that for speed and is
recorded in the output, and the CSV builder refuses to mix the two.

Usage (normally through jobs/compute_depth_consistency.sh, which builds these names):
    python compute_depth_consistency.py --fake-mp4-dir outputs/<run> --depth-mode clip \\
        --subset-json data/depth_consistency_pilot_selection_n200.json \\
        --output-txt metrics/<run>_depth_consistency_clip_pilot_n200.txt \\
        --per-clip-json metrics/<run>_depth_consistency_clip_pilot_n200_per_clip.json
"""

from _eval_utils import setup_determinism  # noqa: I001 -- must precede torch

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _video_io import count_frames, read_all_frames

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent                       # joli_pipeline/
sys.path.insert(0, str(REPO_ROOT))
from src.depth_consistency import (  # noqa: E402
    DEFAULT_MAX_DEPTH,
    DEFAULT_MIN_DEPTH,
    clip_consistency,
    interpolate_poses,
    valid_depth,
)
from src.plucker import entry_stem, scale_intrinsics  # noqa: E402

FAKE_SUFFIX = "_generated"
DEFAULT_CAM_JSON = (Path("data/nuscenes_clips/val")
                    / "nuscenes_clips_val_cam.json")
# Real capture times of the frames (`dt_from_start_s`). nuScenes cameras fire on LiDAR sweeps:
# intervals of 100, 100, 50 ms (12 Hz on average), NOT a uniform 1/12 s.
DEFAULT_TRAJ_JSON = (Path("data/nuscenes_clips/val")
                     / "nuscenes_clips_val_traj.json")
DEFAULT_CLIP_CLASSES_JSON = REPO_ROOT / "data" / "clip_classes.json"
from _occany_paths import DEFAULT_OCCANY_CKPT, DEFAULT_OCCANY_REPO
EVAL_HW = (448, 768)     # generation size: real clips are brought here first
WORK_HW = (294, 518)     # OccAny+'s nuScenes working size (multiples of the ViT patch, 14)
SAVE_EVERY = 10          # clips between two checkpoints of the per-clip JSON (for --resume)

CLASSES = ["straight", "turn_left", "turn_right", "lane_change_left", "lane_change_right", "stop"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def add_occany_paths(repo: Path) -> None:
    """The vendored import paths OccAny needs (same list as extract_traj_from_generated.py)."""
    vendored = [repo, repo / "third_party", repo / "third_party" / "dust3r",
                repo / "third_party" / "croco" / "models" / "curope",
                repo / "third_party" / "Grounded-SAM-2",
                repo / "third_party" / "Grounded-SAM-2" / "grounding_dino",
                repo / "third_party" / "sam3",
                repo / "third_party" / "Depth-Anything-3" / "src"]
    for p in reversed(vendored):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def load_occany(ckpt: Path, work_hw: tuple[int, int], device: str):
    from occany.utils.io_da3 import load_da3_model_from_checkpoint

    if not ckpt.is_file():
        raise FileNotFoundError(f"OccAny+ checkpoint not found: {ckpt}")
    print(f"[occany] loading {ckpt.name} on {device}", flush=True)
    model, _ = load_da3_model_from_checkpoint(
        weights_path=str(ckpt), output_resolution=work_hw, semantic_feat_src=None,
        semantic_family=None, device=device, is_gen_model=False)
    model.eval()
    model.requires_grad_(False)
    # jobs/compute_depth_consistency.sh waits for this line before starting the next shard
    print("[occany] loaded", flush=True)
    return model


@torch.inference_mode()
def occany_depth(model, frames: torch.Tensor, device: str, chunk: int, mode: str) -> torch.Tensor:
    """(T, 3, H, W) normalised frames -> (T, H, W) metric depth.

    ``frame``: every frame is its own one-view clip; the frames of a chunk sit on the batch
    axis, and OccAny+'s cross-view attention only mixes the views of one batch element, so no
    frame sees another and chunking changes nothing but the memory footprint.
    ``clip``: the whole clip in ONE forward, frames as the views of a single batch element --
    the call of OccAny/precompute_occany_depth.py. Never chunked: that would change the result.
    """
    from occany.da3_inference import inference_occany_da3

    T, _, H, W = frames.shape
    if mode == "clip":
        x = frames.to(device)[None]                                           # (1, T, 3, H, W)
        views = [{"img": x[:, t], "true_shape": [[H, W]],
                  "timestep": torch.full((1,), t, dtype=torch.int64)} for t in range(T)]
        res = inference_occany_da3(views, model, device, dtype=torch.float32, sam_model="SAM2",
                                   pose_from_depth_ray=False, point_from_depth_and_pose=False)
        d = res["depth"]
        assert tuple(d.shape) == (1, T, H, W), f"unexpected OccAny+ depth shape {tuple(d.shape)}"
        return d[0].float()
    out = []
    for s in range(0, T, chunk):
        x = frames[s:s + chunk].to(device)                                    # (b, 3, H, W)
        b = x.shape[0]
        views = [{"img": x, "true_shape": [[H, W]] * b,
                  "timestep": torch.zeros(b, dtype=torch.int64)}]               # ONE view
        res = inference_occany_da3(views, model, device, dtype=torch.float32, sam_model="SAM2",
                                   pose_from_depth_ray=False, point_from_depth_and_pose=False)
        d = res["depth"]
        assert tuple(d.shape) == (b, 1, H, W), f"unexpected OccAny+ depth shape {tuple(d.shape)}"
        out.append(d[:, 0].float())
    return torch.cat(out)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_frames(path: Path, eval_hw: tuple[int, int], work_hw: tuple[int, int],
                max_frames: int | None) -> tuple[torch.Tensor, tuple[int, int]]:
    """(T, 3, H, W) ImageNet-normalised frames at work_hw, and the mp4's native (H, W)."""
    frames = read_all_frames(path)                                     # (T, H0, W0, 3) uint8
    if max_frames:
        frames = frames[:max_frames]
    native_hw = tuple(frames.shape[1:3])
    v = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    for hw in (eval_hw, work_hw):
        if tuple(v.shape[-2:]) != tuple(hw):
            v = F.interpolate(v, size=tuple(hw), mode="bicubic", align_corners=False,
                              antialias=True).clamp_(0.0, 1.0)
    return ((v - IMAGENET_MEAN) / IMAGENET_STD).contiguous(), native_hw


def intrinsics_of(entry: dict, work_hw: tuple[int, int], crop_native_w: int | None) -> torch.Tensor:
    """K at work_hw. The frames are the native frame, or its centred crop of width
    ``crop_native_w`` (MAD's 3:2 = 1350 of 1600, verified on MAD's frame 0), resized."""
    K = torch.tensor(entry["cam_intrinsics"], dtype=torch.float64)
    src_h, src_w = (int(v) for v in entry["src_hw"])
    if crop_native_w:
        K = K.clone()
        K[0, 2] -= (src_w - crop_native_w) / 2.0
        src_w = crop_native_w
    return scale_intrinsics(K, (src_h, src_w), work_hw)


def poses_of(entry: dict, traj_entry: dict | None, n_frames: int, timing: str,
             gen_fps: float | None, source_fps: float) -> torch.Tensor:
    """(n_frames, 4, 4) camera-to-world of the conditioning trajectory, one per VIDEO frame.

    c2w = T_ego0_ego @ T_ego_cam, the camera pose the raxels are built from
    (src/raxel.py::compute_raxel_for_entry), in the clip's ego-0 frame. Which pose a video
    frame gets depends on how the video's frames sit in time:
      index   frame k = real frame k (our runs, the real clips, the 3:2 crop of the real clips);
      interp  frame k is at real time k / gen_fps: the ego pose is interpolated there
              (GEM, 10 fps; MAD, conditioned on a uniform 1/12 s grid);
      nearest frame k is the real frame build_fps_reference.py picked for time k / gen_fps,
              round(k / gen_fps * source_fps) (the 10 fps copy of the real clips).
    """
    ego = torch.tensor(entry["T_ego0_ego"], dtype=torch.float64)                   # (N, 4, 4)
    ego_cam = torch.tensor(entry["T_ego_cam"], dtype=torch.float64)
    n_src = ego.shape[0]
    k = torch.arange(n_frames, dtype=torch.float64)
    if timing == "index":
        if n_frames != n_src:
            raise ValueError(f"{n_frames} frames but the trajectory has {n_src} (timing index)")
        chosen = ego
    elif timing == "nearest":
        idx = [min(int(round((i / gen_fps) * source_fps)), n_src - 1) for i in range(n_frames)]
        chosen = ego[idx]
    else:                                                                            # interp
        times = torch.tensor(traj_entry["dt_from_start_s"], dtype=torch.float64)
        if len(times) != n_src:
            raise ValueError(f"{len(times)} timestamps for {n_src} poses")
        chosen = interpolate_poses(ego, times, k / gen_fps)
    return chosen @ ego_cam


def _full_frame_count(mp4: Path, loaded: int) -> int:
    """Frames of the whole mp4 when --max-frames kept only the first ``loaded``: the timing
    checks are made on the whole clip, then the poses are cut to the frames scored."""
    return max(int(count_frames(mp4)), loaded)


def load_clip_classes(path: Path | None, split: str) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text()).get("by_split", {}).get(split, {})


# ---------------------------------------------------------------------------
# Per clip
# ---------------------------------------------------------------------------

def score_clip(occany, frames: torch.Tensor, K: torch.Tensor, c2w: torch.Tensor, args) -> dict:
    depth = occany_depth(occany, frames, args.device, args.frames_per_forward,
                         args.depth_mode)                                          # (T, H, W)
    valid = valid_depth(depth, args.min_depth, args.max_depth)
    rec = clip_consistency(depth, valid, K, c2w, min_depth=args.min_depth)

    finite = torch.isfinite(depth)
    medians = [float(depth[t][finite[t]].median()) if bool(finite[t].any()) else None
               for t in range(depth.shape[0])]
    steps = torch.linalg.norm(c2w[1:, :3, 3] - c2w[:-1, :3, 3], dim=-1)
    rec.update({
        # share of the pixels dropped for lying beyond --max-depth (0 so far with OccAny+)
        "far_frac": float((finite & (depth > args.max_depth)).float().sum()
                          / finite.float().sum().clamp_min(1)),
        "depth_median": float(depth[finite].median()) if bool(finite.any()) else None,
        "ego_step_m": float(steps.mean()),
        # the per-frame scale wobble of the estimator can be read off these
        "depth_median_per_frame": [None if m is None else round(m, 4) for m in medians],
    })
    return rec


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def timing_label(args) -> str:
    if args.timing == "index":
        return "index"
    if args.timing == "interp":
        return f"interp@{args.gen_fps:g}fps"
    return f"nearest@{args.gen_fps:g}fps(src {args.source_fps:g})"


def build_meta(args, cam_json: Path, subset_tag: str | None) -> dict:
    meta = {
        "metric": "SC-Depth geometric consistency, |Dw - Dt| / (Dw + Dt), lower is better",
        "depth_model": f"OccAny+ ({args.occany_ckpt.name})",
        "depth_mode": args.depth_mode,
        "subset": subset_tag,
        "sky": "kept (no sky mask)",
        "max_depth": args.max_depth,
        "min_depth": args.min_depth,
        "eval_hw": list(args.eval_hw),
        "work_hw": list(args.work_hw),
        "precision": "tf32" if args.allow_tf32 else "fp32",
        "pose": f"conditioning ego trajectory, {cam_json.name}",
        "moving_objects": "kept",
        "max_frames": args.max_frames,
    }
    # Only written when they depart from the defaults, so the files of the runs scored before
    # these options existed keep a meta identical to a default run's.
    if args.timing != "index":
        meta["timing"] = timing_label(args)
    if args.crop_native_w:
        meta["crop_native_w"] = args.crop_native_w
    return meta


def _save_json(path: Path, meta: dict, clips: list[dict]) -> None:
    """Atomic write: a job killed mid-write never leaves a truncated file for --resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"meta": meta, "clips": clips}, indent=1))
    os.replace(tmp, path)


def _stats(values: list[float]) -> tuple[float, float, float, int]:
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    se = float(a.std(ddof=1) / np.sqrt(a.size)) if a.size > 1 else float("nan")
    return float(a.mean()), se, float(np.median(a)), int(a.size)


def write_summary(output_txt: Path, run_name: str, meta: dict, clips: list[dict],
                  stem_to_class: dict[str, str]) -> None:
    lines = [
        "==============================================",
        f" Depth consistency (SC-Depth) for: {run_name}",
        f" Depth:  {meta['depth_model']}, "
        + ("one frame at a time" if meta["depth_mode"] == "frame" else "whole clip in one forward")
        + f", {meta['work_hw'][0]}x{meta['work_hw'][1]}, {meta['precision']}",
        f" Valid:  depth <= {meta['max_depth']} m; sky kept (no mask); moving objects kept",
        f" Pose:   {meta['pose']}; frame timing {meta.get('timing', 'index')}"
        + (f"; frames = centred {meta['crop_native_w']}-px crop of the native width"
           if meta.get("crop_native_w") else ""),
        f" Clips:  N={len(clips)}" + (f", selection '{meta['subset']}'" if meta.get("subset") else "")
        + (f"   (FIRST {meta['max_frames']} FRAMES ONLY)" if meta.get("max_frames") else ""),
        f" Date:   {datetime.now().isoformat(timespec='seconds')}",
        "==============================================",
        "",
    ]
    for key, label in (("gc_fwd", "gc_fwd (t -> t+1)"), ("gc_bwd", "gc_bwd (t+1 -> t)")):
        m, se, med, n = _stats([c[key] for c in clips])
        lines.append(f"{label:<20s} mean = {m:.5f}  se = {se:.5f}  median = {med:.5f}  (n={n})")
    for key in ("coverage_fwd", "far_frac", "ego_step_m"):
        m, _, med, _ = _stats([c[key] for c in clips])
        lines.append(f"{key:<20s} mean = {m:.4f}  median = {med:.4f}")

    lines += ["", "Per-type (mean over clips, se over clips):",
              f"{'type':<20s} {'n':>5s}  {'gc_fwd':>9s}  {'se':>8s}  {'gc_bwd':>9s}  {'coverage':>8s}"]
    groups = {"all": clips}
    for c in CLASSES:
        groups[c] = [r for r in clips if stem_to_class.get(r["stem"]) == c]
    # turns / other: the same two subgroups as every other metric (_eval_utils.subgroup_stems)
    is_turn = {s for s, c in stem_to_class.items() if c in ("turn_left", "turn_right")}
    groups["turns"] = [r for r in clips if r["stem"] in is_turn]
    groups["other"] = [r for r in clips if r["stem"] in stem_to_class and r["stem"] not in is_turn]
    for name, recs in groups.items():
        if not recs:
            lines.append(f"{name:<20s} {0:>5d}")
            continue
        m, se, _, n = _stats([r["gc_fwd"] for r in recs])
        mb, _, _, _ = _stats([r["gc_bwd"] for r in recs])
        cov, _, _, _ = _stats([r["coverage_fwd"] for r in recs])
        lines.append(f"{name:<20s} {n:>5d}  {m:>9.5f}  {se:>8.5f}  {mb:>9.5f}  {cov:>8.4f}")
    text = "\n".join(lines) + "\n"
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text(text)
    print(text)
    print(f"Wrote summary to {output_txt}")


def merge_shards(args, meta: dict, stem_to_class: dict[str, str]) -> int:
    """Fold the shard JSONs back into one file. Refuses shards computed with other settings."""
    clips, seen = [], set()
    for p in args.merge:
        payload = json.loads(Path(p).read_text())
        if payload["meta"] != meta:
            diff = {k: (payload["meta"].get(k), meta.get(k)) for k in set(meta) | set(payload["meta"])
                    if payload["meta"].get(k) != meta.get(k)}
            print(f"[ERROR] {p} was computed with other settings: {diff}", file=sys.stderr)
            return 1
        for rec in payload["clips"]:
            if rec["stem"] in seen:
                print(f"[ERROR] {rec['stem']} appears in two shards", file=sys.stderr)
                return 1
            seen.add(rec["stem"])
            clips.append(rec)
    clips.sort(key=lambda r: r["stem"])
    _save_json(args.per_clip_json, meta, clips)
    write_summary(args.output_txt, args.run_name, meta, clips, stem_to_class)
    print(f"[merge] {len(clips)} clips from {len(args.merge)} shards -> {args.per_clip_json}")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fake-mp4-dir", type=Path, required=True)
    p.add_argument("--output-txt", type=Path, required=True)
    p.add_argument("--per-clip-json", type=Path, required=True)
    p.add_argument("--cam-json", type=Path, default=DEFAULT_CAM_JSON,
                   help="Per-clip camera JSON: intrinsics + the conditioning ego trajectory.")
    p.add_argument("--clip-classes-json", type=Path, default=DEFAULT_CLIP_CLASSES_JSON)
    p.add_argument("--split", default="val")
    p.add_argument("--filename-suffix", default=FAKE_SUFFIX,
                   help="Suffix between clipYYY and .mp4. Use '' for the real clips.")
    p.add_argument("--depth-mode", choices=["frame", "clip"], default="clip",
                   help="OccAny+ on the whole clip in one forward (default, chosen by the pilot) "
                        "or on each frame alone (reference only, see the module docstring)")
    p.add_argument("--subset-json", type=Path, default=None,
                   help="Score only the stems of this locked selection (select_dynmet3r_subset.py "
                        "output); its tag is recorded in the output. A missing clip is an error.")
    p.add_argument("--timing", choices=["index", "interp", "nearest"], default="index",
                   help="Which conditioning pose a video frame gets (see poses_of): index = real "
                        "frame k (default); interp = real time k/--gen-fps (GEM 10, MAD 12); "
                        "nearest = real frame round(k/--gen-fps*--source-fps) (10 fps real copy).")
    p.add_argument("--gen-fps", type=float, default=None,
                   help="Frame rate of the video, for --timing interp / nearest.")
    p.add_argument("--source-fps", type=float, default=12.0,
                   help="--timing nearest: the rate the real mp4 was read at when resampled.")
    p.add_argument("--traj-json", type=Path, default=DEFAULT_TRAJ_JSON,
                   help="Real capture times (dt_from_start_s), for --timing interp.")
    p.add_argument("--crop-native-w", type=int, default=None,
                   help="The frames are a centred crop of this width of the native frame "
                        "(1350 for MAD's 3:2), for the intrinsics.")
    p.add_argument("--eval-hw", type=int, nargs=2, default=list(EVAL_HW), metavar=("H", "W"),
                   help="Size every clip is brought to first (the generation size).")
    p.add_argument("--work-hw", type=int, nargs=2, default=list(WORK_HW), metavar=("H", "W"),
                   help="OccAny+ input size, multiples of 14 (308 462 for a 3:2 frame).")
    p.add_argument("--run-name", default=None,
                   help="Name in the summary (default: the mp4 directory's basename).")
    p.add_argument("--occany-repo", type=Path, default=DEFAULT_OCCANY_REPO)
    p.add_argument("--occany-ckpt", type=Path, default=DEFAULT_OCCANY_CKPT)
    p.add_argument("--max-depth", type=float, default=DEFAULT_MAX_DEPTH)
    p.add_argument("--min-depth", type=float, default=DEFAULT_MIN_DEPTH)
    p.add_argument("--frames-per-forward", type=int, default=8,
                   help="--depth-mode frame only: frames per forward pass. Memory only, every "
                        "frame is seen alone anyway. The clip mode is always one forward.")
    p.add_argument("--allow-tf32", action="store_true",
                   help="Faster on Ampere, but the numbers then depend on the card (recorded).")
    p.add_argument("--max-videos", type=int, default=-1)
    p.add_argument("--max-frames", type=int, default=None,
                   help="Score only the first N frames of each clip (CPU smoke only).")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--resume", action="store_true",
                   help="Skip the clips already in --per-clip-json (same settings required).")
    p.add_argument("--merge", nargs="+", default=None,
                   help="Merge these shard JSONs into --per-clip-json / --output-txt and exit.")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> int:
    setup_determinism()
    args = parse_args()
    args.fake_mp4_dir = args.fake_mp4_dir.expanduser().resolve()
    args.per_clip_json = args.per_clip_json.expanduser().resolve()
    args.output_txt = args.output_txt.expanduser().resolve()
    args.run_name = args.run_name or args.fake_mp4_dir.name
    args.eval_hw, args.work_hw = tuple(args.eval_hw), tuple(args.work_hw)
    if any(v % 14 for v in args.work_hw):
        print(f"[ERROR] --work-hw {args.work_hw} must be multiples of 14 (the ViT patch)",
              file=sys.stderr)
        return 1
    if args.timing != "index" and not args.gen_fps:
        print(f"[ERROR] --timing {args.timing} needs --gen-fps", file=sys.stderr)
        return 1
    cam_json = args.cam_json.expanduser().resolve()
    subset = None
    if args.subset_json is not None:
        subset = json.loads(args.subset_json.expanduser().read_text())

    meta = build_meta(args, cam_json, None if subset is None else subset.get("tag", f"n{subset['n']}"))
    stem_to_class = load_clip_classes(args.clip_classes_json, args.split)
    if not stem_to_class:
        print("[warn] no clip classes loaded (the per-type block will be empty)", flush=True)
    if args.merge:
        return merge_shards(args, meta, stem_to_class)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[ERROR] --device cuda but no GPU is visible (pass --device cpu for a smoke)",
              file=sys.stderr)
        return 1

    if not args.fake_mp4_dir.is_dir():
        print(f"[ERROR] not a directory: {args.fake_mp4_dir}", file=sys.stderr)
        return 1
    mp4s = sorted(args.fake_mp4_dir.glob(f"*{args.filename_suffix}.mp4"))
    if not mp4s:
        print(f"[ERROR] no *{args.filename_suffix}.mp4 in {args.fake_mp4_dir}", file=sys.stderr)
        return 1
    if subset is not None:
        # Applied before sharding, so the shards partition the selection. A selected clip that
        # is missing is an error, never a silent drop to n-1: every row must cover the same clips.
        by_stem = {m.name[:len(m.name) - len(f"{args.filename_suffix}.mp4")]: m for m in mp4s}
        absent = [s for s in subset["stems"] if s not in by_stem]
        if absent:
            print(f"[ERROR] {len(absent)} selected clip(s) missing from {args.fake_mp4_dir}, "
                  f"e.g. {absent[:3]}", file=sys.stderr)
            return 1
        mp4s = [by_stem[s] for s in sorted(subset["stems"])]
    if args.max_videos > 0:
        mp4s = mp4s[:args.max_videos]
    mp4s = mp4s[args.shard_idx::args.num_shards]

    cams = {entry_stem(e): e for e in json.loads(cam_json.read_text())}
    trajs = ({entry_stem(e): e for e in json.loads(args.traj_json.expanduser().read_text())}
             if args.timing == "interp" else {})
    stems = [m.name[:len(m.name) - len(f"{args.filename_suffix}.mp4")] for m in mp4s]
    missing = [s for s in stems if s not in cams or (args.timing == "interp" and s not in trajs)]
    if missing:
        print(f"[ERROR] {len(missing)} clip(s) have no trajectory in {cam_json.name}"
              + (f" / {args.traj_json.name}" if args.timing == "interp" else "")
              + f", e.g. {missing[:3]}", file=sys.stderr)
        return 1

    clips: list[dict] = []
    if args.resume and args.per_clip_json.is_file():
        payload = json.loads(args.per_clip_json.read_text())
        if payload["meta"] != meta:
            print(f"[ERROR] --resume: {args.per_clip_json.name} was computed with other settings",
                  file=sys.stderr)
            return 1
        clips = payload["clips"]
    done = {c["stem"] for c in clips}
    todo = [(m, s) for m, s in zip(mp4s, stems) if s not in done]
    print(f"[clips] {len(mp4s)} on this shard ({args.shard_idx}/{args.num_shards}), "
          f"{len(done)} already scored, {len(todo)} to do", flush=True)
    if not todo:
        write_summary(args.output_txt, args.run_name, meta, clips, stem_to_class)
        return 0

    add_occany_paths(args.occany_repo)
    occany = load_occany(args.occany_ckpt, args.work_hw, args.device)
    # After the imports, so nothing imported later can flip them back.
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")

    t_start = time.time()
    for i, (mp4, stem) in enumerate(todo):
        entry = cams[stem]
        frames, native_hw = load_frames(mp4, args.eval_hw, args.work_hw, args.max_frames)
        n_frames = frames.shape[0]
        try:
            # A clip that is not on the trajectory's time grid cannot be scored against it:
            # poses_of refuses a frame count or a time span that does not fit.
            full = poses_of(entry, trajs.get(stem), n_frames if not args.max_frames
                            else _full_frame_count(mp4, n_frames), args.timing, args.gen_fps,
                            args.source_fps)
        except ValueError as exc:
            print(f"[ERROR] {mp4.name}: {exc}", file=sys.stderr)
            return 1
        K = intrinsics_of(entry, args.work_hw, args.crop_native_w)
        rec = {"stem": stem, "scene_name": entry["scene_name"], "clip_idx": int(entry["clip_idx"]),
               "T": int(n_frames), "native_hw": list(native_hw)}
        rec.update(score_clip(occany, frames, K, full[:n_frames], args))
        clips.append(rec)
        if (i + 1) % SAVE_EVERY == 0 or i + 1 == len(todo):
            _save_json(args.per_clip_json, meta, clips)
        rate = (time.time() - t_start) / (i + 1)
        mem = (f", peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
               if args.device.startswith("cuda") else "")
        print(f"[{len(clips)}/{len(mp4s)}] {stem}  gc_fwd={rec['gc_fwd']:.5f} "
              f"gc_bwd={rec['gc_bwd']:.5f} cov={rec['coverage_fwd']:.3f}  "
              f"({rate:.1f} s/clip{mem})", flush=True)

    if not clips:
        print("[ERROR] no clip scored", file=sys.stderr)
        return 1
    _save_json(args.per_clip_json, meta, clips)
    write_summary(args.output_txt, args.fake_mp4_dir.name, meta, clips, stem_to_class)
    return 0


if __name__ == "__main__":
    sys.exit(main())
