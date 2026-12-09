"""Compute ADE / FDE / AYE between a generated-trajectories JSON and GT.

Both JSONs follow the schema produced by extract_nuscenes_traj.py /
extract_traj_from_generated.py (list of per-clip dicts with `scene_name`,
`clip_idx`, `traj_xyz_ego`, `yaw_ego`, ...). Clips are paired by
(scene_name, clip_idx) and truncated to the shorter T.

    ADE = (1/T) * sum_t ||p_t^gt - p_t^gen||_2
    FDE = ||p_T^gt - p_T^gen||_2
    AYE = (1/T) * sum_t |wrap(theta_t^gt - theta_t^gen)|

Scale alignment (--scale-gen / --scale-gt): VGGT/DA3 trajectories are only
recovered up to a global metric scale. With --scale-gen (and/or --scale-gt) the
trajectory is multiplied by a per-clip least-squares scale fitting it to the
metric reference (--scale-ref-json, defaults to --gt-json) before ADE/FDE. Scale
leaves yaw untouched, so AYE is unaffected.

By default each trajectory self-fits its own scale. With --scale-src-json the
scale is instead computed ONCE from a calibration trajectory (typically VGGT-on-GT,
traj/val_vggt.json) and applied to gen (and gt). This is the preferred mode: it
uses the gt-derived scale for gen, so a generated motion at the wrong scale/speed
is PENALISED rather than fitted away. Premise (already assumed by the raw
gen-vs-VGGT-on-GT comparison): gen-VGGT and gt-VGGT share VGGT's scale. Passes:
    raw         : gen-VGGT vs VGGT-on-GT                       (shared bias cancels)
    both calib  : gen-VGGT*s vs VGGT-on-GT*s   --scale-gen --scale-gt --scale-src-json <vggt-gt> --scale-ref-json <metric GT>
    gen calib   : gen-VGGT*s vs metric GT      --scale-gen --scale-src-json <vggt-gt>  (ref defaults to gt-json)
where s = lstsq(VGGT-on-GT, metric GT) per clip. Omit --scale-src-json for the
older self-fit behaviour.

Usage:
    python compute_traj_metrics.py --gen-json .../traj_base/step_5000.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np


DEFAULT_GT_JSON = "data/nuscenes_clips/val/nuscenes_clips_val_traj.json"
DEFAULT_METRICS_DIR = Path(__file__).resolve().parent.parent / "metrics" / "metrics_base"
DEFAULT_CLIP_CLASSES_JSON = Path(__file__).resolve().parent.parent / "data" / "clip_classes.json"

CLASSES = ["all", "straight", "turn_left", "turn_right",
           "lane_change_left", "lane_change_right", "stop"]


def load_index(path: Path) -> dict[tuple[str, int], dict]:
    with open(path) as f:
        entries = json.load(f)
    return {(e["scene_name"], int(e["clip_idx"])): e for e in entries}


def stem_for(entry: dict) -> str:
    return Path(entry["mp4"]).stem


def load_clip_classes(path: Path | None, split: str = "val") -> dict[str, str] | None:
    if path is None or not path.is_file():
        return None
    with open(path) as f:
        payload = json.load(f)
    return payload.get("by_split", {}).get(split)


def format_per_type_block(
    per_clip: list[dict],
    stem_to_class: dict[str, str],
) -> str:
    """Build the 'Per-type' .txt section from per-clip metric records.

    Each per_clip dict must have: stem, ade, fde, aye_rad.
    """
    by_class: dict[str, list[dict]] = {c: [] for c in CLASSES if c != "all"}
    for rec in per_clip:
        cls = stem_to_class.get(rec["stem"])
        if cls is None:
            continue
        if cls in by_class:
            by_class[cls].append(rec)

    lines = ["\nPer-type (mean only):",
             f"{'type':<20s} {'n':>5s}   {'ADE':>8s}  {'FDE':>8s}  {'AYE (deg)':>10s}"]

    def _row(name: str, recs: list[dict]) -> str:
        n = len(recs)
        if n == 0:
            return f"{name:<20s} {0:>5d}   {'':>8s}  {'':>8s}  {'':>10s}"
        ade = float(np.mean([r["ade"] for r in recs]))
        fde = float(np.mean([r["fde"] for r in recs]))
        aye_deg = float(np.degrees(np.mean([r["aye_rad"] for r in recs])))
        return (f"{name:<20s} {n:>5d}   {ade:>8.4f}  {fde:>8.4f}  "
                f"{aye_deg:>10.4f}")

    lines.append(_row("all", per_clip))
    for cls in [c for c in CLASSES if c != "all"]:
        lines.append(_row(cls, by_class[cls]))
    return "\n".join(lines) + "\n"


def lstsq_scale(p: np.ndarray, ref: np.ndarray) -> float:
    """Least-squares scalar s minimising ``||s*p - ref||_F^2``.

    No rotation/translation: VGGT trajectories are already frame-0-anchored in
    the shared ego frame (see c2w_to_traj_fields), so the only un-observable
    degree of freedom is global metric scale. Closed form:
        s = <p, ref> / <p, p>   (Frobenius inner products over all frames & dims).
    Returns 1.0 if p is degenerate (~0 motion), so a static clip is left as-is.
    """
    den = float(np.sum(p * p))
    if den < 1e-12:
        return 1.0
    return float(np.sum(p * ref)) / den


def per_clip_metrics(gt: dict, gen: dict, dim: int, max_dt: float | None = None,
                     min_frame: int = 0, scale_ref: dict | None = None,
                     scale_gen: bool = False, scale_gt: bool = False,
                     scale_src: dict | None = None,
                     ) -> tuple[float, float, float, int, float, float, float]:
    p_gt = np.asarray(gt["traj_xyz_ego"], dtype=np.float64)[:, :dim]
    p_gen = np.asarray(gen["traj_xyz_ego"], dtype=np.float64)[:, :dim]
    y_gt = np.asarray(gt["yaw_ego"], dtype=np.float64)
    y_gen = np.asarray(gen["yaw_ego"], dtype=np.float64)

    lens = [p_gt.shape[0], p_gen.shape[0], y_gt.shape[0], y_gen.shape[0]]
    p_ref = None
    if scale_ref is not None:
        p_ref = np.asarray(scale_ref["traj_xyz_ego"], dtype=np.float64)[:, :dim]
        lens.append(p_ref.shape[0])
    p_src = None
    if scale_src is not None:
        p_src = np.asarray(scale_src["traj_xyz_ego"], dtype=np.float64)[:, :dim]
        lens.append(p_src.shape[0])
    T = min(lens)
    if max_dt is not None and "dt_from_start_s" in gt:
        # Sub-horizon: keep only frames within max_dt seconds (e.g. 2.5 s = GEM's 1-round horizon).
        dt = np.asarray(gt["dt_from_start_s"], dtype=np.float64)[:T]
        n = int(np.count_nonzero(dt <= max_dt + 1e-6))
        T = max(n, 2)  # need >= 2 frames for a meaningful FDE
    # Lower bound: drop the first `min_frame` frames (e.g. 9 = Epona's last conditioning frame, so the
    # ADE/AYE window is the generated portion + that one shared anchor, matching the i2v-1-frame
    # baselines). The trajectory is frame-0-anchored; frame 9 is decoded-GT (≈ GT) so this ≈ re-anchoring.
    # FDE (final frame) is unchanged by min_frame.
    m = min(max(min_frame, 0), max(T - 2, 0))  # keep >= 2 frames

    # Scale alignment over the eval window [m:T). VGGT is up-to-scale; we remove that one
    # un-observable DOF before ADE/FDE. Scaling leaves yaw (hence AYE) untouched. s=1 if not requested.
    #   scale_src is None : each trajectory fits its OWN least-squares scale to the metric ref
    #                       (self-fit; hides a wrong generated motion-scale by re-fitting it away).
    #   scale_src given   : a SINGLE calibration scale s_cal = lstsq(scale_src, ref) is computed
    #                       from the calibration traj (typically VGGT-on-GT) and applied to gen and/or
    #                       gt. Premise: gen-VGGT and gt-VGGT share VGGT's scale (already assumed by
    #                       the raw gen-vs-VGGT-on-GT comparison), so the gt-derived scale is the
    #                       honest one for gen -> a wrong generated motion-scale is now PENALISED.
    # s_gen_self is always the gen's own best-fit scale (diagnostic: s_gen_self/s_gen != 1 flags a
    # scale/speed error when a calibration scale is used).
    s_gen = s_gt = s_gen_self = 1.0
    if scale_ref is not None:
        ref_w = p_ref[m:T]
        s_gen_self = lstsq_scale(p_gen[m:T], ref_w)
        s_cal = lstsq_scale(p_src[m:T], ref_w) if scale_src is not None else None
        if scale_gen:
            s_gen = s_cal if s_cal is not None else s_gen_self
            p_gen = p_gen * s_gen
        if scale_gt:
            s_gt = s_cal if s_cal is not None else lstsq_scale(p_gt[m:T], ref_w)
            p_gt = p_gt * s_gt

    dists = np.linalg.norm(p_gt[m:T] - p_gen[m:T], axis=1)
    ade = float(dists.mean())
    fde = float(dists[-1])

    dy = y_gt[m:T] - y_gen[m:T]
    dy_wrapped = np.arctan2(np.sin(dy), np.cos(dy))
    aye = float(np.abs(dy_wrapped).mean())

    return ade, fde, aye, T, s_gen, s_gt, s_gen_self


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen-json", type=str, required=True,
                        help="Generated-trajectories JSON (e.g. traj/traj_base/step_5000.json).")
    parser.add_argument("--gt-json", type=str, default=DEFAULT_GT_JSON)
    parser.add_argument("--output-txt", type=str, default=None,
                        help="Summary .txt output path. Defaults to "
                             "metrics/metrics_base/<gen-stem>_traj_metrics.txt.")
    parser.add_argument("--per-clip-json", type=str, default=None,
                        help="Optional per-clip metrics dump (JSON).")
    parser.add_argument("--dim", type=int, default=2, choices=(2, 3),
                        help="Position components to use for ADE/FDE (default 2 = x,y).")
    parser.add_argument("--clip-classes-json", type=str, default=str(DEFAULT_CLIP_CLASSES_JSON),
                        help="JSON with per-clip maneuver classes (from classify_clips.py).")
    parser.add_argument("--split", type=str, default="val",
                        help="Split key to read from clip_classes.json (default 'val').")
    parser.add_argument("--max-dt", type=float, default=None,
                        help="If set, restrict ADE/FDE/AYE to frames within this many seconds from "
                             "the start (sub-horizon, e.g. 2.5 for GEM's 1-round horizon). Default: full clip.")
    parser.add_argument("--min-frame", type=int, default=0,
                        help="Drop the first N frames from ADE/AYE (e.g. 9 = Epona's last conditioning "
                             "frame -> score the generated portion + one shared anchor, matching the "
                             "i2v-1-frame baselines). FDE (final frame) is unchanged. Default: from frame 0.")
    parser.add_argument("--scale-ref-json", type=str, default=None,
                        help="Metric reference traj JSON used to compute the per-clip least-squares "
                             "scale for --scale-gen/--scale-gt (VGGT is up-to-scale). Defaults to "
                             "--gt-json when a scale flag is set.")
    parser.add_argument("--scale-src-json", type=str, default=None,
                        help="If set, the per-clip scale applied to gen (and gt) is computed from THIS "
                             "calibration traj (typically VGGT-on-GT, traj/val_vggt.json) fit to the "
                             "metric ref, instead of each trajectory self-fitting. Use to score gen with "
                             "the gt-derived scale so a wrong generated motion-scale is penalised, not "
                             "fitted away. Premise: gen-VGGT and gt-VGGT share VGGT's scale.")
    parser.add_argument("--scale-gen", action="store_true",
                        help="Rescale the gen traj by its least-squares fit to the scale reference "
                             "before metrics (use for up-to-scale VGGT/DA3 gen trajectories).")
    parser.add_argument("--scale-gt", action="store_true",
                        help="Rescale the gt traj by its least-squares fit to the scale reference "
                             "(use when the gt JSON is itself an up-to-scale VGGT-on-GT trajectory).")
    args = parser.parse_args()

    gen_json = Path(args.gen_json).expanduser().resolve()
    gt_json = Path(args.gt_json).expanduser().resolve()
    if not gen_json.is_file():
        parser.error(f"Gen JSON not found: {gen_json}")
    if not gt_json.is_file():
        parser.error(f"GT JSON not found: {gt_json}")

    if args.output_txt is None:
        output_txt = DEFAULT_METRICS_DIR / f"{gen_json.stem}_traj_metrics.txt"
    else:
        output_txt = Path(args.output_txt).expanduser().resolve()

    scale_align = args.scale_gen or args.scale_gt
    scale_ref_index = None
    if scale_align:
        scale_ref_json = (Path(args.scale_ref_json).expanduser().resolve()
                          if args.scale_ref_json else gt_json)
        if not scale_ref_json.is_file():
            parser.error(f"Scale-ref JSON not found: {scale_ref_json}")
        scale_ref_index = load_index(scale_ref_json)
        print(f"Loading scale-ref : {scale_ref_json}  "
              f"(scale_gen={args.scale_gen}, scale_gt={args.scale_gt})")

    scale_src_index = None
    if scale_align and args.scale_src_json:
        scale_src_json = Path(args.scale_src_json).expanduser().resolve()
        if not scale_src_json.is_file():
            parser.error(f"Scale-src JSON not found: {scale_src_json}")
        scale_src_index = load_index(scale_src_json)
        print(f"Loading scale-src : {scale_src_json}  (calibration scale = lstsq(src, ref))")

    print(f"Loading GT  : {gt_json}")
    print(f"Loading gen : {gen_json}")
    gt_index = load_index(gt_json)
    gen_index = load_index(gen_json)

    gt_keys = set(gt_index)
    gen_keys = set(gen_index)
    matched_keys = sorted(gt_keys & gen_keys)
    if scale_ref_index is not None:
        # A clip can only be scale-aligned if it also exists in the metric reference.
        matched_keys = [k for k in matched_keys if k in scale_ref_index]
    if scale_src_index is not None:
        # ... and in the calibration source it borrows the scale from.
        matched_keys = [k for k in matched_keys if k in scale_src_index]
    gt_only = len(gt_keys - gen_keys)
    gen_only = len(gen_keys - gt_keys)
    print(f"Clips: matched={len(matched_keys)}  gt_only={gt_only}  gen_only={gen_only}")
    if not matched_keys:
        parser.error("No matching (scene_name, clip_idx) pairs between GT and gen.")

    classes_path = Path(args.clip_classes_json).expanduser().resolve() if args.clip_classes_json else None
    stem_to_class = load_clip_classes(classes_path, split=args.split)
    if stem_to_class is None:
        print(f"WARN: clip-classes JSON not found at {classes_path}; per-type breakdown will be empty.")
        stem_to_class = {}

    ades, fdes, ayes, Ts = [], [], [], []
    s_gens, s_gts, s_self = [], [], []
    per_clip = []
    for key in matched_keys:
        scale_ref = scale_ref_index[key] if scale_ref_index is not None else None
        scale_src = scale_src_index[key] if scale_src_index is not None else None
        ade, fde, aye, T, s_gen, s_gt, s_gen_self = per_clip_metrics(
            gt_index[key], gen_index[key], args.dim, args.max_dt, args.min_frame,
            scale_ref=scale_ref, scale_gen=args.scale_gen, scale_gt=args.scale_gt,
            scale_src=scale_src)
        ades.append(ade)
        fdes.append(fde)
        ayes.append(aye)
        Ts.append(T)
        s_gens.append(s_gen)
        s_gts.append(s_gt)
        s_self.append(s_gen_self)
        stem = stem_for(gt_index[key])
        per_clip.append({
            "scene_name": key[0],
            "clip_idx": key[1],
            "stem": stem,
            "class": stem_to_class.get(stem),
            "T": T,
            "ade": ade,
            "fde": fde,
            "aye_rad": aye,
            "scale_gen": s_gen,
            "scale_gt": s_gt,
            "scale_gen_self": s_gen_self,
        })

    ades = np.asarray(ades)
    fdes = np.asarray(fdes)
    ayes = np.asarray(ayes)
    Ts_arr = np.asarray(Ts)
    T_used = f"{int(Ts_arr.min())}..{int(Ts_arr.max())}" if Ts_arr.min() != Ts_arr.max() else str(int(Ts_arr[0]))

    aye_mean_deg = float(np.degrees(ayes.mean()))
    aye_median_deg = float(np.degrees(np.median(ayes)))

    if scale_align:
        bits = []
        if args.scale_gen:
            sg = np.asarray(s_gens)
            bits.append(f"gen x{sg.mean():.4f} (med {np.median(sg):.4f})")
        if args.scale_gt:
            st = np.asarray(s_gts)
            bits.append(f"gt x{st.mean():.4f} (med {np.median(st):.4f})")
        src_tag = (f"  src={Path(scale_src_json).name} (calib)"
                   if scale_src_index is not None else "")
        scale_line = f" Scale:    lstsq->ref={Path(scale_ref_json).name}{src_tag}  " + "  ".join(bits) + "\n"
        if scale_src_index is not None and args.scale_gen:
            # Diagnostic: gen's own best-fit scale vs the applied gt-calibration scale. A ratio != 1
            # means the generated motion-scale differs from gt's (scale/speed error now penalised).
            # Median only — the mean is meaningless (near-static gen clips blow s_gen_self up).
            ratio = np.asarray(s_self) / np.maximum(np.asarray(s_gens), 1e-12)
            scale_line += (f" ScaleDiag: gen-self/calib scale ratio "
                           f"median={np.median(ratio):.4f}  (1.0 = generated motion-scale matches gt)\n")
    else:
        scale_line = ""

    header = (
        "==============================================\n"
        f" Trajectory metrics for: {gen_json.stem}\n"
        f" GT json:  {gt_json}\n"
        f" Gen json: {gen_json}\n"
        f"{scale_line}"
        f" Clips:    matched={len(matched_keys)} gt_only={gt_only} gen_only={gen_only}\n"
        f" T used:   {T_used}  dim={args.dim}  horizon={'full' if args.max_dt is None else f'<= {args.max_dt}s'}\n"
        f" Date:     {datetime.now().isoformat(timespec='seconds')}\n"
        "==============================================\n"
    )
    body = (
        f"\nADE  mean = {ades.mean():.4f} m   median = {np.median(ades):.4f} m\n"
        f"FDE  mean = {fdes.mean():.4f} m   median = {np.median(fdes):.4f} m\n"
        f"AYE  mean = {ayes.mean():.6f} rad  ({aye_mean_deg:.4f} deg)"
        f"    median = {np.median(ayes):.6f} rad  ({aye_median_deg:.4f} deg)\n"
    )
    per_type_block = format_per_type_block(per_clip, stem_to_class)
    summary = header + body + per_type_block

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text(summary)
    print(summary)
    print(f"Wrote summary to {output_txt}")

    if args.per_clip_json is not None:
        per_clip_path = Path(args.per_clip_json).expanduser().resolve()
        per_clip_path.parent.mkdir(parents=True, exist_ok=True)
        with open(per_clip_path, "w") as f:
            json.dump(per_clip, f, indent=2)
        print(f"Wrote per-clip metrics to {per_clip_path}")


if __name__ == "__main__":
    main()
