#!/usr/bin/env python
"""Selection-based Chamfer Distance — the ONE CD metric for LiDAR generation (2026-07-07).

Replaces the horizon/timestamp-paired Chamfer (``compute_uniscene_chamfer.py`` /
``compute_lidar_bev_metrics.py --only_chamfer``), which mislabelled UniScene's per-keyframe
generations as forecast horizons and paired via a ±0.15 s timestamp tolerance over a coverage
SUBSET (906/1348 clips). Instead BOTH models are scored on the IDENTICAL shared 750×5 = 3750
selection scans (``build_lidar_eval_selection.py``): for each (window, keyframe) we take the
generated cloud AT THAT EXACT KEYFRAME and the SAME keyframe's real GT sweep, crop to the Genesis
volume, and average the HERMES/Genesis Chamfer (``chamfer_distance``, m², squared, 0.5-averaged).
No horizons, no timestamp slack — frame-exact, symmetric across models, full 3750 coverage.

Candidate source (``--source``):
  ``pt_range``     OUR ``{stem}_lidar.pt`` range images, decoded at each keyframe's ``frame_idx``
                   (``--gen_dir`` = the run's output dir, e.g. ``outputs/generated_val_..._joint``).
  ``uniscene_npy`` UniScene per-clip clouds ``clip{gid:06d}/{i}_{token}.npy`` under the selection run's
                   ``clips/pred`` (``--gen_dir`` = that ``clips/pred`` dir).

GT = the keyframe's real sweep (selection ``lidar_rel``, under ``--dataroot``), loaded + filtered +
cropped identically for both models. Writes ``cd_gen_{global,turns,other}: <m²>`` (+ n) to
``--output-txt``; the CSV export reads ``cd_gen_global``.

Run (trainer venv, CPU):
  python scripts/compute_selection_chamfer.py --source pt_range \
      --gen_dir outputs/generated_val_nuscenes_lora_2b_joint_rgb_lidar_vae_v2_step30000_joint \
      --run-name joint_vae_v2_step30000 --output-txt metrics/<name>_selcd.txt [--cd_xy_range 90]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from src.lidar_bev_metrics import (  # noqa: E402
    CD_XY_RANGE, CD_Z_MIN, CD_Z_MAX, chamfer_distance, crop_to_region,
)
from src.range_image import (  # noqa: E402
    RangeImageConfig, get_ring_lut, load_sweep, filter_points, range_image_to_points,
)

DEFAULT_SEL = REPO_ROOT / "data" / "lidar_eval_selection.json"
# "turns" = the maneuver classes (rest = "other"); matches the split used elsewhere.
TURN_CLASSES = {"turn_left", "turn_right", "lane_change_left", "lane_change_right"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["pt_range", "uniscene_npy"], required=True)
    p.add_argument("--gen_dir", type=Path, required=True,
                   help="pt_range: run dir with {stem}_lidar.pt ; uniscene_npy: the clips/pred dir.")
    p.add_argument("--selection_json", type=Path, default=DEFAULT_SEL)
    p.add_argument("--dataroot", type=str, default="data/nuscenes")
    p.add_argument("--clip_classes_json", type=Path, default=REPO_ROOT / "data" / "clip_classes.json")
    p.add_argument("--cd_xy_range", type=float, default=CD_XY_RANGE)
    p.add_argument("--cd_z_min", type=float, default=CD_Z_MIN)
    p.add_argument("--cd_z_max", type=float, default=CD_Z_MAX)
    p.add_argument("--run-name", dest="run_name", default=None)
    p.add_argument("--output-txt", dest="output_txt", type=Path, required=True)
    p.add_argument("--max_windows", type=int, default=None, help="cap #windows (smoke test).")
    args = p.parse_args()

    import torch

    cfg = RangeImageConfig(H_up=256, W=1024, min_range=1.0, range_clip_max=80.0, sentinel=-1.0)
    _, elev = get_ring_lut()
    dataroot = Path(args.dataroot)
    xy, zmn, zmx = args.cd_xy_range, args.cd_z_min, args.cd_z_max

    windows = json.load(open(args.selection_json))["windows"]
    if args.max_windows:
        windows = windows[: args.max_windows]
    classes = {}
    if args.clip_classes_json.exists():
        classes = json.load(open(args.clip_classes_json)).get("by_split", {}).get("val", {})

    gt_cache: dict[str, np.ndarray] = {}                 # lidar_rel -> cropped GT xyz (real scan is deterministic)

    def gt_cloud(lidar_rel: str) -> np.ndarray:
        if lidar_rel not in gt_cache:
            raw = filter_points(load_sweep(dataroot / lidar_rel), cfg)
            gt_cache[lidar_rel] = crop_to_region(raw[:, :3].astype(np.float64), xy, zmn, zmx)
        return gt_cache[lidar_rel]

    cd = {"global": [], "turns": [], "other": []}
    miss = 0
    print(f"[selcd] source={args.source} gen_dir={args.gen_dir} vol=|x|,|y|<={xy:.1f} z[{zmn:.0f},{zmx:.0f}] "
          f"windows={len(windows)}", flush=True)

    for w in tqdm(windows, desc="selection CD"):
        stem, gid = w["stem"], w["gid"]
        grp = "turns" if classes.get(stem) in TURN_CLASSES else "other"
        rng, T = None, 0
        if args.source == "pt_range":
            pt = args.gen_dir / f"{stem}_lidar.pt"
            if not pt.exists():
                miss += len(w["keyframes"]); continue
            rng = torch.load(str(pt), map_location="cpu", weights_only=True)["range_image"]
            if rng.dim() == 3:
                rng = rng.unsqueeze(0)
            T = rng.shape[0]
        for i, k in enumerate(w["keyframes"]):
            if args.source == "pt_range":
                fi = k["frame_idx"]
                if fi >= T:
                    miss += 1; continue
                gen = range_image_to_points(rng[fi, 0].numpy(), rng[fi, 2].numpy(), elev, cfg)
            else:  # uniscene_npy
                f = args.gen_dir / f"clip_{gid:06d}" / f"{i}_{k['token']}.npy"
                if not f.exists():
                    miss += 1; continue
                gen = np.load(f).reshape(-1, 4)[:, :3]
            genc = crop_to_region(np.asarray(gen, np.float64), xy, zmn, zmx)
            gtc = gt_cloud(k["lidar_rel"])
            if genc.shape[0] == 0 or gtc.shape[0] == 0:
                miss += 1; continue
            d = chamfer_distance(genc, gtc)
            cd["global"].append(d); cd[grp].append(d)

    lines = [
        f"=== Selection Chamfer (3750 eval scans, |x|,|y|<={xy:.1f} m, z[{zmn:.0f},{zmx:.0f}], "
        f"m² squared, gen vs paired GT sweep, frame-exact) ===",
        f"run: {args.run_name}   source: {args.source}   gen_dir: {args.gen_dir}",
    ]
    for g in ("global", "turns", "other"):
        v = cd[g]
        lines.append(f"cd_gen_{g}: {np.mean(v):.6f}   (n={len(v)})" if v else f"cd_gen_{g}: nan   (n=0)")
    if miss:
        lines.append(f"skipped: {miss}")
    args.output_txt.parent.mkdir(parents=True, exist_ok=True)
    args.output_txt.write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n -> {args.output_txt}", flush=True)
    return 0


if __name__ == "__main__":
    import os
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
