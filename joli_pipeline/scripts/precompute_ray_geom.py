"""Precompute per-clip ray-geometry tensors for the dual-branch RGB+LiDAR model.

For each clip, build the per-token ray ``(o, d)`` in the shared per-clip ego-0 frame at
the LATENT token grid, for both modalities, and save them drop-in under ``.precomputed/``:

    ray_geom_rgb/<stem>.pt     (keyed like the RGB video latents)   from the cam JSON
    ray_geom_lidar/<stem>.pt   (keyed like the lidar_range latents) from the lidar JSON

These feed the UCPE Relative Ray Encoding in the inter-modal cross-attention (see
``src/ray_encoding.py``). Pure numpy/torch (no VAE / GPU), so it runs in either env.

On-disk schema (one .pt per clip):
    {
        "rays":       Tensor(L = T_lat*H_lat*W_lat, 6) fp32,   # [o(3), d(3)] in ego-0
        "num_frames": int,   # T_lat
        "height":     int,   # H_lat
        "width":      int,   # W_lat
    }

Token order matches LTX's (t, h, w) flatten, identical to the video / raxel / lidar
latents, so the lookups align by stem with no resampling.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.plucker import entry_stem  # noqa: E402
from src.range_image import get_ring_lut  # noqa: E402
from src.ray_encoding import rgb_token_rays, lidar_token_rays  # noqa: E402

NUSCENES_CLIPS = Path("data/nuscenes_clips")


def _lidar_stem(entry: dict) -> str:
    """Bare stem for a lidar JSON entry (single sensor, no cam_short)."""
    return f"{entry['scene_name']}_clip{entry['clip_idx']:03d}"


def _save(rays: torch.Tensor, grid: tuple[int, int, int], out_path: Path) -> None:
    t, h, w = grid
    assert rays.shape == (t * h * w, 6), f"bad rays shape {tuple(rays.shape)} for grid {grid}"
    assert torch.isfinite(rays).all(), f"non-finite rays for {out_path.name}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"rays": rays.to(torch.float32).contiguous(),
         "num_frames": t, "height": h, "width": w},
        out_path,
    )


def _shard(entries: list, shard_idx: int, num_shards: int) -> list:
    """Deterministic strided slice of the entry list (balanced, order-independent).

    Strided (``[i::n]``) rather than contiguous: the manifests are grouped by scene, so a
    contiguous split would give shards of very uneven cost. Every entry lands in exactly one
    shard for a given ``num_shards``, so parallel shards never write the same .pt.
    """
    if num_shards <= 1:
        return entries
    assert 0 <= shard_idx < num_shards, f"shard_idx {shard_idx} out of range for {num_shards} shards"
    return entries[shard_idx::num_shards]


def process_rgb(cam_json: Path, out_dir: Path, grid: tuple[int, int, int],
                shard_idx: int = 0, num_shards: int = 1, skip_existing: bool = False) -> int:
    with open(cam_json) as f:
        entries = _shard(json.load(f), shard_idx, num_shards)
    t, h, w = grid
    n = 0
    for e in tqdm(entries, desc=f"rgb {cam_json.name}"):
        out_path = out_dir / f"{entry_stem(e)}.pt"
        if skip_existing and out_path.exists():
            continue
        rays = rgb_token_rays(e, t, h, w, dtype=torch.float32)
        _save(rays, grid, out_path)
        n += 1
    return n


def process_lidar(lidar_json: Path, out_dir: Path, grid: tuple[int, int, int],
                  ring_lut_path: Path | None = None, height_native: int | None = None,
                  shard_idx: int = 0, num_shards: int = 1, skip_existing: bool = False) -> int:
    with open(lidar_json) as f:
        entries = _shard(json.load(f), shard_idx, num_shards)
    # NCore uses a 128-row LUT (src/ncore_lidar_ring_lut.npz); nuScenes the default 32-row.
    _, elev_of_row = get_ring_lut(ring_lut_path) if ring_lut_path is not None else get_ring_lut()
    t, h, w = grid
    # ⚠️ `lidar_token_rays` picks each latent row's anchor beam as `up_row_mid // (H_up // H_native)`,
    # so H_native MUST match the LUT's row count. It defaults to 32 and was never passed here, so a
    # 128-row LUT (NCore / PhysicalAI Hesai) was indexed with stride 8 -> the 8 latent rows landed on
    # LUT rows 2,6,..,30, i.e. the BOTTOM QUARTER of the beam stack: elevations spanning 13.5 deg
    # ([-23.7, -10.1], all downward) instead of 31.7 deg ([-20.9, +10.7]). See errors.md.
    if height_native is None:
        height_native = int(elev_of_row.shape[0])
    if height_native != elev_of_row.shape[0]:
        print(f"[warn] --h_native {height_native} != ring LUT rows {elev_of_row.shape[0]}: "
              f"reproducing a non-native anchoring on purpose (train-consistency probe?)")
    n = 0
    for e in tqdm(entries, desc=f"lidar {lidar_json.name}"):
        if "T_ego_lidar" not in e or "T_ego0_ego" not in e:
            raise KeyError(
                f"{lidar_json.name} entry {_lidar_stem(e)} lacks T_ego_lidar/T_ego0_ego — "
                f"re-run extract_nuscenes_lidar.py (the pose fields were added for UCPE)."
            )
        out_path = out_dir / f"{_lidar_stem(e)}.pt"
        if skip_existing and out_path.exists():
            continue
        rays = lidar_token_rays(e, elev_of_row, t, h, w, height_native=height_native,
                                dtype=torch.float32)
        _save(rays, grid, out_path)
        n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    p.add_argument("--clips_dir", type=Path, default=NUSCENES_CLIPS)
    p.add_argument("--dataset_prefix", type=str, default="nuscenes",
                   help="Filename prefix for the per-split cam/lidar JSONs "
                        "({prefix}_clips_{split}_{cam,lidar}.json). 'nuscenes' (default) keeps "
                        "the legacy behaviour; pass 'ncore' for the NCore tree.")
    p.add_argument("--cam_suffix", type=str, default="", help="e.g. '_subset' to match a subset JSON")
    p.add_argument("--rgb_grid", type=int, nargs=3, default=[8, 14, 24],
                   help="RGB latent grid (T_lat H_lat W_lat); 448x768 video -> 8 14 24")
    p.add_argument("--lidar_grid", type=int, nargs=3, default=[8, 8, 32],
                   help="Temporal, vertical and horizontal token counts of the 360-degree LiDAR grid.")
    p.add_argument("--modalities", nargs="+", default=["rgb", "lidar"], choices=["rgb", "lidar"])
    p.add_argument("--ring_lut", type=Path, default=None,
                   help="Ring LUT npz for the LiDAR rays (default: nuScenes 32-row). "
                        "Pass src/ncore_lidar_ring_lut.npz for the NCore 128-beam tree.")
    p.add_argument("--h_native", type=int, default=None,
                   help="native beam count anchoring each latent row (default = the ring LUT's own "
                        "row count, i.e. 32 nuScenes / 128 Hesai). Pass 32 WITH a 128-row LUT only "
                        "to reproduce the pre-fix anchoring the 128-beam trees were built with.")
    p.add_argument("--rgb_out_subdir", type=str, default="ray_geom_rgb",
                   help="output subdir under .precomputed/ for the camera rays (default ray_geom_rgb). "
                        "Use a distinct name for another grid (e.g. the half-resolution ring views) so "
                        "the canonical dir is never overwritten.")
    p.add_argument("--lidar_out_subdir", type=str, default="ray_geom_lidar",
                   help="output subdir under .precomputed/ (default ray_geom_lidar). Use a distinct "
                        "name for a variant so the canonical dir is never overwritten.")
    p.add_argument("--num_shards", type=int, default=1,
                   help="split the manifest into N disjoint strided shards; run one job per shard "
                        "(a 581k-clip tree is ~1h35 single-shard, ~25 min over 4).")
    p.add_argument("--shard_idx", type=int, default=0, help="which shard this process handles (0-based).")
    p.add_argument("--skip_existing", action="store_true",
                   help="skip clips whose .pt is already there — makes a re-run after a walltime "
                        "kill or a preemption (qgpu_exp/_free REQUEUE) resume instead of redo. "
                        "⚠️ ONLY on a dir written in the SAME convention: it cannot tell a stale "
                        ".pt (e.g. the pre-h_native-fix geometry) from a fresh one, so on a dir "
                        "you are re-precomputing to FIX it, wipe the dir first or leave this off.")
    args = p.parse_args()
    if args.num_shards > 1:
        print(f"[shard] {args.shard_idx + 1}/{args.num_shards} (strided)"
              f"{' skip_existing' if args.skip_existing else ''}")

    totals = {}
    for split in args.splits:
        base = args.clips_dir / split
        pre = base / ".precomputed"
        if "rgb" in args.modalities:
            cam_json = base / f"{args.dataset_prefix}_clips_{split}_cam{args.cam_suffix}.json"
            assert cam_json.exists(), f"missing {cam_json}"
            totals[f"{split}/rgb"] = process_rgb(cam_json, pre / args.rgb_out_subdir, tuple(args.rgb_grid),
                                                 shard_idx=args.shard_idx, num_shards=args.num_shards,
                                                 skip_existing=args.skip_existing)
        if "lidar" in args.modalities:
            lidar_json = base / f"{args.dataset_prefix}_clips_{split}_lidar{args.cam_suffix}.json"
            assert lidar_json.exists(), f"missing {lidar_json}"
            totals[f"{split}/lidar"] = process_lidar(lidar_json, pre / args.lidar_out_subdir,
                                                     tuple(args.lidar_grid), ring_lut_path=args.ring_lut,
                                                     height_native=args.h_native,
                                                     shard_idx=args.shard_idx, num_shards=args.num_shards,
                                                     skip_existing=args.skip_existing)

    print("\n=== ray-geom precompute summary ===")
    for k, v in totals.items():
        print(f"  {k}: {v} clips")


if __name__ == "__main__":
    main()
