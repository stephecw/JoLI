"""Precompute pixel-space LiDAR range images (native 32x1024), for the dedicated VAE fine-tune.

The VAE encoder+decoder fine-tune needs the range images in PIXEL space (you cannot
train an encoder from its own latents), but the raw nuScenes LiDAR sweeps (~217 GB)
live only on a per-machine local SSD. This script projects each clip's sweeps into the
compact **native 32x1024** 3-channel range image (range, intensity, validity), exactly
as ``range_image.build_range_image_tensor(..., upsample=False)``, and saves it as a
drop-in ``.pt`` next to the other precomputes — so training can read it from DAF on any
node. The dataset upsamples 32->256 (nearest, bit-identical) at load time.

Pure numpy/torch (no VAE, NO GPU) — run on the box that HAS the raw sweeps (writes to
DAF). 8x smaller than the upsampled 256-row form (~11 MB/clip fp16 -> ~83 GB train+val).

Default outputs:
    data/nuscenes_clips/{train,val}/.precomputed/lidar_range_images/<stem>.pt

On-disk schema:
    {
        "range_image": Tensor(T, 3, 32, 1024),  # native, normalised ~[-1,1]; fp16 by default
        "num_frames":  int,   # T
        "height":      int,   # H_native (32)
        "width":       int,   # W (1024)
        "fps":         float,
    }
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.plucker import entry_stem  # noqa: E402
from src.range_image import (  # noqa: E402
    RangeImageConfig,
    get_ring_lut,
    load_sweep,
    sweep_to_range_tensor,
)

NUSCENES_CLIPS = Path("data/nuscenes_clips")
DEFAULT_FPS = 12.0


def _default_splits(subdir: str) -> dict:
    return {
        "train": (NUSCENES_CLIPS / "train/nuscenes_clips_train_lidar.json",
                  NUSCENES_CLIPS / f"train/.precomputed/{subdir}"),
        "val": (NUSCENES_CLIPS / "val/nuscenes_clips_val_lidar.json",
                NUSCENES_CLIPS / f"val/.precomputed/{subdir}"),
    }


class LidarRangeImageDataset(Dataset):
    """Yields native ``(T, 3, 32, W)`` range-image sequences + stem (CPU projection)."""

    def __init__(self, entries: list[dict], dataroot: Path, row_of_ring, cfg: RangeImageConfig):
        self.entries = entries
        self.dataroot = Path(dataroot)
        self.row_of_ring = row_of_ring
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        frames = [sweep_to_range_tensor(load_sweep(self.dataroot / rel), self.row_of_ring,
                                        self.cfg, upsample=False)            # (3, 32, W) native
                  for rel in e["lidar_filenames"]]
        seq = torch.stack(frames, dim=0)                                     # (T, 3, 32, W) fp32
        return seq, entry_stem(e)


def _collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def _save_one(out_path: Path, seq: torch.Tensor, out_dtype: torch.dtype, fps: float) -> None:
    t, _, h, w = seq.shape
    torch.save(
        {"range_image": seq.to(out_dtype).contiguous(),
         "num_frames": int(t), "height": int(h), "width": int(w), "fps": float(fps)},
        out_path,
    )


def process_split(json_path: Path, out_dir: Path, dataroot: Path, row_of_ring,
                  cfg: RangeImageConfig, fps: float, out_dtype: torch.dtype,
                  num_workers: int, save_workers: int, overwrite: bool) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(json_path) as f:
        all_entries = json.load(f)
    total = len(all_entries)

    entries, n_skipped = list(all_entries), 0
    if not overwrite:
        kept = []
        for e in entries:
            if (out_dir / f"{entry_stem(e)}.pt").exists():
                n_skipped += 1
            else:
                kept.append(e)
        entries = kept
    if not entries:
        print(f"[{json_path.name}] nothing to do (skipped={n_skipped}/{total})")
        return 0, n_skipped

    ds = LidarRangeImageDataset(entries, dataroot, row_of_ring, cfg)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers,
                        collate_fn=_collate, persistent_workers=(num_workers > 0),
                        prefetch_factor=2 if num_workers > 0 else None)

    n_written = 0
    save_pool = ThreadPoolExecutor(max_workers=save_workers)
    futures: list = []
    pbar = tqdm(total=len(entries), desc=json_path.name)
    for seqs, stems in loader:
        for seq, stem in zip(seqs, stems):
            futures.append(save_pool.submit(_save_one, out_dir / f"{stem}.pt", seq, out_dtype, fps))
            n_written += 1
        pbar.update(len(stems))
        futures = [f for f in futures if not f.done()]
    pbar.close()
    for f in futures:
        f.result()
    save_pool.shutdown(wait=True)

    missing = [entry_stem(e) for e in all_entries if not (out_dir / f"{entry_stem(e)}.pt").exists()]
    assert not missing, f"{out_dir}: {len(missing)}/{total} .pt missing (sample {missing[:3]})"
    return n_written, n_skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "val", "all"], default="all")
    p.add_argument("--json_path", type=Path, default=None,
                   help="Override the lidar JSON for one split (e.g. the *_subset.json for a test). Use with --out_dir.")
    p.add_argument("--out_dir", type=Path, default=None, help="Override output dir. Use with --json_path.")
    p.add_argument("--dataroot", type=str, default="data/nuscenes",
                   help="nuScenes root holding the raw .pcd.bin sweeps (local SSD).")
    p.add_argument("--height", type=int, default=256, help="Upsampled height (H_up); only H_native=32 is stored.")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--min_range", type=float, default=1.0)
    p.add_argument("--range_clip_max", type=float, default=80.0)
    p.add_argument("--sentinel", type=float, default=-1.0)
    p.add_argument("--fps", type=float, default=DEFAULT_FPS)
    p.add_argument("--save_dtype", type=str, default="float16", choices=["float16", "float32"],
                   help="float16 (default, ~83 GB train+val, ~3-5 cm range quant) or float32 (~166 GB, lossless).")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--save_workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--out_subdir", type=str, default="lidar_range_images")
    args = p.parse_args()

    cfg = RangeImageConfig(H_up=args.height, W=args.width, min_range=args.min_range,
                           range_clip_max=args.range_clip_max, sentinel=args.sentinel)
    row_of_ring, _ = get_ring_lut()
    out_dtype = {"float16": torch.float16, "float32": torch.float32}[args.save_dtype]

    if args.json_path is not None or args.out_dir is not None:
        assert args.json_path is not None and args.out_dir is not None, "pass --json_path and --out_dir together"
        splits = [(args.json_path, args.out_dir)]
    else:
        d = _default_splits(args.out_subdir)
        splits = [d["train"], d["val"]] if args.split == "all" else [d[args.split]]

    for json_path, out_dir in splits:
        assert Path(json_path).exists(), f"missing input: {json_path}"
        n_w, n_s = process_split(Path(json_path), Path(out_dir), Path(args.dataroot), row_of_ring,
                                 cfg, args.fps, out_dtype, args.num_workers, args.save_workers, args.overwrite)
        print(f"[{Path(json_path).name}] wrote={n_w} skipped={n_s} -> {out_dir} (dtype={args.save_dtype})")


if __name__ == "__main__":
    main()
