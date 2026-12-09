"""Precompute LTX VAE latents for per-clip LiDAR range images.

For each clip in a nuScenes LiDAR JSON (see ``extract_nuscenes_lidar.py``), load
the 57 chosen ``.pcd.bin`` sweeps, project each into a ``(3, 256, 1024)`` range
image (range, intensity, validity mask) in the LiDAR sensor frame, feed the
``(T, 3, 256, 1024)`` sequence through the frozen LTX VAE encoder (deterministic
mean of the latent dist), apply the same normalisation as
``ltxv_trainer.ltxv_utils.encode_video``, and save the packed latent in the same
on-disk format as the RGB/raxel latents — drop-in for the existing dataloader.

CRITICAL: the LiDAR range images MUST be encoded with the SAME VAE checkpoint as
the RGB and raxel latents and the training model, otherwise the branches live in
incompatible latent spaces. All of them resolve to
``Lightricks/LTX-Video-0.9.5`` subfolder ``vae`` (the 0.9.5/0.9.6/0.9.7 models
share one VAE — see LTX-Video-Trainer/src/ltxv_trainer/model_loader.py). A guard
below asserts the requested model_id matches.

Default outputs:
    data/nuscenes_clips/{train,val}/.precomputed/lidar_range_latents/<stem>.pt

On-disk schema (matches ``latents/<stem>.pt``):
    {
        "latents":     Tensor(L=T_lat*H_lat*W_lat, C_lat=128), bf16
        "num_frames":  int,   # T_lat
        "height":      int,   # H_lat
        "width":       int,   # W_lat
        "fps":         float,
        "lidar_scale": float,
    }

"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from diffusers import AutoencoderKLLTXVideo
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
    upsample_range_image,
)

NUSCENES_CLIPS = Path("data/nuscenes_clips")
DEFAULT_FPS = 12.0

# The one VAE shared by RGB latents, raxel latents and the training model.
EXPECTED_VAE_ID = "Lightricks/LTX-Video-0.9.5"


def _default_splits(subdir: str) -> dict:
    return {
        "train": (
            NUSCENES_CLIPS / "train/nuscenes_clips_train_lidar.json",
            NUSCENES_CLIPS / f"train/.precomputed/{subdir}",
        ),
        "val": (
            NUSCENES_CLIPS / "val/nuscenes_clips_val_lidar.json",
            NUSCENES_CLIPS / f"val/.precomputed/{subdir}",
        ),
    }


def _normalize_latents(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Per-channel normalisation matching ltxv_trainer.ltxv_utils."""
    mean = mean.to(latents.device, latents.dtype).view(1, -1, 1, 1, 1)
    std = std.to(latents.device, latents.dtype).view(1, -1, 1, 1, 1)
    return (latents - mean) / std


def _pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """Equivalent to pack_latents(latents, 1, 1): (B, C, F, H, W) -> (B, F*H*W, C)."""
    b, c, f, h, w = latents.shape
    z = latents.reshape(b, c, f, 1, h, 1, w, 1)
    z = z.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7).flatten(1, 3)
    return z


class LidarRangeClipDataset(Dataset):
    """Yields per-clip range-image sequences ``(T, 3, H_up, W)`` and the stem."""

    def __init__(self, entries: list[dict], dataroot: Path, row_of_ring,
                 cfg: RangeImageConfig, range_images_dir: Path | None = None):
        self.entries = entries
        self.dataroot = Path(dataroot)
        self.row_of_ring = row_of_ring
        self.cfg = cfg
        # When set, read precomputed NATIVE range images (T,3,H_native,W) and upsample
        # to (T,3,H_up,W) instead of projecting from raw .bin sweeps. Used for NCore
        # (no .bin; range images come from extract_ncore_lidar.py via the SDK) — and
        # works for any H_native (32 nuScenes / 128 NCore -> H_up=256).
        self.range_images_dir = Path(range_images_dir) if range_images_dir is not None else None

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        stem = entry_stem(e)
        if self.range_images_dir is not None:
            d = torch.load(self.range_images_dir / f"{stem}.pt", map_location="cpu", weights_only=True)
            native = d["range_image"].float()                    # (T, 3, H_native, W)
            seq = upsample_range_image(native, self.cfg)         # (T, 3, H_up, W)
            return seq, stem
        frames = []
        for rel in e["lidar_filenames"]:
            pts = load_sweep(self.dataroot / rel)
            frames.append(sweep_to_range_tensor(pts, self.row_of_ring, self.cfg,
                                                upsample=True))
        seq = torch.stack(frames, dim=0)             # (T, 3, H, W) fp32
        return seq, stem


def _collate(batch):
    seqs = torch.stack([b[0] for b in batch], dim=0)  # (B, T, 3, H_up, W)
    stems = [b[1] for b in batch]
    return seqs, stems


@torch.inference_mode()
def encode_batch_to_latent(
    vae: AutoencoderKLLTXVideo,
    seqs: torch.Tensor,             # (B, T, 3, H, W) on CPU, fp32, already ~[-1,1]
    out_dtype: torch.dtype,
    lidar_scale: float,
) -> tuple[torch.Tensor, int, int, int]:
    """Encode a batched range-image video into LTX-aligned packed latents.

    ``lidar_scale`` divides the tensor before ``vae.encode`` (default 1.0 — the
    range image is already normalised to ~[-1, 1] by ``build_range_image_tensor``,
    unlike the metric-origin raxels; persisted for traceability/inversion).
    """
    assert seqs.ndim == 5 and seqs.shape[2] == 3, (
        f"seqs must be (B, T, 3, H, W), got {tuple(seqs.shape)}"
    )
    x = seqs.permute(0, 2, 1, 3, 4).contiguous()                 # (B, 3, T, H, W)
    x = x.to(device=vae.device, dtype=vae.dtype, non_blocking=True)
    if lidar_scale != 1.0:
        x = x / lidar_scale

    z = vae.encode(x).latent_dist.mean                            # (B, 128, T_lat, H_lat, W_lat)
    z = _normalize_latents(z, vae.latents_mean, vae.latents_std)
    _, _, t_lat, h_lat, w_lat = z.shape
    z_packed = _pack_latents(z)                                   # (B, T_lat*H_lat*W_lat, 128)
    # A NaN/inf latent is invisible on disk and survives the skip-existing resume; it only shows
    # up as a poisoned loss during DiT training (same guard as precompute_depth_latents.py).
    if not torch.isfinite(z_packed).all():
        n_bad = int((~torch.isfinite(z_packed)).sum())
        raise RuntimeError(f"non-finite latent after encode ({n_bad} elements, vae_dtype={vae.dtype}) "
                           f"— refusing to write; re-run with --vae_dtype bfloat16 or float32.")
    return z_packed.to(out_dtype).contiguous().cpu(), t_lat, h_lat, w_lat


def _save_one(out_path: Path, packed: torch.Tensor, t_lat: int, h_lat: int,
              w_lat: int, fps: float, lidar_scale: float, extra: dict | None = None) -> None:
    # Write to a sidecar then atomically rename: a direct torch.save that dies mid-write
    # (disk full, GPFS quota) leaves a truncated .pt that the skip-existing resume treats
    # as done and never regenerates — it only blows up at training. os.replace publishes
    # the final name only once the whole tensor is on disk.
    tmp_path = out_path.with_suffix(".pt.tmp")
    rec = {
        "latents":     packed,
        "num_frames":  int(t_lat),
        "height":      int(h_lat),
        "width":       int(w_lat),
        "fps":         float(fps),
        "lidar_scale": float(lidar_scale),
    }
    # Only the camera-crop mode adds fields (the same keys on every file of its dir), so the
    # historical dirs keep their exact schema.
    rec.update(extra or {})
    torch.save(rec, tmp_path)
    tmp_path.replace(out_path)


def process_split(
    json_path: Path,
    out_dir: Path,
    vae: AutoencoderKLLTXVideo,
    dataroot: Path,
    row_of_ring,
    cfg: RangeImageConfig,
    fps: float,
    out_dtype: torch.dtype,
    batch_size: int,
    num_workers: int,
    save_workers: int,
    overwrite: bool,
    lidar_scale: float,
    range_images_dir: Path | None = None,
    extra: dict | None = None,
    shard_id: int = 0,
    num_shards: int = 1,
) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(json_path) as f:
        all_entries = json.load(f)
    # Data-parallel sharding across the GPUs of one node: modulo on the JSON order (one worker
    # per GPU, as in precompute_depth_latents.py). num_shards=1 keeps every entry.
    all_entries = [e for gi, e in enumerate(all_entries) if gi % num_shards == shard_id]
    total = len(all_entries)

    entries = list(all_entries)
    n_skipped = 0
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

    ds = LidarRangeClipDataset(entries, dataroot, row_of_ring, cfg,
                               range_images_dir=range_images_dir)
    pin_memory = (vae.device.type == "cuda")
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    n_written = 0
    save_pool = ThreadPoolExecutor(max_workers=save_workers)
    save_futures: list = []

    pbar = tqdm(total=len(entries), desc=json_path.name)
    for seqs, stems in loader:
        packed, t_lat, h_lat, w_lat = encode_batch_to_latent(
            vae, seqs, out_dtype, lidar_scale=lidar_scale,
        )
        for i, stem in enumerate(stems):
            out_path = out_dir / f"{stem}.pt"
            save_futures.append(save_pool.submit(
                _save_one, out_path, packed[i].clone(),
                t_lat, h_lat, w_lat, fps, lidar_scale, extra,
            ))
            n_written += 1
        pbar.update(len(stems))
        # Reap completed writes via .result() so a write exception (disk full, GPFS quota)
        # propagates instead of being silently dropped with the future.
        for f in [f for f in save_futures if f.done()]:
            f.result()
        save_futures = [f for f in save_futures if not f.done()]

    pbar.close()
    for f in save_futures:
        f.result()
    save_pool.shutdown(wait=True)

    missing = [entry_stem(e) for e in all_entries
               if not (out_dir / f"{entry_stem(e)}.pt").exists()]
    assert not missing, (
        f"{out_dir}: {len(missing)} .pt missing of {total} JSON entries "
        f"(sample: {missing[:3]})"
    )
    return n_written, n_skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "val", "all"], default="all")
    p.add_argument("--json_path", type=Path, default=None,
                   help="Override the lidar JSON for a single split. Use with --out_dir.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Override the output directory. Use with --json_path.")
    p.add_argument("--dataroot", type=str, default="data/nuscenes",
                   help="nuScenes root, prepended to each lidar_filenames entry.")
    p.add_argument("--range_images_dir", type=Path, default=None,
                   help="Read precomputed NATIVE range images (T,3,H_native,W) from this "
                        "dir (<stem>.pt) and upsample to H_up, INSTEAD of projecting from "
                        ".bin sweeps. Required for NCore (no .bin) — fed by extract_ncore_lidar.py.")
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1,
                   help="Data-parallel sharding across GPUs of one node (modulo on the JSON order); "
                        "launch one worker per GPU.")
    p.add_argument("--height", type=int, default=256, help="Upsampled range-image height (H_up).")
    p.add_argument("--width", type=int, default=1024, help="Azimuth bins (W).")
    p.add_argument("--fps", type=float, default=DEFAULT_FPS)
    p.add_argument("--min_range", type=float, default=1.0)
    p.add_argument("--range_clip_max", type=float, default=80.0)
    p.add_argument("--sentinel", type=float, default=-1.0)
    p.add_argument("--lidar_scale", type=float, default=1.0,
                   help="Divide range images by this before vae.encode (default 1.0: "
                        "they are already ~[-1,1]). Persisted in each .pt.")
    p.add_argument("--model_id", type=str, default=EXPECTED_VAE_ID)
    p.add_argument("--vae_dir", type=Path, default=None,
                   help="Load a fine-tuned LiDAR VAE from this checkpoint dir (the "
                        "step_XXXXX/vae dir) INSTEAD of model_id/subfolder=vae. The LiDAR "
                        "branch then lives in its OWN latent space (the shared-VAE guard is "
                        "auto-bypassed) — use a DISTINCT --latents_subdir so the frozen-VAE "
                        "latents are not clobbered. A v2 circular-conv checkpoint is "
                        "re-patched from its circular_width.json marker on load.")
    p.add_argument("--allow_vae_mismatch", action="store_true",
                   help="Bypass the shared-VAE guard (advanced; breaks latent-space "
                        "compatibility with the RGB/raxel branches).")
    p.add_argument("--vae_dtype", type=str, default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--save_dtype", type=str, default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--latents_subdir", type=str, default="lidar_range_latents")
    args = p.parse_args()
    assert 0 <= args.shard_id < args.num_shards, f"invalid shard {args.shard_id}/{args.num_shards}"

    # --- shared-VAE guard --------------------------------------------------
    # A fine-tuned LiDAR VAE (--vae_dir) DELIBERATELY has its own latent space, so the
    # guard does not apply; it only protects the model_id (frozen-VAE) path.
    if args.vae_dir is None and args.model_id != EXPECTED_VAE_ID and not args.allow_vae_mismatch:
        raise SystemExit(
            f"model_id={args.model_id!r} != expected {EXPECTED_VAE_ID!r}. The LiDAR "
            f"latents must use the SAME VAE as the RGB/raxel latents and training "
            f"model, else the branches live in incompatible latent spaces. Pass "
            f"--allow_vae_mismatch only if you really know what you're doing."
        )

    if args.json_path is not None or args.out_dir is not None:
        assert args.json_path is not None and args.out_dir is not None, (
            "pass --json_path and --out_dir together"
        )
        splits = [(args.json_path, args.out_dir)]
    else:
        default_splits = _default_splits(args.latents_subdir)
        splits = ([default_splits["train"], default_splits["val"]]
                  if args.split == "all" else [default_splits[args.split]])

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    vae_dtype = dtype_map[args.vae_dtype]
    out_dtype = dtype_map[args.save_dtype]

    cfg = RangeImageConfig(H_up=args.height, W=args.width, min_range=args.min_range,
                           range_clip_max=args.range_clip_max, sentinel=args.sentinel)
    # Ring LUT only needed when projecting from sweeps (NOT in --range_images_dir mode).
    row_of_ring = None if args.range_images_dir is not None else get_ring_lut()[0]

    if args.vae_dir is not None:
        print(f"Loading fine-tuned LiDAR VAE from {args.vae_dir} in {args.vae_dtype}...")
        vae = AutoencoderKLLTXVideo.from_pretrained(
            str(args.vae_dir), torch_dtype=vae_dtype
        ).to(args.device).eval()
        # v2 (circular azimuth conv) is code-level, not in the weights: re-apply from the
        # checkpoint's circular_width.json marker so it encodes with its trained convs
        # (mirrors eval_lidar_range_decoded.py / generate decode). No-op for non-v2 dirs.
        from src.ltx_circular_conv import maybe_patch_vae_circular_from_marker  # noqa: PLC0415
        maybe_patch_vae_circular_from_marker(vae, args.vae_dir)
    else:
        print(f"Loading VAE {args.model_id} subfolder=vae in {args.vae_dtype}...")
        vae = AutoencoderKLLTXVideo.from_pretrained(
            args.model_id, subfolder="vae", torch_dtype=vae_dtype
        ).to(args.device).eval()
    assert int(vae.latents_mean.numel()) == 128, (
        f"unexpected VAE latent channels {int(vae.latents_mean.numel())} (want 128); "
        f"is this the LTX 0.9.5 VAE?"
    )
    src_desc = (f"fine-tuned {args.vae_dir}" if args.vae_dir is not None
                else f"{args.model_id} — shared with RGB/raxel branches")
    print(f"VAE OK: {src_desc} (latent C=128).")

    for json_path, out_dir in splits:
        assert Path(json_path).exists(), f"missing input: {json_path}"
        n_w, n_s = process_split(
            Path(json_path), Path(out_dir),
            vae=vae, dataroot=Path(args.dataroot), row_of_ring=row_of_ring, cfg=cfg,
            fps=args.fps, out_dtype=out_dtype, batch_size=args.batch_size,
            num_workers=args.num_workers, save_workers=args.save_workers,
            overwrite=args.overwrite, lidar_scale=args.lidar_scale,
            range_images_dir=args.range_images_dir,
            shard_id=args.shard_id, num_shards=args.num_shards,
        )
        print(f"[{Path(json_path).name}] wrote={n_w} skipped={n_s} -> {out_dir} "
              f"(lidar_scale={args.lidar_scale})")


if __name__ == "__main__":
    main()
