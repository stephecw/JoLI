"""Precompute LTX VAE latents for per-clip raxels.

For each clip in a nuScenes camera JSON, build the per-pixel raxels in the
ego_0 frame at the LTX target resolution (448 x 768 by default), feed them
through the frozen LTX VAE encoder (deterministic mean of the latent dist),
apply the same normalisation as ``ltxv_trainer.ltxv_utils.encode_video``, and
save the packed latent in the same on-disk format as the video latents
produced by LTX-Video-Trainer's ``preprocess_dataset.py``. This makes the
file drop-in compatible with the existing dataloader.

Default outputs:
    data/nuscenes_clips/{train,val}/.precomputed/raxel_latents/<stem>.pt

On-disk schema (matches ``latents/<stem>.pt``):
    {
        "latents":    Tensor(L=T_lat*H_lat*W_lat, C_lat=128), bf16
        "num_frames": int,   # T_lat
        "height":     int,   # H_lat
        "width":      int,   # W_lat
        "fps":        float,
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
sys.path.insert(0, str(REPO_ROOT / "src"))      # so raxel.py can fall back to `import plucker`
from src.plucker import entry_stem  # noqa: E402
from src.raxel import compute_raxel_for_entry  # noqa: E402

NUSCENES_CLIPS = Path("data/nuscenes_clips")

def _default_splits(subdir: str) -> dict:
    return {
        "train": (
            NUSCENES_CLIPS / "train/nuscenes_clips_train_cam.json",
            NUSCENES_CLIPS / f"train/.precomputed/{subdir}",
        ),
        "val": (
            NUSCENES_CLIPS / "val/nuscenes_clips_val_cam.json",
            NUSCENES_CLIPS / f"val/.precomputed/{subdir}",
        ),
    }

# nuScenes clip extraction fps (see scripts/extract_nuscenes_cameras.py).
DEFAULT_FPS = 12.0


def _normalize_latents(latents: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Per-channel normalisation matching ltxv_trainer.ltxv_utils."""
    mean = mean.to(latents.device, latents.dtype).view(1, -1, 1, 1, 1)
    std = std.to(latents.device, latents.dtype).view(1, -1, 1, 1, 1)
    return (latents - mean) / std


def _pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """Equivalent to pack_latents(latents, 1, 1) from ltxv_trainer.

    (B, C, F, H, W) -> (B, F*H*W, C).
    """
    b, c, f, h, w = latents.shape
    z = latents.reshape(b, c, f, 1, h, 1, w, 1)
    z = z.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7).flatten(1, 3)
    return z


class RaxelClipDataset(Dataset):
    """Yields per-clip raxel tensors (T, 3, H, W) and the output stem.

    All entries in a split share the same ``num_frames`` (asserted in
    ``PluckerCamLookup`` upstream) so the default collate stacks cleanly into
    ``(B, T, 3, H, W)``.
    """

    def __init__(self, entries: list[dict], height: int, width: int,
                 d_scale: float = 1.0):
        self.entries = entries
        self.height = height
        self.width = width
        self.d_scale = d_scale

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        stem = entry_stem(e)
        # fp32 on CPU; the VAE will downcast on H2D in the main thread.
        raxel = compute_raxel_for_entry(e, height=self.height, width=self.width,
                                        dtype=torch.float32, d_scale=self.d_scale)
        # pin in workers is not allowed; pin in the main loop after collate.
        return raxel, stem


def _collate(batch):
    raxels = torch.stack([b[0] for b in batch], dim=0)   # (B, T, 3, H, W)
    stems = [b[1] for b in batch]
    return raxels, stems


@torch.inference_mode()
def encode_batch_to_latent(
    vae: AutoencoderKLLTXVideo,
    raxels: torch.Tensor,           # (B, T, 3, H, W) on CPU, pinned, fp32
    out_dtype: torch.dtype,
    raxel_scale: float,
) -> tuple[torch.Tensor, int, int, int]:
    """Encode a batched raxel video into the LTX-aligned packed latents.

    ``raxel_scale`` divides the raxel tensor before ``vae.encode`` to map raw
    metric ranges (origins up to ~50 m on nuScenes) into the VAE's expected
    [-1, 1]-ish input distribution. The inverse multiplication is applied
    post-decode by the consumers (e.g. ``eval_raxel_decoded.py``).

    Returns:
        packed_latents: (B, T_lat * H_lat * W_lat, C_lat=128) in ``out_dtype`` on CPU.
        T_lat, H_lat, W_lat
    """
    assert raxels.ndim == 5 and raxels.shape[2] == 3, (
        f"raxels must be (B, T, 3, H, W), got {tuple(raxels.shape)}"
    )

    # (B, T, 3, H, W) -> (B, 3, T, H, W) for the VAE; H2D async, then cast.
    x = raxels.permute(0, 2, 1, 3, 4).contiguous()
    x = x.to(device=vae.device, dtype=vae.dtype, non_blocking=True)
    if raxel_scale != 1.0:
        x = x / raxel_scale

    z = vae.encode(x).latent_dist.mean                  # (B, 128, T_lat, H_lat, W_lat)
    z = _normalize_latents(z, vae.latents_mean, vae.latents_std)
    _, _, t_lat, h_lat, w_lat = z.shape

    z_packed = _pack_latents(z)                         # (B, T_lat*H_lat*W_lat, 128)
    return z_packed.to(out_dtype).contiguous().cpu(), t_lat, h_lat, w_lat


def _save_one(out_path: Path, packed: torch.Tensor, t_lat: int, h_lat: int,
              w_lat: int, fps: float, raxel_scale: float, d_scale: float) -> None:
    torch.save(
        {
            "latents":     packed,
            "num_frames":  int(t_lat),
            "height":      int(h_lat),
            "width":       int(w_lat),
            "fps":         float(fps),
            "raxel_scale": float(raxel_scale),
            "d_scale":     float(d_scale),
        },
        out_path,
    )


def process_split(
    json_path: Path,
    out_dir: Path,
    vae: AutoencoderKLLTXVideo,
    height: int,
    width: int,
    fps: float,
    out_dtype: torch.dtype,
    batch_size: int,
    num_workers: int,
    save_workers: int,
    overwrite: bool,
    raxel_scale: float,
    d_scale: float,
    shard_id: int = 0,
    num_shards: int = 1,
) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(json_path) as f:
        all_entries = json.load(f)
    total = len(all_entries)

    # Multi-GPU sharding: each process handles a disjoint stripe of the cam JSON
    # (round-robin on index). Output is idempotent (skip-existing), so shards can
    # run concurrently on different GPUs writing into the SAME out_dir.
    shard_entries = all_entries[shard_id::num_shards] if num_shards > 1 else all_entries
    if num_shards > 1:
        print(f"[{json_path.name}] shard {shard_id}/{num_shards}: "
              f"{len(shard_entries)}/{total} entries")

    # Drop entries already on disk before building the DataLoader so we don't
    # waste worker cycles computing raxels we won't write.
    entries = list(shard_entries)
    if not overwrite:
        kept = []
        n_skipped = 0
        for e in entries:
            stem = entry_stem(e)
            if (out_dir / f"{stem}.pt").exists():
                n_skipped += 1
                continue
            kept.append(e)
        entries = kept
    else:
        n_skipped = 0

    if not entries:
        print(f"[{json_path.name}] nothing to do (skipped={n_skipped}/{total})")
        return 0, n_skipped

    ds = RaxelClipDataset(entries, height=height, width=width, d_scale=d_scale)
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
    for raxels, stems in loader:
        packed, t_lat, h_lat, w_lat = encode_batch_to_latent(
            vae, raxels, out_dtype, raxel_scale=raxel_scale,
        )
        for i, stem in enumerate(stems):
            out_path = out_dir / f"{stem}.pt"
            save_futures.append(save_pool.submit(
                _save_one, out_path, packed[i].clone(),
                t_lat, h_lat, w_lat, fps, raxel_scale, d_scale,
            ))
            n_written += 1
        pbar.update(len(stems))

        # Drop completed futures to keep the queue bounded.
        save_futures = [f for f in save_futures if not f.done()]

    pbar.close()

    # Flush remaining saves.
    for f in save_futures:
        f.result()
    save_pool.shutdown(wait=True)

    # Coverage check : chaque entrée du cam JSON (de CE shard) a son .pt sur disque.
    # On TOLÈRE des fichiers en plus (ex : `<stem>_fliph.pt` produits par
    # jobs/build_aug_dataset.sh ; ils ne sont pas dans le cam JSON de base).
    # Avec sharding on ne vérifie QUE les entrées de ce shard (les autres sont
    # écrites par les processus soeurs, potentiellement pas encore terminés).
    missing = [entry_stem(e) for e in shard_entries
               if not (out_dir / f"{entry_stem(e)}.pt").exists()]
    assert not missing, (
        f"{out_dir}: {len(missing)} .pt manquants sur les {len(shard_entries)} entrées "
        f"du shard {shard_id}/{num_shards} (échantillon: {missing[:3]})"
    )
    return n_written, n_skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "val", "all"], default="all")
    p.add_argument("--json_path", type=Path, default=None,
                   help="Override the cam JSON for a single split. Use with --out_dir.")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Override the output directory. Use with --json_path.")
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--fps", type=float, default=DEFAULT_FPS)
    # NB : doit matcher le VAE utilisé pour précalculer les video latents et pour
    # l'entraînement. preprocess_dataset.py utilise LTXV_2B_0.9.6_DEV, dont le VAE
    # vit dans le repo HF "Lightricks/LTX-Video-0.9.5" (les versions 0.9.5/0.9.6/0.9.7
    # partagent le même VAE — cf. LTX-Video-Trainer/src/ltxv_trainer/model_loader.py).
    # Charger "Lightricks/LTX-Video" (= 0.9.0) au lieu = latents dans un espace
    # latent incompatible avec celui que le modèle voit pendant le training.
    p.add_argument("--model_id", type=str, default="Lightricks/LTX-Video-0.9.5")
    p.add_argument("--vae_dtype", type=str, default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--save_dtype", type=str, default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch_size", type=int, default=4,
                   help="Number of clips per VAE forward. ~8 GB / clip @ 768x448x57 bf16.")
    p.add_argument("--num_workers", type=int, default=4,
                   help="DataLoader workers computing raxels in parallel on CPU.")
    p.add_argument("--save_workers", type=int, default=2,
                   help="ThreadPool size for async torch.save.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--raxel_scale", type=float, default=1.0,
                   help="Divide raxels by this scalar BEFORE vae.encode so origins "
                        "(up to ~50 m on nuScenes) fall in the VAE's [-1, 1] input "
                        "range. The scale is persisted in each .pt for traceability. "
                        "Default 1.0 = no scaling (legacy behaviour).")
    p.add_argument("--d_scale", type=float, default=1.0,
                   help="Multiply the UNIT ray direction by this scalar before the "
                        "raxel = d_scale*d + o sum (see src/raxel.py). Up-weights the "
                        "direction relative to the origin so it survives the lossy d+o "
                        "sum through the VAE. Pair with a larger --raxel_scale so "
                        "o + d_scale*d still lands in [-1, 1] (e.g. d_scale 10 / scale "
                        "60, d_scale 50 / scale 100). Persisted per-.pt. Default 1.0.")
    p.add_argument("--latents_subdir", type=str, default="raxel_latents",
                   help="Sub-directory under <split>/.precomputed/ to write latents "
                        "into. Used only when --split / default paths are active "
                        "(ignored when --json_path / --out_dir are set explicitly).")
    p.add_argument("--shard_id", type=int, default=0,
                   help="This process's shard index in [0, num_shards). Round-robin "
                        # '%%' — argparse runs help strings through %-formatting, so a
                        # bare '%' made `--help` itself raise ValueError.
                        "stripe of the cam JSON (index %% num_shards == shard_id).")
    p.add_argument("--num_shards", type=int, default=1,
                   help="Total number of shards (e.g. one per GPU). Shards write into "
                        "the SAME out_dir concurrently; output is idempotent.")
    args = p.parse_args()
    assert 0 <= args.shard_id < args.num_shards, (
        f"--shard_id {args.shard_id} out of range for --num_shards {args.num_shards}"
    )

    if args.json_path is not None or args.out_dir is not None:
        assert args.json_path is not None and args.out_dir is not None, (
            "pass --json_path and --out_dir together"
        )
        splits = [(args.json_path, args.out_dir)]
    else:
        default_splits = _default_splits(args.latents_subdir)
        if args.split == "all":
            splits = [default_splits["train"], default_splits["val"]]
        else:
            splits = [default_splits[args.split]]

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    vae_dtype = dtype_map[args.vae_dtype]
    out_dtype = dtype_map[args.save_dtype]

    print(f"Loading VAE {args.model_id} subfolder=vae in {args.vae_dtype}...")
    vae = AutoencoderKLLTXVideo.from_pretrained(
        args.model_id, subfolder="vae", torch_dtype=vae_dtype
    ).to(args.device).eval()

    for json_path, out_dir in splits:
        assert json_path.exists(), f"missing input: {json_path}"
        n_w, n_s = process_split(
            Path(json_path), Path(out_dir),
            vae=vae,
            height=args.height,
            width=args.width,
            fps=args.fps,
            out_dtype=out_dtype,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            save_workers=args.save_workers,
            overwrite=args.overwrite,
            raxel_scale=args.raxel_scale,
            d_scale=args.d_scale,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
        )
        print(f"[{json_path.name}] wrote={n_w} skipped={n_s} -> {out_dir} "
              f"(raxel_scale={args.raxel_scale}, d_scale={args.d_scale}, "
              f"shard={args.shard_id}/{args.num_shards})")


if __name__ == "__main__":
    main()
