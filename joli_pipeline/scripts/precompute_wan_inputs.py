"""Wan2.1 VAE latents of the nuScenes clips: RGB video, raxels or LiDAR range images (``--what``).

The Wan counterpart of ``LTX-Video-Trainer/scripts/preprocess_dataset.py`` (RGB latents) and of
``precompute_raxel_latents.py`` (raxels), for the Wan dual-branch run. Everything that defines the
pixels is kept identical to the LTX precompute so that only the backbone changes:

* **video**: frames read with decord, the first 57 kept, ``/255``, then LTX's ``_resize_and_crop``
  replayed call for call (torchvision bicubic resize of the short side to H, centre crop to W:
  1600x900 -> 796x448 -> 768x448, or 398x224 -> 384x224), clamp + ``Normalize(0.5, 0.5)`` -> [-1, 1].
* **raxel**: ``compute_raxel_for_entry`` at H x W with the same crop-blind intrinsics scaling as the
  reference raxels (a known 3.5 % fx gap, kept on purpose for comparability), divided by
  ``--raxel_scale`` (50) before the encode.
* **lidar**: the precomputed native range images ``.precomputed/lidar_range_images/<stem>.pt``
  ``(57, 3, 32, 1024)``, nearest-upsampled to ``--height`` (64) rows, encoded with the FINE-TUNED Wan
  LiDAR VAE (``--vae_dir``, its circular padding re-applied from the marker); ``lidar_scale`` 1.
  Default out ``lidar_range_latents_wan``; grid 15 x 4 x 64 = 3 840 tokens at 64 x 1024.

Encode: Wan2.1 VAE (official weights, fp32 by default), posterior MEAN, Wan's per-channel
normalisation, packed into ``(L, 64)`` tokens ``(p_h, p_w, C)`` on the ``(T_lat, H/16, W/16)`` grid
(``src.wan_utils``). Saved per clip as ``{latents (L,64) bf16, num_frames, height, width}`` with the
TOKEN grid in ``num_frames/height/width`` (what the strategy and the dual forward read), plus
``fps``, ``pixel_hw``, ``vae`` (and ``raxel_scale``/``d_scale`` for raxels).

Output dirs (defaults): ``.precomputed/latents_wan_<W>x<H>`` and ``.precomputed/raxel_latents_wan_s50_<W>x<H>``.
Sharding: ``--shard_id/--num_shards`` (round robin); ``--skip_existing`` resumes. ``--batch_size`` clips per
VAE call (the encode is per-sample: same latents as one by one, up to cuDNN algorithm noise), a CUDA OOM
halves the batch and retries; ``--num_workers`` DataLoader processes decode the next clips meanwhile (video:
uint8 frames only, the float conversion + resize + crop run on the GPU, same torchvision ops).
Example (one GPU):

    python scripts/precompute_wan_inputs.py --what video --split train --height 224 --width 384 --batch_size 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))  # raxel.py falls back to `import plucker`
from src.wan_utils import load_wan_vae, pack_wan_latents, wan_encode, wan_token_grid  # noqa: E402

NUSCENES_CLIPS = Path("data/nuscenes_clips")
NUM_FRAMES, FPS = 57, 12.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_prefix", default="nuscenes")
    p.add_argument("--what", choices=["video", "raxel", "lidar"], required=True)
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--clips_root", default=str(NUSCENES_CLIPS))
    p.add_argument("--out_subdir", default=None, help="default latents_wan_<W>x<H> / raxel_latents_wan_s50_<W>x<H>")
    p.add_argument("--raxel_scale", type=float, default=50.0)
    p.add_argument("--d_scale", type=float, default=1.0)
    p.add_argument("--vae_dtype", choices=["float32", "bfloat16"], default="float32")
    p.add_argument("--wan_ckpt", default=None, help="official Wan2.1-T2V-1.3B folder (default: vid_gen/ckpts/...)")
    p.add_argument("--vae_dir", default=None, help="--what lidar: the fine-tuned Wan LiDAR VAE (save_pretrained dir)")
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="only the first N clips of this shard (smoke)")
    p.add_argument("--batch_size", type=int, default=1, help="clips per VAE encode (halved on CUDA OOM)")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader processes loading the clips")
    return p.parse_args()


# ------------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------------

def video_entries(split_dir: Path) -> list[tuple[str, Path]]:
    """(stem, mp4) from ``dataset.json``, stem = media_path without suffix (as the LTX precompute)."""
    rows = json.loads((split_dir / "dataset.json").read_text())
    out = []
    for r in rows:
        rel = Path(r["media_path"])
        if rel.stem.endswith("_fliph"):
            continue  # legacy flip augmentation, ignored by the datasets
        out.append((str(rel.with_suffix("")), split_dir / rel))
    return out


def read_video_frames(path: Path) -> torch.Tensor:
    """The first 57 decoded frames, ``(57, h, w, 3)`` uint8 (decord, as ``MediaDataset``)."""
    import decord  # imported late: after torch (process_videos.py does the same)

    vr = decord.VideoReader(uri=path.as_posix())
    frames = vr.get_batch(list(range(len(vr))))
    if isinstance(frames, decord.ndarray.NDArray):
        frames = torch.from_numpy(frames.asnumpy())
    assert frames.shape[0] >= NUM_FRAMES, f"{path}: {frames.shape[0]} frames < {NUM_FRAMES}"
    return frames[:NUM_FRAMES].contiguous()


def frames_to_pixels(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """uint8 ``(F, h, w, 3)`` -> ``(3, F, H, W)`` in [-1, 1]: LTX ``_preprocess_video`` + ``_resize_and_crop``.

    Runs on the device of ``frames``: the precompute does it on the GPU (the float conversion and the
    bicubic resize cost ~6 s/clip on one CPU core), same torchvision ops, same result up to float noise."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import crop, resize

    arr = frames.float() / 255.0
    arr = arr.permute(0, 3, 1, 2).contiguous()  # (F, C, h, w)
    if arr.shape[3] / arr.shape[2] > width / height:
        arr = resize(arr, size=[height, int(arr.shape[3] * height / arr.shape[2])],
                     interpolation=InterpolationMode.BICUBIC)
    else:
        arr = resize(arr, size=[int(arr.shape[2] * width / arr.shape[3]), width],
                     interpolation=InterpolationMode.BICUBIC)
    top, left = (arr.shape[2] - height) // 2, (arr.shape[3] - width) // 2
    arr = crop(arr, top=top, left=left, height=height, width=width)
    arr = (arr.clamp_(0, 1) - 0.5) / 0.5
    return arr.permute(1, 0, 2, 3)  # (3, F, H, W)


def load_video(path: Path, height: int, width: int) -> torch.Tensor:
    """(1, 3, 57, H, W) in [-1, 1], on the CPU."""
    return frames_to_pixels(read_video_frames(path), height, width).unsqueeze(0)


def raxel_entries(split_dir: Path, split: str, prefix: str = "nuscenes") -> list[tuple[str, dict]]:
    from src.plucker import entry_stem

    entries = json.loads((split_dir / f"{prefix}_clips_{split}_cam.json").read_text())
    return [(entry_stem(e), e) for e in entries]


def lidar_entries(split_dir: Path, split: str, prefix: str = "nuscenes") -> list[tuple[str, Path]]:
    from src.plucker import entry_stem

    entries = json.loads((split_dir / f"{prefix}_clips_{split}_lidar.json").read_text())
    ri = split_dir / ".precomputed" / "lidar_range_images"
    return [(entry_stem(e), ri / f"{entry_stem(e)}.pt") for e in entries]


def load_lidar(path: Path, height: int, width: int) -> torch.Tensor:
    from src.range_image import RangeImageConfig, upsample_range_image

    native = torch.load(path, map_location="cpu", weights_only=True)["range_image"]  # (T, 3, 32, W)
    assert native.shape[0] >= NUM_FRAMES and native.shape[-1] == width, (path, tuple(native.shape))
    up = upsample_range_image(native[:NUM_FRAMES].float(), RangeImageConfig(H_up=height, W=width))
    return up.permute(1, 0, 2, 3).unsqueeze(0)  # (1, 3, T, H, W), already ~[-1, 1]


def load_raxel(entry: dict, height: int, width: int, raxel_scale: float, d_scale: float) -> torch.Tensor:
    from src.raxel import compute_raxel_for_entry

    r = compute_raxel_for_entry(entry, height=height, width=width, dtype=torch.float32, d_scale=d_scale)
    assert r.shape[0] == NUM_FRAMES, f"raxel has {r.shape[0]} frames"
    return (r / raxel_scale).permute(1, 0, 2, 3).unsqueeze(0)  # (1, 3, T, H, W)


class _ClipSet(torch.utils.data.Dataset):
    """Loads one clip's pixels ``(3, T, H, W)`` (CPU work, run in the DataLoader workers)."""

    def __init__(self, items, args):
        self.items, self.a = items, args

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        stem, src = self.items[i]
        a = self.a
        if a.what == "video":
            return stem, read_video_frames(src)  # uint8; resized on the GPU (_to_pixels)
        if a.what == "raxel":
            x = load_raxel(src, a.height, a.width, a.raxel_scale, a.d_scale)
        else:
            x = load_lidar(src, a.height, a.width)
        return stem, x[0]


def _batches(loader, size: int):
    """(stem, x) items -> ([stems], [xs]) groups of ``size`` (the last one shorter)."""
    stems, xs = [], []
    for stem, x in loader:
        stems.append(stem)
        xs.append(x)
        if len(xs) == size:
            yield stems, xs
            stems, xs = [], []
    if xs:
        yield stems, xs


def _to_pixels(xs: list[torch.Tensor], args, dev) -> torch.Tensor:
    """Loader output -> ``(B, 3, T, H, W)`` on ``dev`` (video: uint8 frames resized there, clip by clip)."""
    if args.what == "video":
        return torch.stack([frames_to_pixels(f.to(dev, non_blocking=True), args.height, args.width) for f in xs])
    return torch.stack(xs).to(dev, non_blocking=True)


def _encode_batch(vae, xs: list[torch.Tensor], args, dev) -> torch.Tensor:
    """``wan_encode`` of a batch; on CUDA OOM, the two halves separately (``_encode`` resets its cache)."""
    try:
        with torch.inference_mode():
            return wan_encode(vae, _to_pixels(xs, args, dev))
    except torch.cuda.OutOfMemoryError:
        if len(xs) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(xs) // 2
        print(f"[wan] CUDA OOM at batch {len(xs)} -> {h} + {len(xs) - h}", flush=True)
        return torch.cat([_encode_batch(vae, xs[:h], args, dev), _encode_batch(vae, xs[h:], args, dev)])


# ------------------------------------------------------------------------------------------------

def main():
    args = parse_args()
    split_dir = Path(args.clips_root) / args.split
    tag = f"{args.width}x{args.height}"
    sub = args.out_subdir or {"video": f"latents_wan_{tag}", "raxel": f"raxel_latents_wan_s{int(args.raxel_scale)}_{tag}",
                              "lidar": "lidar_range_latents_wan"}[args.what]
    if args.what == "lidar":
        assert args.vae_dir, "--what lidar needs --vae_dir (the fine-tuned Wan LiDAR VAE)"
    out_dir = split_dir / ".precomputed" / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = wan_token_grid(NUM_FRAMES, args.height, args.width)

    items = {"video": lambda: video_entries(split_dir), "raxel": lambda: raxel_entries(split_dir, args.split, args.dataset_prefix),
             "lidar": lambda: lidar_entries(split_dir, args.split, args.dataset_prefix)}[args.what]()
    items = items[args.shard_id::args.num_shards]
    if args.limit:
        items = items[: args.limit]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = load_wan_vae(args.vae_dir if args.what == "lidar" else None, ckpt_dir=args.wan_ckpt,
                       dtype=getattr(torch, args.vae_dtype), device=dev)
    if args.what == "lidar":
        assert getattr(vae, "_circular_width", False), f"{args.vae_dir}: no circular_width marker"
    print(f"[wan-{args.what}] {args.split} {tag}: {len(items)} clips (shard {args.shard_id}/{args.num_shards}) "
          f"-> {out_dir}, token grid {grid}, VAE {args.vae_dtype} on {dev}", flush=True)

    todo = [it for it in items if not (args.skip_existing and (out_dir / f"{it[0]}.pt").exists())]
    skipped = len(items) - len(todo)
    # clip by clip from the workers (prefetch = 2 clips per worker, ~250 MB each for a video), grouped
    # into encode batches here
    loader = torch.utils.data.DataLoader(
        _ClipSet(todo, args), batch_size=None, num_workers=args.num_workers, pin_memory=dev.type == "cuda",
        prefetch_factor=2 if args.num_workers else None)
    print(f"[wan-{args.what}] {len(todo)} to encode ({skipped} already present), batch {args.batch_size}, "
          f"{args.num_workers} loader workers", flush=True)

    t0, done, last = time.time(), 0, 0
    for stems, xs in _batches(loader, args.batch_size):
        z = _encode_batch(vae, xs, args, dev)  # (B, 16, T_lat, H/8, W/8), fp32
        assert tuple(z.shape[2:]) == (grid[0], 2 * grid[1], 2 * grid[2]), (tuple(z.shape), grid)
        for stem, tokens in zip(stems, pack_wan_latents(z)):
            assert torch.isfinite(tokens).all(), f"{stem}: non-finite latents"
            rec = {"latents": tokens.to(torch.bfloat16).cpu().contiguous(), "num_frames": grid[0],
                   "height": grid[1], "width": grid[2], "fps": FPS, "pixel_hw": [args.height, args.width],
                   "vae": "wan2.1"}
            if args.what == "raxel":
                rec.update(raxel_scale=float(args.raxel_scale), d_scale=float(args.d_scale))
            if args.what == "lidar":
                rec.update(lidar_scale=1.0, vae_dir=str(args.vae_dir))
            out = out_dir / f"{stem}.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".pt.tmp")
            torch.save(rec, tmp)
            tmp.replace(out)
        done += len(stems)
        if done - last >= 50 or done == len(todo):
            last = done
            el = time.time() - t0
            mem = f", peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB" if dev.type == "cuda" else ""
            print(f"[wan-{args.what}] {done + skipped}/{len(items)} ({skipped} skipped) "
                  f"{el / max(done, 1):.2f} s/clip{mem}", flush=True)

    missing = [s for s, _ in items if not (out_dir / f"{s}.pt").exists()]
    assert not missing, f"{len(missing)} clips of this shard have no output, e.g. {missing[:3]}"
    print(f"[wan-{args.what}] shard complete: {len(items)} clips present in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
