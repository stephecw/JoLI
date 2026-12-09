#!/usr/bin/env python
"""Compute per-channel latents_mean / latents_std for the *vae_v2* LiDAR VAE.

The precomputed lidar_range_latents_vae_v2/*.pt files store latents that were
ALREADY normalized at precompute time with the *base RGB* stats:
        stored = (z_raw - mu_rgb) / sigma_rgb          (no scaling_factor)
where z_raw = vae_v2.encode(range_image).latent_dist.mean.

So we recover the true raw stats of vae_v2 algebraically (no GPU, no re-encode):
        mu_v2[c]    = mu_rgb[c]    + mean(stored)[c] * sigma_rgb[c]
        sigma_v2[c] = std(stored)[c] * sigma_rgb[c]

and we also report the *deviation diagnostic*: mean/std of the stored latents
themselves (how far the current LiDAR latents sit from N(0,1)).

Stats are pooled over all tokens (T*H*W positions) across all clips, per channel.
"""
import glob
import json
import os
import struct
import sys

import torch

BASE_VAE_ST = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Lightricks--LTX-Video-0.9.5/"
    "snapshots/e58e28c39631af4d1468ee57a853764e11c1d37e/vae/diffusion_pytorch_model.safetensors"
)
TRAIN_DIR = os.path.expanduser(
    "data/nuscenes_clips/train/.precomputed/lidar_range_latents_vae_v2")
VAL_DIR = os.path.expanduser(
    "data/nuscenes_clips/val/.precomputed/lidar_range_latents_vae_v2")
OUT_JSON = os.path.expanduser(
    "joli_pipeline/train_lidar_vae/vae_v2_latent_stats.json")

_ST_DTYPE = {
    "F64": (torch.float64, 8), "F32": (torch.float32, 4), "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
}


def read_safetensors_keys(path, keys):
    """Pull specific tensors from a .safetensors file without any heavy deps."""
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        out = {}
        for k in keys:
            meta = header[k]
            dt, _ = _ST_DTYPE[meta["dtype"]]
            b0, b1 = meta["data_offsets"]
            f.seek(data_start + b0)
            raw = f.read(b1 - b0)
            t = torch.frombuffer(bytearray(raw), dtype=dt).clone().reshape(meta["shape"])
            out[k] = t.to(torch.float64)
    return out


def stream_stats(files, C=128):
    """Streaming per-channel sum / sumsq / count over all tokens, in float64."""
    ssum = torch.zeros(C, dtype=torch.float64)
    ssq = torch.zeros(C, dtype=torch.float64)
    n = 0
    bad = 0
    for i, fp in enumerate(files):
        try:
            z = torch.load(fp, map_location="cpu")["latents"]  # (tokens, 128) bf16
        except Exception as e:
            bad += 1
            if bad <= 5:
                print(f"  [warn] skip {os.path.basename(fp)}: {e}", flush=True)
            continue
        z = z.to(torch.float64)
        if z.ndim != 2 or z.shape[1] != C:
            bad += 1
            continue
        ssum += z.sum(dim=0)
        ssq += (z * z).sum(dim=0)
        n += z.shape[0]
        if (i + 1) % 1000 == 0:
            print(f"  ...{i + 1}/{len(files)} files, {n} tokens", flush=True)
    return ssum, ssq, n, bad


def finalize(ssum, ssq, n):
    mean = ssum / n
    var = ssq / n - mean * mean
    var = var.clamp_min(0.0)
    std = var.sqrt()
    return mean, std


def main():
    print("Reading base-RGB stats from base VAE safetensors...", flush=True)
    base = read_safetensors_keys(BASE_VAE_ST, ["latents_mean", "latents_std"])
    mu_rgb = base["latents_mean"].flatten()
    sig_rgb = base["latents_std"].flatten()
    assert mu_rgb.numel() == 128 and sig_rgb.numel() == 128, (mu_rgb.numel(), sig_rgb.numel())
    print(f"  mu_rgb[:4]  = {mu_rgb[:4].tolist()}")
    print(f"  sig_rgb[:4] = {sig_rgb[:4].tolist()}")

    train_files = sorted(glob.glob(os.path.join(TRAIN_DIR, "*.pt")))
    val_files = sorted(glob.glob(os.path.join(VAL_DIR, "*.pt")))
    print(f"train files: {len(train_files)} | val files: {len(val_files)}", flush=True)

    print("Streaming TRAIN...", flush=True)
    tr = stream_stats(train_files)
    print("Streaming VAL...", flush=True)
    va = stream_stats(val_files)

    results = {}
    for name, (ssum, ssq, n, bad) in {
        "train": tr, "val": va,
        "train+val": tuple(a + b if k < 2 else a + b for k, (a, b) in
                           enumerate(zip(tr[:3], va[:3]))) + (tr[3] + va[3],),
    }.items():
        if n == 0:
            print(f"[{name}] no tokens, skip", flush=True)
            continue
        stored_mean, stored_std = finalize(ssum, ssq, n)
        mu_v2 = mu_rgb + stored_mean * sig_rgb
        sig_v2 = stored_std * sig_rgb
        results[name] = {
            "n_tokens": int(n), "n_bad_files": int(bad),
            "stored_mean": stored_mean.tolist(),
            "stored_std": stored_std.tolist(),
            "mu_v2": mu_v2.tolist(),
            "sigma_v2": sig_v2.tolist(),
        }
        # diagnostics: how far stored latents are from N(0,1)
        abs_mean = stored_mean.abs()
        print(f"\n=== [{name}] {n} tokens, {bad} bad files ===")
        print(f"  stored mean  : |mean| avg={abs_mean.mean():.4f} max={abs_mean.max():.4f} "
              f"(worst ch {int(abs_mean.argmax())})")
        print(f"  stored std   : avg={stored_std.mean():.4f} min={stored_std.min():.4f} "
              f"(ch {int(stored_std.argmin())}) max={stored_std.max():.4f} "
              f"(ch {int(stored_std.argmax())})")
        # channels most off from unit variance
        dev = (stored_std - 1.0).abs()
        topk = torch.topk(dev, 8).indices.tolist()
        print("  worst std channels (|std-1|):")
        for c in topk:
            print(f"    ch {c:3d}: stored_mean={stored_mean[c]:+.3f} stored_std={stored_std[c]:.3f} "
                  f"| mu_v2={mu_v2[c]:+.4f} sigma_v2={sig_v2[c]:.4f} "
                  f"(rgb mu={mu_rgb[c]:+.4f} sig={sig_rgb[c]:.4f})")

    results["_meta"] = {
        "base_vae": "Lightricks/LTX-Video-0.9.5",
        "note": "stored latents = (z_raw - mu_rgb)/sigma_rgb; mu_v2 = mu_rgb + stored_mean*sigma_rgb; "
                "sigma_v2 = stored_std*sigma_rgb. Pooled over T*H*W tokens per channel.",
        "mu_rgb": mu_rgb.tolist(), "sigma_rgb": sig_rgb.tolist(),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
