"""Prepare RGB+LiDAR frame-0 conditioning and a timestamp-selected +0.5 s LiDAR target.

Reuse the original 1000 clip starts and geometry. Only the input scan is VAE-encoded;
no future LiDAR is encoded or supplied to the denoiser. Raw target scans are used
exclusively by the distribution scorer. Generation still denoises 57 frames.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_lagen_eval_set import fingerprint, iter_records
from eval_lagen_mmd_jsd import file_hash, load_selection, write_json
from src.range_image import RING_LUT_PATH, RangeImageConfig, get_ring_lut, load_sweep, sweep_to_range_tensor

PROTOCOL = "rgb_lidar_forecast_h05"


def select_target(row, entry, tolerance_s=0.06):
    timestamps = np.asarray(entry["lidar_timestamps"], dtype=np.int64)
    if len(timestamps) != 57 or len(entry["lidar_filenames"]) != 57:
        raise ValueError(f"{row['stem']}: expected 57 timestamps and filenames")
    if timestamps[0] != row["lidar_timestamp"] or entry["lidar_filenames"][0] != row["lidar_filename"]:
        raise ValueError(f"{row['stem']}: conditioning scan differs from the original selection")
    if np.any(np.diff(timestamps) < 0):
        raise ValueError(f"{row['stem']}: timestamps go backwards")
    # All-val starts near the scene end: the target must be a real sweep, never the repeated tail.
    n_real = row.get("n_real_frames", 57)
    if n_real < 2:
        raise ValueError(f"{row['stem']}: no real frame after t0")
    index = min(range(1, n_real), key=lambda i: abs(int(timestamps[i]) - int(timestamps[0]) - 500_000))
    dt = (int(timestamps[index]) - int(timestamps[0])) / 1e6
    if timestamps[index] <= timestamps[0] or abs(dt - 0.5) > tolerance_s:
        raise ValueError(f"{row['stem']}: no distinct +0.5 s target within {tolerance_s}s")
    return {**row, "evaluation_frame": index, "target_lidar_filename": entry["lidar_filenames"][index],
            "target_lidar_timestamp": int(timestamps[index]), "actual_horizon_s": dt,
            "horizon_error_s": dt - 0.5}


def attach_targets(rows, dataroot):
    """Add raw target tokens in place; every start must have its own target scan."""
    names = {r["target_lidar_filename"] for r in rows}
    if len(names) != len(rows):
        raise ValueError("Duplicate target scans; refusing to change the population silently")
    targets = {d["filename"]: d for d in iter_records(dataroot / "v1.0-trainval/sample_data.json")
               if d["filename"] in names}
    for r in rows:
        target = targets[r["target_lidar_filename"]]
        if target["timestamp"] != r["target_lidar_timestamp"]:
            raise ValueError(f"{r['stem']}: raw metadata timestamp mismatch")
        r["target_lidar_token"] = target["token"]
        r["target_is_keyframe"] = target["is_key_frame"]
        for key in ("lidar_filename", "target_lidar_filename"):
            if not (dataroot / r[key]).is_file():
                raise FileNotFoundError(dataroot / r[key])


def prepare_manifest(source, lidar_json, dataroot, out, count):
    original = load_selection(source, count)
    entries = {f"{e['scene_name']}_clip{e['clip_idx']:03d}": e for e in json.loads(lidar_json.read_text())}
    rows = [select_target(r, entries[r["stem"]]) for r in original["rows"]]
    attach_targets(rows, dataroot)
    manifest = {**original, "schema_version": 2, "protocol_id": PROTOCOL,
                "source_selection_sha256": original["selection_sha256"],
                "lidar_json_sha256": file_hash(lidar_json), "horizon_s": 0.5,
                "tolerance_s": 0.06, "evaluation_frame": "per_clip_timestamp",
                "protocol": "Real CAM_FRONT RGB and one real LiDAR scan at frame 0; joint generation; "
                            "timestamp-nearest LiDAR at +0.5s versus the paired raw validation sweep (60ms tolerance)",
                "rows": rows, "selection_sha256": fingerprint(rows)}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "selection.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Forecast selection changed; use a different output directory")
    write_json(path, manifest)
    (out / "stems.txt").write_text("".join(r["stem"] + "\n" for r in rows))
    write_json(out / "output_indices.json", {r["stem"]: r["evaluation_frame"] for r in rows})
    print(json.dumps({"count": count, "frames": dict(Counter(r["evaluation_frame"] for r in rows)),
                      "target_keyframes": sum(r["target_is_keyframe"] for r in rows),
                      "horizon_min_s": min(r["actual_horizon_s"] for r in rows),
                      "horizon_max_s": max(r["actual_horizon_s"] for r in rows),
                      "selection_sha256": manifest["selection_sha256"]}, indent=2))
    return manifest


def vae_fingerprint(directory):
    paths = sorted(p for p in directory.iterdir() if p.is_file() and
                   (p.suffix in (".json", ".safetensors", ".bin") or "circular" in p.name))
    if not any(p.suffix in (".safetensors", ".bin") for p in paths):
        raise FileNotFoundError(f"No VAE weights in {directory}")
    return fingerprint({p.name: file_hash(p) for p in paths})


def seed_provenance(row, manifest, dataroot, vae_hash):
    return {"stem": row["stem"], "source_frame_indices": [0], "lidar_scale": 1.0,
            "source_lidar_token": row["lidar_token"], "source_lidar_sha256": file_hash(dataroot / row["lidar_filename"]),
            "selection_sha256": manifest["selection_sha256"], "vae_sha256": vae_hash,
            "ring_lut_sha256": file_hash(RING_LUT_PATH)}


def validate_seed(seed, expected):
    if any(seed.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{expected['stem']}: conditioning provenance differs")
    if seed["latents"].shape != (256, 128) or not torch.isfinite(seed["latents"]).all():
        raise ValueError(f"{expected['stem']}: expected finite (256,128) single-frame latent")


def _normalize_latents(z, mean, std):
    """(z - mean) / std — the precompute / training convention (no scaling_factor)."""
    mean = mean.to(z.device, z.dtype).view(1, -1, 1, 1, 1)
    std = std.to(z.device, z.dtype).view(1, -1, 1, 1, 1)
    return (z - mean) / std


def _pack(z):
    """(B, C, F, H, W) -> (B, F*H*W, C)."""
    b, c, f, h, w = z.shape
    z = z.reshape(b, c, f, 1, h, 1, w, 1)
    return z.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7).flatten(1, 3)


@torch.inference_mode()
def _encode_frame0(vae, frame, device, dtype, to_pm1=False):
    """Encode ONE pixel frame (C,H,W) into packed latent-frame-0 tokens (1, H_lat*W_lat, 128).

    ``to_pm1=True`` maps a [0,1] RGB frame to the VAE's [-1,1] input (LiDAR range images are
    already in [-1,1], pass to_pm1=False). Uses the deterministic latent mean + the
    precompute normalisation, so it lands in the SAME latent distribution as training's
    frame-0 conditioning (causal VAE ⇒ frame-0 latent is independent of later frames).
    """
    x = frame.to(device=device, dtype=dtype)
    if to_pm1:
        x = x * 2.0 - 1.0
    x = x.unsqueeze(0).unsqueeze(2)  # (1, C, 1, H, W) = (B, C, T=1, H, W)
    z = vae.encode(x).latent_dist.mean  # (1, 128, 1, H_lat, W_lat)
    z = _normalize_latents(z, vae.latents_mean, vae.latents_std)
    return _pack(z).to(dtype)  # (1, H_lat*W_lat, 128)


def encode_seeds(manifest, dataroot, directory, vae_dir):
    vae_hash = vae_fingerprint(vae_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pending = []
    for row in manifest["rows"]:
        expected = seed_provenance(row, manifest, dataroot, vae_hash)
        path = directory / f"{row['stem']}.pt"
        if path.exists():
            validate_seed(torch.load(path, map_location="cpu", weights_only=True), expected)
        else:
            pending.append((row, expected, path))
    print(f"[conditioning] {len(pending)}/{manifest['count']} input scans to encode", flush=True)
    if not pending:
        return
    from diffusers import AutoencoderKLLTXVideo
    from src.ltx_circular_conv import maybe_patch_vae_circular_from_marker
    device, dtype = torch.device("cuda"), torch.bfloat16
    vae = AutoencoderKLLTXVideo.from_pretrained(str(vae_dir), torch_dtype=dtype).to(device).eval()
    maybe_patch_vae_circular_from_marker(vae, str(vae_dir))
    # One image at a time; no future scan enters the causal VAE.
    row_of_ring, _ = get_ring_lut()
    for i, (row, expected, path) in enumerate(pending):
        frame = sweep_to_range_tensor(load_sweep(dataroot / row["lidar_filename"]), row_of_ring, RangeImageConfig())
        latent = _encode_frame0(vae, frame, device, dtype, to_pm1=False)[0].cpu().contiguous()
        seed = {**expected, "latents": latent}
        validate_seed(seed, expected)
        temp = path.with_suffix(".pt.tmp")
        torch.save(seed, temp)
        temp.replace(path)
        if i % 100 == 0 or i + 1 == len(pending):
            print(f"[conditioning] {i+1}/{len(pending)}", flush=True)


def generation_record(manifest, val, dataroot, seed_dir, vae_dir, run, generated, cfg_drop_cross_attn=True):
    original = load_selection(val / "selection.json", manifest["count"])
    if original["selection_sha256"] != manifest["source_selection_sha256"]:
        raise ValueError("Original RGB-only selection changed")
    if file_hash(val / "nuscenes_clips_val_lidar.json") != manifest["lidar_json_sha256"]:
        raise ValueError("LiDAR timestamps/geometry changed")
    vae_hash = vae_fingerprint(vae_dir)
    seeds = {}
    for row in manifest["rows"]:
        for folder in ("conditions", "latents", "lidar_grid", "ray_geom_rgb", "ray_geom_lidar", "raxel_latents_s50"):
            if not (val / ".precomputed" / folder / f"{row['stem']}.pt").is_file():
                raise FileNotFoundError(f"Missing {folder}/{row['stem']}.pt; run the original LaGen preparation")
        path = seed_dir / f"{row['stem']}.pt"
        validate_seed(torch.load(path, map_location="cpu", weights_only=True), seed_provenance(row, manifest, dataroot, vae_hash))
        seeds[row["stem"]] = file_hash(path)
    checkpoints = {}
    for name in ("lora_weights_step_30000.safetensors", "dual_branch_modules_step_30000.safetensors"):
        path = run / "checkpoints" / name
        checkpoints[name] = file_hash(path)
    record = {"selection_sha256": manifest["selection_sha256"], "source_selection_sha256": manifest["source_selection_sha256"],
              "mode": "joint", "step": 30000, "guidance_scale": 1.5, "num_inference_steps": 50,
              "seed": 42, "noise_seed_mode": "shared", "num_conditioning_latent_frames": 1,
              "num_cond_lidar_latent_frames": 1, "cfg_drop_cross_attn": cfg_drop_cross_attn, "fps": 12,
              "lidar_frame_indices": {r["stem"]: [r["evaluation_frame"]] for r in manifest["rows"]},
              "decode_rgb": False, "negative_prompt": "worst quality, inconsistent motion, blurry, jittery, distorted",
              "lidar_vae_dir": str(vae_dir.resolve()), "vae_sha256": vae_hash,
              "checkpoints_sha256": checkpoints, "conditioning_sha256": fingerprint(seeds),
              "dataset_root": str(val.resolve()), "protocol": manifest["protocol"]}
    generated.mkdir(parents=True, exist_ok=True)
    path = generated / "lagen_generation.json"
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("Existing generation belongs to another protocol, seed or checkpoint")
    elif any(generated.glob("*_lidar.pt")):
        raise ValueError("Refusing unrecorded existing generations")
    write_json(path, record)
    print(f"[preflight] {manifest['count']} single-frame seeds validated; {generated}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["prepare", "precompute", "record"], required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes"))
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--seed-dir", type=Path)
    p.add_argument("--vae-dir", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--generated-dir", type=Path)
    p.add_argument("--no-cfg-drop-cross-attn", action="store_true",
                   help="Record text-only CFG (uncond keeps the RGB->LiDAR cross-attn).")
    args = p.parse_args()
    if args.phase == "prepare":
        prepare_manifest(args.val / "selection.json", args.val / "nuscenes_clips_val_lidar.json",
                         args.dataroot, args.output_dir, args.count)
        return
    manifest = load_selection(args.output_dir / "selection.json", args.count)
    indices = json.loads((args.output_dir / "output_indices.json").read_text())
    if indices != {r["stem"]: r["evaluation_frame"] for r in manifest["rows"]}:
        p.error("Output indices differ from the forecast manifest")
    if (args.output_dir / "stems.txt").read_text().splitlines() != [r["stem"] for r in manifest["rows"]]:
        p.error("Stems differ from the forecast manifest")
    if manifest.get("protocol_id") != PROTOCOL:
        p.error("Expected the RGB+LiDAR half-second forecast manifest")
    if args.seed_dir is None or args.vae_dir is None:
        p.error("--seed-dir and --vae-dir are required")
    if args.phase == "precompute":
        encode_seeds(manifest, args.dataroot, args.seed_dir, args.vae_dir)
    else:
        if args.run_dir is None or args.generated_dir is None:
            p.error("--run-dir and --generated-dir are required")
        generation_record(manifest, args.val, args.dataroot, args.seed_dir, args.vae_dir, args.run_dir, args.generated_dir,
                          cfg_drop_cross_attn=not args.no_cfg_drop_cross_attn)


if __name__ == "__main__":
    main()
