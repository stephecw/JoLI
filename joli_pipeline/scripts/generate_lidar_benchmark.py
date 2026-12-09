"""Generate native-duration JoLI clips on a frozen nuScenes LiDAR selection."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from eval_lagen_mmd_jsd import file_hash, load_selection, write_json

SCRIPTS = Path(__file__).resolve().parent
CAMERAS = ("front", "left", "backleft", "back", "backright", "right")


def slice_payload(payload, temporal, fallback=None):
    """Prefix in native (time,height,width) token order; never rescale time."""
    import torch
    out = dict(payload)
    shape = payload if all(k in payload for k in ('num_frames', 'height', 'width')) else fallback
    if shape is None:
        raise ValueError('Missing latent grid metadata')
    old_t, h, w = (int(shape[k]) for k in ('num_frames', 'height', 'width'))
    if not 1 <= temporal <= old_t:
        raise ValueError((temporal, old_t))
    for key in ('latents', 'rays'):
        if key not in out:
            continue
        x = out[key]
        if x.ndim != 2 or x.shape[0] != old_t*h*w:
            raise ValueError(f'{key}: grid {(old_t,h,w)} vs {tuple(x.shape)}')
        out[key] = x[:temporal*h*w].clone().contiguous()
        if not torch.isfinite(out[key]).all():
            raise ValueError('Non-finite input cache')
    out.update(num_frames=temporal, height=h, width=w)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx", "wan", "mv"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True, help="Prepared dataset for these keyframe starts")
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--dual", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wan-base", type=Path)
    parser.add_argument("--lidar0", type=Path, help="Initial single-scan latent directory for conditioned MV")
    parser.add_argument("--lidar-cache", default="lidar_range_latents_vae_v2")
    parser.add_argument("--batch-clips", default=16, type=int, help="Number of clips per temporary cache")
    args = parser.parse_args()
    if args.batch_clips < 1:
        parser.error("--batch-clips must be positive")
    m = load_selection(args.manifest, json.loads(args.manifest.read_text())["count"])
    short = m["count"] == 5000
    frames = {"ltx": 33, "wan": 37, "mv": 9}[args.model] if short else 57
    if short:
        horizon = 0.5 if args.model == "mv" else 2.5
        for row in m["rows"]:
            t = (row["target_lidar_timestamp"] - row["lidar_timestamp"]) / 1e6
            if abs(t - horizon) > 0.11 or not 0 <= row["evaluation_frame"] < frames:
                parser.error(f"Manifest does not match the {args.model} horizon")
    if args.lidar0 and args.model != "mv":
        parser.error("The initial-LiDAR protocol uses JoLI-MV")
    if args.model == "wan" and not args.wan_base:
        parser.error("--wan-base is required for Wan")
    pre = args.val / ".precomputed"
    wan = args.model == "wan"
    folders = (["latents_wan_768x448", "raxel_latents_wan_s50_768x448", "ray_geom_rgb_wan_768x448",
                "ray_geom_lidar_wan"] if wan else ["latents", "raxel_latents_s50", "ray_geom_rgb",
                                                   "ray_geom_lidar", args.lidar_cache])
    text = "conditions_umt5" if wan else "conditions"
    stems = [r["stem"] for r in m["rows"]]
    args.output.mkdir(parents=True, exist_ok=True)
    record = dict(model=args.model, selection_sha256=m["selection_sha256"], mode="joint",
                  num_conditioning_latent_frames=1, num_cond_lidar_latent_frames=int(bool(args.lidar0)),
                  num_frames=frames, lidar_frame_indices=list(range(frames)), seed=42, guidance_scale=1.5,
                  cfg_drop_cross_attn=True, cfg_no_first_frame=True, num_inference_steps=50,
                  lora_sha256=file_hash(args.lora), dual_sha256=file_hash(args.dual),
                  vae=str(args.vae.resolve()), val=str(args.val.resolve()))
    receipt = args.output / "lagen_generation.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        # Earlier releases hard-coded these settings without writing them to the receipt.
        previous.setdefault("cfg_drop_cross_attn", True)
        previous.setdefault("cfg_no_first_frame", True)
        previous.setdefault("num_inference_steps", 50)
        if previous != record:
            raise ValueError(f"Different generation protocol in {args.output}")
    elif any(args.output.glob("*_lidar.pt")):
        raise ValueError(f"Outputs without a generation record in {args.output}")
    else:
        write_json(receipt, record)
    for begin in range(0, len(stems), args.batch_clips):
        batch = [s for s in stems[begin:begin + args.batch_clips] if not (args.output / (s+"_lidar.pt")).is_file()]
        if not batch:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) if short else pre
            if short:
                temporal = (frames - 1) // (4 if wan else 8) + 1
                for folder in folders:
                    (inputs / folder).mkdir()
                    for stem in batch:
                        keys = [stem + "_" + c for c in CAMERAS] if args.model == "mv" and folder in folders[:3] else [stem]
                        for key in keys:
                            filename = key + ".pt"
                            payload = torch.load(pre/folder/filename, map_location="cpu", weights_only=True)
                            fallback = None
                            if "raxel" in folder and not all(k in payload for k in ("num_frames", "height", "width")):
                                fallback = torch.load(pre/folders[0]/filename, map_location="cpu", weights_only=True)
                            torch.save(slice_payload(payload, temporal, fallback), inputs/folder/filename)
                (inputs/text).symlink_to((pre/text).resolve(), target_is_directory=True)
            command = [sys.executable, SCRIPTS / ("generate_val_dual_wan.py" if wan else "generate_val_dual.py"),
                       "--lora_path", args.lora, "--dual_modules_path", args.dual, "--lidar_vae_dir", args.vae,
                       "--guidance_scale", "1.5", "--cfg_drop_cross_attn", "--cfg_no_first_frame",
                       "--seed", "42", "--num_inference_steps", "50", "--no_rgb_output", "--no_psnr_ssim",
                       "--stems", *batch]
            if wan:
                command += ["--wan_ckpt", args.wan_base, "--precomputed", inputs, "--out_dir", args.output,
                            "--negative_embeds", pre/"conditions_umt5_special/negative.pt"]
            else:
                command += ["--mode", "joint", "--sensor_geometry", "native", "--dataset_json", args.val/"dataset.json",
                            "--latents_dir", inputs/folders[0], "--raxel_latents_dir", inputs/folders[1],
                            "--ray_geom_rgb_dir", inputs/folders[2], "--ray_geom_lidar_dir", inputs/folders[3],
                            "--lidar_latents_dir", inputs/folders[4], "--conditions_dir", inputs/text,
                            "--output_dir", args.output]
                if args.model == "mv":
                    command += ["--num_cameras", "6", "--rgb_inter_cam_time_radius", "1"]
                if args.lidar0:
                    command += ["--lidar_conditioning_dir", args.lidar0]
            subprocess.run(list(map(str, command)), check=True)
            missing = [s for s in batch if not (args.output / (s+"_lidar.pt")).is_file()]
            if missing:
                raise RuntimeError(f"Missing generated LiDAR clips: {missing}")


if __name__ == "__main__":
    main()
