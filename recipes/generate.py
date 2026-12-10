"""Generate one JoLI clip from personal images, a driving trajectory and a caption."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "joli_pipeline"
SCRIPTS = PIPE / "scripts"
CAMERAS = ("front", "left", "backleft", "back", "backright", "right")
STEM = "custom_clip000"


def trajectory(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["x_m", "y_m", "yaw_deg"]:
            raise ValueError("Expected the CSV header x_m,y_m,yaw_deg")
        rows = np.array([[float(r[k]) for k in reader.fieldnames] for r in reader])
    if rows.shape != (57, 3) or not np.isfinite(rows).all():
        raise ValueError("Expected 57 finite poses at 12 Hz")
    yaw = np.deg2rad(rows[:, 2])
    poses = np.tile(np.eye(4), (57, 1, 1))
    poses[:, 0, 0] = poses[:, 1, 1] = np.cos(yaw)
    poses[:, 1, 0] = np.sin(yaw)
    poses[:, 0, 1] = -np.sin(yaw)
    poses[:, :2, 3] = rows[:, :2]
    return (np.linalg.inv(poses[0]) @ poses).tolist()


def transform(value):
    m = np.asarray(value, dtype=float)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1])
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1, atol=1e-4)):
        raise ValueError("Expected a rigid sensor-to-ego transform")
    return m.tolist()


def write_inputs(args, val):
    poses = trajectory(args.trajectory)
    default_rig = "physicalai_rig.json" if args.model == "pai" else "example_rig.json"
    rig = json.loads((args.rig or PIPE / "data" / default_rig).read_text())
    base = dict(scene_name="custom", clip_idx=0, num_frames=57, T_ego0_ego=poses)
    lidar = dict(base, T_ego_lidar=transform(rig["T_ego_lidar"]))
    cameras, videos = [], []
    names = CAMERAS if args.model == "mv" else ("front",)
    for name, image in zip(names, args.image, strict=True):
        cal = rig["cameras"][name]
        k = np.asarray(cal["cam_intrinsics"], dtype=float)
        hw = np.asarray(cal["src_hw"], dtype=float)
        if (hw.shape != (2,) or not np.isfinite(hw).all() or min(hw) <= 0
                or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1])):
            raise ValueError(f"Invalid intrinsics or calibration resolution for {name}")
        cam = dict(base, src_hw=hw.tolist(), cam_intrinsics=k.tolist(), T_ego_cam=transform(cal["T_ego_cam"]))
        if args.model == "mv":
            cam["cam_short"] = name
        cameras.append(cam)
        stem = f"{STEM}_{name}" if args.model == "mv" else STEM
        video = stem + ".mp4"
        # The causal VAE uses the observed first frame. The repeated tail supplies its normal input shape.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-loop", "1", "-framerate", "12",
                        "-i", str(image), "-frames:v", "57", "-vf", "scale=768:448,setsar=1",
                        "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-q:v", "1", str(val / video)], check=True)
        videos.append(dict(media_path=video, caption=args.prompt))
    for filename, rows in [("dataset.json", videos), ("nuscenes_clips_val_cam.json", cameras),
                           ("nuscenes_clips_val_lidar.json", [lidar])]:
        (val / filename).write_text(json.dumps(rows, allow_nan=False))


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def generate(args, work):
    val = work / "val"
    val.mkdir()
    write_inputs(args, val)
    pre = val / ".precomputed"
    wan = args.model == "wan"
    if wan:
        for kind in ("video", "raxel"):
            run(SCRIPTS / "precompute_wan_inputs.py", "--what", kind, "--split", "val", "--clips_root", work,
                "--height", 448, "--width", 768, "--wan_ckpt", args.wan_base, "--num_workers", 0)
        run(SCRIPTS / "precompute_wan_conditions.py", "--split", "val", "--clips_root", work,
            "--wan_ckpt", args.wan_base, "--special")
    else:
        import torch
        trainer = ROOT / "LTX-Video-Trainer"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(trainer), env.get("PYTHONPATH"))))
        subprocess.run([sys.executable, str(trainer / "scripts/preprocess_dataset.py"), str(val / "dataset.json"),
                        "--resolution-buckets", "768x448x57", "--model-source", "LTXV_2B_0.9.6_DEV",
                        "--batch-size", "1"], env=env, check=True)
        run(SCRIPTS / "precompute_raxel_latents.py", "--json_path", val / "nuscenes_clips_val_cam.json",
            "--out_dir", pre / "raxel_latents_s50", "--raxel_scale", 50, "--batch_size", 1, "--num_workers", 0)
        stub = pre / "lidar_range_latents_vae_v2"
        stub.mkdir()
        torch.save(dict(num_frames=8, height=8, width=32, lidar_scale=1.), stub / (STEM + ".pt"))
    geometry = []
    if wan:
        geometry = ["--rgb_grid", 15, 28, 48, "--lidar_grid", 15, 4, 64,
                    "--rgb_out_subdir", "ray_geom_rgb_wan_768x448", "--lidar_out_subdir", "ray_geom_lidar_wan"]
    if args.model == "pai":
        geometry += ["--ring_lut", PIPE / "src/physicalai_lidar_ring_lut.npz"]
    elif args.model == "ltx":
        geometry += ["--ring_lut", PIPE / "src/nuscenes_lidar_ring_lut_legacy.npz"]
    run(SCRIPTS / "precompute_ray_geom.py", "--splits", "val", "--clips_dir", work, *geometry)
    out = work / "generated"
    cmd = ["bash", ROOT / "recipes" / ("generate_wan.sh" if wan else "generate_ltx.sh"),
           val, args.lora, args.dual, args.lidar_vae, out]
    if wan:
        cmd.append(args.wan_base)
    if args.model == "mv":
        cmd += ["--num_cameras", "6", "--rgb_inter_cam_time_radius", "1"]
    if args.model == "pai" and args.rig is not None:
        cmd += ["--sensor_geometry", "nuscenes"]
    subprocess.run(list(map(str, cmd + ["--no_psnr_ssim", "--seed", args.seed])), check=True)
    views = [f"{STEM}_{c}" for c in CAMERAS] if args.model == "mv" else [STEM]
    for filename in [s + "_generated.mp4" for s in views] + [STEM + "_lidar.pt"]:
        if not (out / filename).is_file() or not (out / filename).stat().st_size:
            raise RuntimeError(f"Missing generated output {filename}")
    out.rename(args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["ltx", "pai", "wan", "mv"], required=True)
    p.add_argument("--image", type=Path, nargs="+", required=True, help="MV order: " + ", ".join(CAMERAS))
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--rig", type=Path, help="Override the model’s bundled camera and LiDAR mounting calibration")
    for option in ("lora", "dual", "lidar-vae", "output"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--wan-base", type=Path)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if len(a.image) != (6 if a.model == "mv" else 1):
        p.error("MV needs six synchronized images in the listed order. Other models need one front image.")
    if not a.prompt.strip() or (a.model == "wan" and not a.wan_base):
        p.error("Supply a nonempty prompt and, for Wan, --wan-base")
    if a.output.exists():
        p.error("Choose a new output directory")
    inputs = [*a.image, a.trajectory, a.lora, a.dual]
    if a.rig is not None:
        inputs.append(a.rig)
    for path in inputs:
        if not path.is_file():
            p.error(f"Missing input file {path}")
    if not a.lidar_vae.is_dir() or (a.model == "wan" and not a.wan_base.is_dir()):
        p.error("Missing model directory")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        generate(a, Path(tmp).resolve())


if __name__ == "__main__":
    main()
