"""Reproduce the five driving commands on the frozen nuScenes and Waymo turning sets."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "joli_pipeline"
SCRIPTS = PIPE / "scripts"
COMMANDS = ("gt", "speed_x0.5", "speed_x1.5", "yaw_rate_x0.5", "yaw_rate_x1.5")


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False) + "\n")


def key(row):
    return f"{row['scene_name']}_clip{row['clip_idx']:03d}"


def link(src, dst):
    src = src.resolve(strict=True)
    if dst.is_symlink() and dst.resolve() == src:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)


def python(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def waymo_sources(data, dest, records):
    sys.path.insert(0, str(SCRIPTS))
    from build_waymo_clips import build_segment_clips

    for segment in read(data / "source_windows.json"):
        build_segment_clips((segment, records, dest))
    write(dest / "val/dataset.json", [
        {"media_path": r["source_stem"] + ".mp4", "caption": r["caption"]}
        for r in read(data / "selection.json")])


def prepare(a, data, mapping, val):
    import torch

    # Keep one working directory per model and population. Clips share the observed
    # image and caption across commands, but have their own target sensor poses.
    source = a.source_val / ".precomputed"
    pre = val / ".precomputed"
    captions = {r["source_stem"]: r["caption"] for r in read(data / "selection.json")}
    write(val / "dataset.json", [{"media_path": r["stem"] + ".mp4",
                                 "caption": captions[r["source_stem"]]} for r in mapping])
    geometry = {}
    for kind, suffix in (("camera", "cam"), ("lidar", "lidar")):
        if a.dataset == "nuscenes":
            rows = read(data / (kind + "_motion.json.gz"))
            base = read(a.source_val / f"nuscenes_clips_val_{suffix}.json")
            calibration = {key(row): row for row in base}
            source_stems = {row["stem"]: row["source_stem"] for row in mapping}
            fields = ("T_ego_cam", "cam_intrinsics", "src_hw") if kind == "camera" else ("T_ego_lidar",)
            for row in rows:
                source_row = calibration[source_stems[key(row)]]
                row.update({field: source_row[field] for field in fields})
            geometry[kind] = rows
        else:
            geometry[kind] = read(data / (kind + ".json.gz"))
        write(val / f"{a.dataset}_clips_val_{suffix}.json", geometry[kind])
    write(val / "targets.json", read(data / "targets.json.gz"))
    wan = a.model == "wan"
    video, text = ("latents_wan_768x448", "conditions_umt5") if wan else ("latents", "conditions")
    rays, beams, raxels = (("ray_geom_rgb_wan_768x448", "ray_geom_lidar_wan", "raxel_latents_wan_s50_768x448")
                           if wan else ("ray_geom_rgb", "ray_geom_lidar", "raxel_latents_s50"))
    compute = set()
    for r in mapping:
        stem = r["stem"]
        subdirs = [video, text]
        if a.dataset == "nuscenes" and r["condition"] == "gt" and (wan or r["reuse"]):
            subdirs += [rays, beams, raxels]
        else:
            compute.add(stem)
        for folder in subdirs:
            link(source / folder / (r["source_stem"] + ".pt"), pre / folder / (stem + ".pt"))
    if wan:
        link(source / "conditions_umt5_special/negative.pt", pre / "conditions_umt5_special/negative.pt")
    else:
        stub = pre / "lidar_range_latents_vae_v2"
        stub.mkdir(parents=True, exist_ok=True)
        for r in mapping:
            torch.save(dict(num_frames=8, height=8, width=32, lidar_scale=1., metadata_only=True),
                       stub / (r["stem"] + ".pt"))
    # Compute only the new poses so the original cached GT conditions are preserved.
    for kind, suffix in (("camera", "cam"), ("lidar", "lidar")):
        write(val / f"command_clips_val_{suffix}.json", [r for r in geometry[kind] if key(r) in compute])
    rgb_grid, lidar_grid = ((15, 28, 48), (15, 4, 64)) if wan else ((8, 14, 24), (8, 8, 32))
    lut = ["--ring_lut", PIPE / "src/physicalai_lidar_ring_lut.npz"] if a.dataset == "waymo" else []
    python(SCRIPTS / "precompute_ray_geom.py", "--clips_dir", val.parent, "--splits", "val",
           "--dataset_prefix", "command", "--rgb_grid", *rgb_grid, "--lidar_grid", *lidar_grid,
           "--rgb_out_subdir", rays, "--lidar_out_subdir", beams, *lut)
    if wan:
        python(SCRIPTS / "precompute_wan_inputs.py", "--what", "raxel", "--split", "val",
               "--dataset_prefix", "command", "--clips_root", val.parent, "--height", 448,
               "--width", 768, "--wan_ckpt", a.wan_base)
    else:
        python(SCRIPTS / "precompute_raxel_latents.py", "--json_path", val / "command_clips_val_cam.json",
               "--out_dir", pre / raxels, "--raxel_scale", 50)


def score(data, mapping, poses):
    import numpy as np

    targets = {key(r): r for r in read(data / "targets.json.gz")}
    samples = read(poses)
    predicted = {key(r): r for r in samples}
    if len(samples) != 500 or set(predicted) != set(targets):
        raise ValueError("Expected one predicted trajectory for each of the 500 command IDs")
    values = {c: [] for c in COMMANDS}
    for r in mapping:
        s = r["stem"]
        real, gen = targets[s], predicted[s]
        actual, expected = (np.asarray(e["traj_xyz_ego"], dtype=float) for e in (gen, real))
        if actual.shape != (57, 3) or expected.shape != actual.shape or not all(np.isfinite(v).all() for v in (actual, expected)):
            raise ValueError(f"Invalid trajectory for {s}")
        np.testing.assert_allclose(gen["dt_from_start_s"], real["dt_from_start_s"], rtol=0, atol=1e-8)
        values[r["condition"]].append(np.linalg.norm((actual - expected)[:, :2], axis=1).mean())
    result = {c: float(np.mean(v)) for c, v in values.items()}
    result["mean"] = float(np.mean(list(result.values())))
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["waymo-sources", "prepare", "generate", "extract", "score"])
    p.add_argument("--dataset", choices=["nuscenes", "waymo"], required=True)
    p.add_argument("--model", choices=["ltx", "pai", "wan"], required=True)
    p.add_argument("--work", type=Path, required=True)
    for name in ("source-val", "records", "lora", "dual", "wan-base"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--extractor", choices=["occany", "mapanything"], default="occany")
    a = p.parse_args()
    if a.dataset == "waymo" and a.model != "pai":
        p.error("The Waymo turning comparison uses JoLI-PAI")
    data = PIPE / "data/turning100" / a.dataset
    if a.dataset == "waymo" and not (data / "mapping.json.gz").is_file():
        p.error(f"The Waymo turning recipe requires the private turning manifests in {data}.")
    mapping = read(data / "mapping.json.gz")
    pairs = {(r["source_stem"], r["condition"]) for r in mapping}
    selected = {r["source_stem"] for r in read(data / "selection.json")}
    expected = {(stem, condition) for stem in selected for condition in COMMANDS}
    if len(selected) != 100 or len(mapping) != 500 or len({r["stem"] for r in mapping}) != 500 or pairs != expected:
        raise ValueError("Invalid turning selection")
    base = a.work.resolve() / a.dataset / a.model
    val, videos = base / "val", base / "videos"
    poses = base / (a.extractor + ".json")
    if a.phase == "waymo-sources":
        if a.dataset != "waymo" or not a.records:
            p.error("waymo-sources requires --dataset waymo and --records")
        waymo_sources(data, base / "sources", a.records)
    elif a.phase == "prepare":
        if not a.source_val or (a.model == "wan" and not a.wan_base):
            p.error("prepare requires --source-val and, for Wan, --wan-base")
        prepare(a, data, mapping, val)
    elif a.phase == "generate":
        if not a.lora or not a.dual or (a.model == "wan" and not a.wan_base):
            p.error("generate requires --lora, --dual and, for Wan, --wan-base")
        wan = a.model == "wan"
        cmd = ["bash", ROOT / "recipes" / ("generate_wan.sh" if wan else "generate_ltx.sh"),
               val, a.lora, a.dual, "", videos]
        if wan:
            cmd += [a.wan_base]
        elif a.model == "pai" and a.dataset == "nuscenes":
            cmd += ["--sensor_geometry", "nuscenes"]
        subprocess.run(list(map(str, cmd + ["--cfg_drop_cross_attn", "--no_lidar_output", "--no_psnr_ssim"])), check=True)
        if {f.name for f in videos.glob("*_generated.mp4")} != {r["stem"] + "_generated.mp4" for r in mapping}:
            raise ValueError("Incomplete or unexpected generation population")
    elif a.phase == "extract":
        script = "extract_traj_from_generated" + ("_mapanything" if a.extractor == "mapanything" else "")
        python(SCRIPTS / (script + ".py"), "--video-dir", videos, "--gt-json", val / "targets.json",
               "--cam-json", val / f"{a.dataset}_clips_val_cam.json", "--scene-name-re",
               r"(?:scene-|waymo-)\S+", "--batch-size", 1, "--output-json", poses)
    else:
        score(data, mapping, poses)


if __name__ == "__main__":
    main()
