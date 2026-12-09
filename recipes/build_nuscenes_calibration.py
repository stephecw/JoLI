"""Reconstruct local nuScenes sensor geometry for JoLI checkpoints."""
import argparse
import json
from pathlib import Path
import sys

PIPE = Path(__file__).resolve().parents[1] / "joli_pipeline"
VIEWS = ("front", "left", "backleft", "back", "backright", "right")


def build_luts(raw, output):
    import numpy as np

    sys.path.insert(0, str(PIPE))
    from src.range_image import compute_ring_elevation_lut, load_sweep, save_ring_lut

    manifest = Path(__file__).with_name("nuscenes_lut_sweeps.txt")
    points = np.concatenate([load_sweep(raw / name) for name in manifest.read_text().splitlines()])
    x, y, z, _, rings = points.T
    angles = np.arctan2(z, np.hypot(x, y))
    # Training used the mean over all returns to assign each ring to a latent row.
    legacy = np.array([angles[rings == ring].mean() for ring in range(32)])
    if not np.isfinite(legacy).all():
        raise ValueError("Missing or invalid LiDAR ring in the calibration sweeps")
    order = np.argsort(legacy)
    rows = np.argsort(order)
    # The corrected elevation labels used 12 keyframes from each sensor fleet.
    keyframes = Path(__file__).with_name("nuscenes_lut_keyframes.txt")
    _, elevations = compute_ring_elevation_lut(
        [load_sweep(raw / name) for name in keyframes.read_text().splitlines()]
    )
    output.mkdir(parents=True, exist_ok=True)
    save_ring_lut(rows, legacy[order], output / "nuscenes_lidar_ring_lut_legacy.npz")
    save_ring_lut(rows, elevations, output / "nuscenes_lidar_ring_lut.npz")


def scene_entry(path):
    with path.open() as stream:
        return next(row for row in json.load(stream) if row["scene_name"] == "scene-0003")


def build_rig(ring_val, lidar_val, output):
    cameras = {}
    for view in VIEWS:
        row = scene_entry(ring_val / f"nuscenes_clips_val_cam_{view}.json")
        cameras[view] = {field: row[field] for field in ("src_hw", "cam_intrinsics", "T_ego_cam")}
    lidar = scene_entry(lidar_val / "nuscenes_clips_val_lidar.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"cameras": cameras, "T_ego_lidar": lidar["T_ego_lidar"]}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lut = commands.add_parser("lut", help="Build both LiDAR tables from local raw sweeps")
    lut.add_argument("--raw", type=Path, required=True)
    lut.add_argument("--output-dir", type=Path, default=PIPE / "src")
    rig = commands.add_parser("rig", help="Build the six-camera rig from local validation manifests")
    rig.add_argument("--ring-val", type=Path, required=True)
    rig.add_argument("--lidar-val", type=Path, required=True)
    rig.add_argument("--output", type=Path, default=PIPE / "data/example_rig.json")
    args = parser.parse_args()
    if args.command == "lut":
        build_luts(args.raw, args.output_dir)
    else:
        build_rig(args.ring_val, args.lidar_val, args.output)


if __name__ == "__main__":
    main()
