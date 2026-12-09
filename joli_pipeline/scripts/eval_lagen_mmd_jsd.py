"""Export selected scans (frame 0 by default) and call the unmodified, pinned LaGen MMD/JSD code.

No internal distribution metric is imported. Generated scans are unprojected in
the LiDAR sensor frame; references are the original nuScenes keyframe .bin files.
Generated exports retain only sensor-frame XYZ points with Euclidean range > 2 m.
The manifest and generation record must describe the same complete selection.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

# Each official MMD worker runs an SVD. Avoid nested BLAS thread pools.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.range_image import RangeImageConfig, RING_LUT_PATH, get_ring_lut, range_image_to_points

GENERATED_POINT_FILTER = "sensor_xyz_norm_gt_2m"

LAGEN_COMMIT = "adb9f8d4d5944b54f91ce1788c0993ad456c7ace"
LAGEN_HASHES = {
    "distribution_metrics.py": "11f4d8319c018decbbea6e55095580d99b1fdb2e530d02859d0d71f277d89d04",
    "metric.py": "33a32e776cb996e5ba1330e30d8b0110b56d11ecf499331482a77b5fdc6a3df2",
}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_selection(path, expected_count):
    manifest = json.loads(path.read_text())
    rows = manifest["rows"]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if manifest["selection_sha256"] != digest:
        raise ValueError("Selection manifest hash mismatch")
    if manifest["count"] != expected_count or len(rows) != expected_count:
        raise ValueError(f"Require exactly {expected_count} selected scans")
    if manifest["split"] != "val" or manifest["clip_frames"] != 57:
        raise ValueError("Expected validation clips of 57 real frames")
    for key in ("stem", "sample_token", "lidar_token", "lidar_filename"):
        if len({r[key] for r in rows}) != expected_count:
            raise ValueError(f"Duplicate {key} in the selection")
    if manifest.get("protocol_id") == "rgb_lidar_forecast_h05":
        for key in ("target_lidar_token", "target_lidar_filename"):
            if len({r[key] for r in rows}) != expected_count:
                raise ValueError(f"Duplicate {key} in forecast references")
        for row in rows:
            dt = (row["target_lidar_timestamp"] - row["lidar_timestamp"]) / 1e6
            if type(row["evaluation_frame"]) is not int or not 1 <= row["evaluation_frame"] < 57:
                raise ValueError("Forecast must score a future frame")
            if abs(dt - 0.5) > 0.06 or row["target_lidar_token"] == row["lidar_token"]:
                raise ValueError("Forecast reference must be a distinct scan at +0.5s within 60ms")
    return manifest


def filter_generated_points(points):
    """LaGen export only: match the real-side strict 2 m lower range cutoff."""
    if not np.isfinite(points).all():
        raise ValueError("Non-finite generated points")
    return points[np.linalg.norm(points[:, :3], axis=1) > 2.0]


def frame_points(payload, stem, elevations, frame_index=0):
    if payload.get("stem") != stem:
        raise ValueError(f"{stem}: saved stem mismatch")
    if float(payload.get("lidar_scale", 1.0)) != 1.0:
        raise ValueError(f"{stem}: this protocol expects the v2 LiDAR scale of 1")
    ri = payload["range_image"]
    if ri.ndim != 4 or tuple(ri.shape[1:]) != (3, 256, 1024) or not 1 <= ri.shape[0] <= 57:
        raise ValueError(f"{stem}: expected (1..57, 3, 256, 1024), got {tuple(ri.shape)}")
    indices = payload.get("frame_indices", list(range(57)) if ri.shape[0] == 57 else None)
    if indices is None or len(indices) != ri.shape[0] or indices.count(frame_index) != 1:
        raise ValueError(f"{stem}: output does not identify original frame {frame_index}")
    frame = ri[indices.index(frame_index)].float().cpu().numpy()
    if not np.isfinite(frame).all():
        raise ValueError(f"{stem}: non-finite range image")
    cfg = RangeImageConfig()
    xyz = range_image_to_points(frame[0], frame[2], elevations, cfg)
    native = frame[:, ::cfg.H_up // cfg.H_native, :]
    # Intensity is ignored by LaGen's metrics; retain it in the expected Nx4 format.
    intensity = (native[1][native[2] > 0] + 1.0) * (cfg.intensity_max / 2)
    points = np.column_stack((xyz, intensity)).astype(np.float32)
    points = filter_generated_points(points)
    validate_histogram(points[:, :3], generated=True, label=stem)
    return points


def frame0_points(payload, stem, elevations):
    return frame_points(payload, stem, elevations, 0)


def validate_histogram(xyz, *, generated, label):
    """Fail on undefined metrics, without dropping scans or modifying their points."""
    if not np.isfinite(xyz).all():
        raise ValueError(f"{label}: non-finite XYZ")
    depth = np.linalg.norm(xyz, axis=1)
    inside = (np.abs(xyz[:, :2]) <= 50).all(axis=1)
    if not np.any(inside & (depth > 2) & (depth < (90 if generated else 80))):
        raise ValueError(f"{label}: empty histogram under the official MMD filters")
    jsd = (np.abs(xyz[:, :2]) < 50).all(axis=1)
    if not generated:
        jsd &= (depth > 2) & (depth < 80)
    if not np.any(jsd):
        raise ValueError(f"{label}: empty histogram under the official JSD filters")


def require_bins(directory, names):
    actual = {p.name for p in directory.glob("*.bin")}
    if actual != set(names):
        raise ValueError(f"{directory}: missing={len(set(names)-actual)}, extra={len(actual-set(names))}")


def export_scans(manifest, generated_dir, dataroot, out):
    rows = manifest["rows"]
    expected = {r["stem"] + "_lidar.pt" for r in rows}
    actual = {p.name for p in generated_dir.glob("*_lidar.pt")}
    if actual != expected:
        raise ValueError(f"Generated selection incomplete or mixed: missing={len(expected-actual)}, "
                         f"extra={len(actual-expected)}; no subset will be scored")
    gen, ref = out / "generated", out / "reference"
    gen.mkdir(parents=True, exist_ok=True)
    ref.mkdir(parents=True, exist_ok=True)
    names = [f"{i:04d}_{r['sample_token']}.bin" for i, r in enumerate(rows)]
    for directory in (gen, ref):
        extras = {p.name for p in directory.glob("*.bin")} - set(names)
        if extras:
            raise ValueError(f"{directory} contains files from another selection")
    _, elevations = get_ring_lut()
    exported = []
    for i, (r, name) in enumerate(zip(rows, names)):
        src = generated_dir / f"{r['stem']}_lidar.pt"
        points = frame_points(torch.load(src, map_location="cpu", weights_only=True), r["stem"], elevations, r.get("evaluation_frame", 0))
        raw = (dataroot / r.get("target_lidar_filename", r["lidar_filename"])).resolve(strict=True)
        if raw.stat().st_size % 20:
            raise ValueError(f"{raw}: expected raw float32 Nx5 nuScenes data")
        gt = np.fromfile(raw, dtype=np.float32).reshape(-1, 5)
        validate_histogram(gt[:, :3], generated=False, label=str(raw))
        temp = gen / (name + ".tmp")
        points.tofile(temp)
        temp.replace(gen / name)
        target = ref / name
        if target.is_symlink():
            if target.resolve() != raw:
                raise ValueError(f"{target}: reference points to another raw scan")
        elif target.exists():
            raise ValueError(f"{target}: expected a link to the raw scan")
        else:
            target.symlink_to(raw)
        exported.append({"name": name, "stem": r["stem"], "sample_token": r["sample_token"],
                         "lidar_token": r.get("target_lidar_token", r["lidar_token"]),
                         "frame": r.get("evaluation_frame", 0), "source_pt_sha256": file_hash(src),
                         "generated_sha256": file_hash(gen / name), "reference_sha256": file_hash(raw),
                         "generated_points": len(points), "reference_points": len(gt)})
        if i % 100 == 0 or i + 1 == len(rows):
            print(f"[export] {i+1}/{len(rows)}", flush=True)
    require_bins(gen, names)
    require_bins(ref, names)
    record = {"selection_sha256": manifest["selection_sha256"], "count": len(rows), "frame": manifest.get("evaluation_frame", 0),
              "ring_lut_sha256": file_hash(RING_LUT_PATH), "rows": exported,
              "generated_point_filter": GENERATED_POINT_FILTER}
    write_json(out / "export.json", record)
    return record


def official_metrics():
    checkout = os.environ.get("LAGEN_ROOT", Path(__file__).resolve().parents[2] / ".cache/evaluators/LaGen")
    if not Path(checkout).is_dir():
        raise RuntimeError("Run bash recipes/setup_eval.sh lagen or set LAGEN_ROOT")
    directory = Path(checkout) / "metrics/metrics_generation"
    for name, expected in LAGEN_HASHES.items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"The official LaGen file has changed: {name}")
    spec = importlib.util.spec_from_file_location("lagen_distribution_metrics", directory / "distribution_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Process-parallel replacement for the official `_disc` (2026-10-06, user decision): the official
# ThreadPoolExecutor is GIL-bound (one 100x100 SVD per pair, ~2 ms), so N=6019 takes ~70 h. Each worker
# returns the official per-sample inner sum `_kernel_parallel_unpacked(x, samples2, kernel)`; the parent
# adds them in samples1 order, exactly the official accumulation, then divides as the official does.
_PARALLEL = {}


def _parallel_inner(index):
    s = _PARALLEL
    return s["official"]._kernel_parallel_unpacked(s["samples1"][index], s["samples2"], s["kernel"])


def process_parallel_disc(official, processes):
    import multiprocessing

    def _disc(samples1, samples2, kernel):
        # Fork after setting the globals: workers inherit the histograms without pickling them.
        _PARALLEL.update(official=official, samples1=samples1, samples2=samples2, kernel=kernel)
        try:
            with multiprocessing.get_context("fork").Pool(processes) as pool:
                inner = pool.map(_parallel_inner, range(len(samples1)), chunksize=8)
        finally:
            _PARALLEL.clear()
        value = 0
        for distance in inner:
            value += distance
        value /= len(samples1) * len(samples2)
        return value
    return _disc


def score_scans(manifest, generation, out, mmd_processes=0):
    record = json.loads((out / "export.json").read_text())
    if record.get("generated_point_filter") != GENERATED_POINT_FILTER:
        raise ValueError("Export lacks the generated >2m filter; re-export before scoring")
    if record["selection_sha256"] != manifest["selection_sha256"] or record["count"] != manifest["count"]:
        raise ValueError("Export belongs to another selection")
    if record["frame"] != manifest.get("evaluation_frame", 0) or record["ring_lut_sha256"] != file_hash(RING_LUT_PATH):
        raise ValueError("Export frame or LiDAR geometry has changed")
    if [r.get("frame", 0) for r in record["rows"]] != [r.get("evaluation_frame", 0) for r in manifest["rows"]]:
        raise ValueError("Exported frame indices differ from the selection")
    names = [r["name"] for r in record["rows"]]
    if len(names) != manifest["count"] or len(set(names)) != len(names):
        raise ValueError("Export count mismatch")
    for subdir, hash_key in (("generated", "generated_sha256"), ("reference", "reference_sha256")):
        require_bins(out / subdir, names)
        for row in record["rows"]:
            if file_hash(out / subdir / row["name"]) != row[hash_key]:
                raise ValueError(f"An exported scan changed: {subdir}/{row['name']}")
    for row in record["rows"]:
        if file_hash(out.parent / f"{row['stem']}_lidar.pt") != row["source_pt_sha256"]:
            raise ValueError(f"Generation changed after export: {row['stem']}")
    official = official_metrics()
    if mmd_processes:
        official._disc = process_parallel_disc(official, mmd_processes)
    start = time.monotonic()
    args = (str(out / "generated"), str(out / "reference"), manifest["count"])
    jsd = float(official.calculate_jsd(*args))
    mmd = float(official.calculate_mmd(*args))
    if not all(math.isfinite(x) for x in (mmd, jsd)):
        raise ValueError("The official evaluator returned a non-finite score")
    import scipy
    result = {
        "generated_point_filter": GENERATED_POINT_FILTER,
        "status": "complete", "n_generated": manifest["count"], "n_reference": manifest["count"],
        "frame": manifest.get("evaluation_frame", 0), "MMD": mmd, "JSD": jsd,
        "MMD_times_1e4": mmd * 1e4, "JSD_times_1e2": jsd * 1e2,
        "selection_sha256": manifest["selection_sha256"], "selection_seed": manifest["selection_seed"],
        "lagen_commit": LAGEN_COMMIT, "official_file_sha256": LAGEN_HASHES,
        "export_sha256": file_hash(out / "export.json"), "generation": generation,
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "metric_seconds": time.monotonic() - start,
        "protocol": manifest.get("protocol", "RGB GT frame-0 conditioned joint generation; generated LiDAR frame 0 vs paired raw val keyframes"),
        "paper_sample_selection_reproduced": False,
    }
    if mmd_processes:
        result["mmd_execution"] = {"processes": mmd_processes, "method": (
            "official calculate_mmd/_compute_mmd/gaussian; _disc's thread pool replaced by a process pool "
            "returning the official per-sample inner sums, added in the official order")}
    write_json(out / "scores.json", result)
    print(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--generated_dir", type=Path, required=True)
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes"))
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--phase", choices=["export", "score", "all"], default="all")
    args = p.parse_args()
    manifest = load_selection(args.manifest, args.count)
    generation = json.loads((args.generated_dir / "lagen_generation.json").read_text())
    if generation["selection_sha256"] != manifest["selection_sha256"]:
        p.error("Generation and selection manifest do not match")
    if generation["mode"] != "joint" or generation["num_conditioning_latent_frames"] != 1:
        p.error("Expected joint generation with one conditioning RGB latent frame")
    forecast = manifest.get("protocol_id") == "rgb_lidar_forecast_h05"
    expected_lidar0 = int(forecast)
    if manifest.get("protocol_id") == "caption01_n5000_short" and generation.get("model") == "mv":
        expected_lidar0 = generation.get("num_cond_lidar_latent_frames", 0)
        if expected_lidar0 not in (0, 1):
            p.error("Expected zero or one conditioning LiDAR frame")
    if generation.get("num_cond_lidar_latent_frames", 0) != expected_lidar0:
        p.error("LiDAR conditioning does not match the evaluation protocol")
    if forecast:
        expected = {r["stem"]: [r["evaluation_frame"]] for r in manifest["rows"]}
        if generation.get("lidar_frame_indices") != expected:
            p.error("Generation output frames differ from forecast targets")
    out = args.generated_dir / "lagen_mmd_jsd"
    out.mkdir(parents=True, exist_ok=True)
    # Remove no previous outputs; a fresh run is marked running until both metrics succeed.
    write_json(out / "status.json", {"status": "running", "phase": args.phase,
                                     "selection_sha256": manifest["selection_sha256"]})
    if args.phase in {"export", "all"}:
        export_scans(manifest, args.generated_dir, args.dataroot, out)
    if args.phase in {"score", "all"}:
        score_scans(manifest, generation, out)
    write_json(out / "status.json", {"status": "complete" if args.phase != "export" else "exported",
                                     "selection_sha256": manifest["selection_sha256"]})


if __name__ == "__main__":
    main()
