"""Score generated LiDAR clips on the 0.5 s grid; see lagen_temporal.md for protocol limits.

Outputs hold all 57 frames, or (all-val protocol) only the saved grid frames listed per clip.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lidar_temporal_metrics import (COMMIT, SOURCE_HASHES, export_sequence, load_official,
    sample_timeline, score_export, summarize, validate_transform, verify_sources)
from src.range_image import RangeImageConfig, RING_LUT_PATH, get_ring_lut, range_image_to_points


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def clip_stem(entry):
    return f"{entry['scene_name']}_clip{entry['clip_idx']:03d}"


def saved_indices(payload, stem):
    """Original frame index of each saved slice; a 57-frame tensor may omit the list."""
    ri = payload["range_image"]
    if payload.get("stem") != stem or float(payload.get("lidar_scale", 1)) != 1:
        raise ValueError(f"{stem}: stem/scale mismatch")
    if len(ri.shape) != 4 or tuple(ri.shape[1:]) != (3, 256, 1024) or not 1 <= ri.shape[0] <= 57:
        raise ValueError(f"{stem}: expected (1..57, 3, 256, 1024), got {tuple(ri.shape)}")
    indices = payload.get("frame_indices", list(range(57)) if ri.shape[0] == 57 else None)
    if (indices is None or len(indices) != ri.shape[0] or indices != sorted(set(indices))
            or not 0 <= indices[0] <= indices[-1] < 57):
        raise ValueError(f"{stem}: missing or reordered frames")
    return indices


def load_frames(path, stem, wanted):
    """Frames ``wanted`` (original indices) from a generated clip; all must be saved."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    position = {i: n for n, i in enumerate(saved_indices(payload, stem))}
    missing = [i for i in wanted if i not in position]
    if missing:
        raise ValueError(f"{stem}: missing frames {missing}")
    return {i: payload["range_image"][position[i]] for i in wanted}


def filter_sensor_range(points, min_range_m):
    """Filter in each scan's sensor frame, before any pose transformation."""
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite points before temporal range filtering")
    return points[np.linalg.norm(points, axis=1) > min_range_m]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generated-dir", type=Path, required=True)
    p.add_argument("--lidar-json", type=Path, required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--manifest", type=Path, help="LaGen MMD/JSD selection.json; exact set required")
    selection.add_argument("--stems-file", type=Path, help="Explicit diagnostic subset; never a full benchmark")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--period-s", type=float, default=0.5)
    p.add_argument("--tolerance-s", type=float, default=0.06)
    p.add_argument("--preflight", action="store_true", help="Read metadata and tensor headers only")
    p.add_argument("--metrics", choices=("both", "ttce"), default="both",
                   help="Both calls the official CUDA Chamfer; ttce calls their standalone CPU entrypoint")
    p.add_argument("--raw-reference", type=Path, help="Also score the matched raw sweeps under this dataroot")
    p.add_argument("--min-range-m", type=float, default=0.2,
                   help="Strict sensor XYZ lower cutoff for generated and optional raw scans, before official scoring")
    p.add_argument("--count", type=int, default=995, help="Expected complete manifest size")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--merge-only", action="store_true", help="Require all per-clip caches and aggregate on CPU")
    args = p.parse_args()
    if not np.isfinite(args.min_range_m) or args.min_range_m < 0.2:
        p.error("min-range-m must be finite and >= the official 0.2m cutoff")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        p.error("Require num-shards >= 1 and 0 <= shard-id < num-shards")
    if args.count < 1:
        p.error("count must be positive")
    entries = json.loads(args.lidar_json.read_text())
    by_stem = {clip_stem(e): e for e in entries}
    if len(by_stem) != len(entries):
        raise ValueError("Duplicate stems in LiDAR metadata")
    if args.manifest:
        from eval_lagen_mmd_jsd import load_selection
        manifest = load_selection(args.manifest, args.count)
        if manifest.get("temporal_protocol") != {"period_s": args.period_s, "tolerance_s": args.tolerance_s}:
            raise ValueError("Scoring timestamps differ from the frozen temporal selection")
        if manifest.get("lidar_json_sha256") != digest(args.lidar_json):
            raise ValueError("LiDAR metadata changed since temporal selection")
        stems = [r["stem"] for r in manifest["rows"]]
        for row in manifest["rows"]:
            e = by_stem[row["stem"]]
            if e["lidar_filenames"][0] != row["lidar_filename"]:
                raise ValueError("First sweep differs from selected keyframe")
        generation_path = args.generated_dir / "lagen_generation.json"
        generation = json.loads(generation_path.read_text())
        actual = {f.name for f in args.generated_dir.glob("*_lidar.pt")}
        if "temporal_selection_sha256" in generation:
            # All-val protocol: one generation covers more starts than the temporal subset,
            # and each clip keeps only the frames listed in the record.
            if generation["temporal_selection_sha256"] != manifest["selection_sha256"]:
                raise ValueError("Generation and temporal selection do not match")
            saved = generation["lidar_frame_indices"]
            if actual != {s + "_lidar.pt" for s in saved} or not set(stems) <= saved.keys():
                raise ValueError("Generated set incomplete or mixed; refusing a partial benchmark")
        else:
            if generation["selection_sha256"] != manifest["selection_sha256"]:
                raise ValueError("Generation and selection do not match")
            if generation["lidar_frame_indices"] != list(range(57)):
                raise ValueError("Generation record does not describe complete sequences")
            if actual != {s + "_lidar.pt" for s in stems}:
                raise ValueError("Generated set incomplete or mixed; refusing a partial benchmark")
            saved = None
    else:
        stems = args.stems_file.read_text().splitlines()
        generation_path, saved = None, None
    if not stems or len(stems) != len(set(stems)) or any(not s or Path(s).name != s for s in stems):
        raise ValueError("Selection must contain unique, nonempty stems")
    import open3d
    verify_sources()
    protocol = {
        "source": "https://arxiv.org/html/2511.21256v3#A3",
        "implementation": "unmodified official LiDARCrafter functions; adapted input sequences",
        "official_commit": COMMIT, "official_sources_sha256": SOURCE_HASHES,
        "metrics": args.metrics,
        "icp": {"method": "point_to_point", "init": "identity", "threshold_m": 2.0,
                "max_iteration": 30, "relative_fitness": 1e-6, "relative_rmse": 1e-6},
        "period_s": args.period_s, "tolerance_s": args.tolerance_s,
        "sampling": "nearest saved sweep on a grid anchored at first sweep; not exact keyframes",
        "ctc_gaps": [1, 2, 3, 4], "ttce_gaps": [3, 4],
        "reductions": {"ctc_m2": "official CUDA Chamfer: half-sum of directional mean squared NN distances",
                       "ttce_m": "official mean absolute ICP translation error"},
        "aggregation": "mean over all pairs for each gap, as in LiDARCrafter code",
        "point_filter": f"sensor XYZ norm > {args.min_range_m:g}m before official scoring; no upper cutoff, padding, subsampling or object mask",
        "min_range_m": args.min_range_m,
        "point_filter_scope": "generated and optional raw scans, in each sensor frame",
        "coordinate_frame": "clip ego-0 (rigid common anchor); official CTC casts to float32",
        "open3d_version": open3d.__version__,
        "torch_version": torch.__version__, "numpy_version": np.__version__,
        "lidar_json_sha256": digest(args.lidar_json), "lut_sha256": digest(RING_LUT_PATH),
        "script_sha256": digest(Path(__file__)),
        "core_sha256": digest(ROOT / "src/lidar_temporal_metrics.py"),
        "selection_sha256": digest(args.manifest or args.stems_file),
        "generation_sha256": digest(generation_path) if generation_path else None,
        "raw_reference": str(args.raw_reference.resolve()) if args.raw_reference else None,
    }
    # Validate the whole set before any scoring. No silent missing-clip exclusion.
    plans = []
    for stem in stems:
        e = by_stem[stem]
        count = int(e["num_frames"])
        if count != 57 or any(len(e[k]) != count for k in
                              ("lidar_timestamps", "lidar_filenames", "T_ego0_ego")):
            raise ValueError(f"{stem}: incomplete clip metadata")
        indices, offsets = sample_timeline(e["lidar_timestamps"], args.period_s, args.tolerance_s)
        if len(indices) <= 4:
            raise ValueError(f"{stem}: fewer than five sampled scans")
        poses = [validate_transform(e["T_ego0_ego"][i]) @ validate_transform(e["T_ego_lidar"])
                 for i in indices]
        path = args.generated_dir / (stem + "_lidar.pt")
        # mmap avoids reading 170 MB per clip merely to inspect its header.
        with torch.device("meta"):
            header = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        kept = saved_indices(header, stem)
        if saved is not None and kept != saved[stem]:
            raise ValueError(f"{stem}: saved frames differ from the generation record")
        if not set(indices) <= set(kept):
            raise ValueError(f"{stem}: sampled frames {sorted(set(indices) - set(kept))} were not saved")
        raw_paths = [args.raw_reference / e["lidar_filenames"][i] for i in indices] if args.raw_reference else []
        raw_records = []
        for raw in raw_paths:
            st = raw.stat()
            if st.st_size == 0 or st.st_size % 20:
                raise ValueError(f"Invalid raw Nx5 sweep: {raw}")
            raw_records.append({"path": str(raw.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
        st = path.stat()
        plans.append({"stem": stem, "path": str(path.resolve()), "size": st.st_size,
                      "mtime_ns": st.st_mtime_ns, "indices": indices, "offsets_s": offsets,
                      "timestamps_us": [e["lidar_timestamps"][i] for i in indices],
                      "poses": [x.tolist() for x in poses], "raw": raw_records})
    record = {"protocol": protocol, "clips": plans, "diagnostic_subset": args.manifest is None}
    signature = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    provenance = args.output_dir / "protocol.json"
    if provenance.exists() and json.loads(provenance.read_text()) != record:
        raise ValueError("Output belongs to other inputs/protocol; choose a new output directory")
    write_json(provenance, record)
    if args.preflight:
        print(f"Preflight OK: {len(plans)} complete clips; protocol: {provenance}")
        return
    official = None if args.merge_only else load_official(args.metrics)
    _, elevations = get_ring_lut()
    cfg = RangeImageConfig()
    if not args.merge_only:
        plans = plans[args.shard_id::args.num_shards]
    all_scores, all_raw = [], []
    for n, plan in enumerate(plans):
        stem = plan["stem"]
        cache = args.output_dir / "clips" / (stem + ".json")
        if cache.exists():
            data = json.loads(cache.read_text())
            if data["signature"] != signature:
                raise ValueError("Stale per-clip cache")
        else:
            if args.merge_only:
                raise ValueError(f"Missing per-clip result during merge: {stem}")
            path = Path(plan["path"])
            ri = load_frames(path, stem, plan["indices"])
            clouds = []
            for i in plan["indices"]:
                frame = ri[i].float().numpy()
                if not np.isfinite(frame).all():
                    raise ValueError(f"{stem}: nonfinite range image")
                clouds.append(range_image_to_points(frame[0], frame[2], elevations, cfg))
            del ri
            raw = [np.fromfile(r["path"], dtype=np.float32).reshape(-1, 5)[:, :3] for r in plan["raw"]]
            scores = {}
            for label, points in (("generated", clouds), ("raw", raw)):
                if points:
                    points = [filter_sensor_range(cloud, args.min_range_m) for cloud in points]
                    with tempfile.TemporaryDirectory(prefix="lidarcrafter_") as temporary:
                        directory = Path(temporary)
                        infos = export_sequence(directory, points, plan["poses"])
                        scores[label] = score_export(directory, infos, official, metrics=args.metrics)
            # Fail if a producer replaced the clip during evaluation.
            st = path.stat()
            if (st.st_size, st.st_mtime_ns) != (plan["size"], plan["mtime_ns"]):
                raise ValueError(f"{stem}: source changed while scoring")
            data = {"signature": signature, "source_sha256": digest(path), "scores": scores}
            write_json(cache, data)
        all_scores.append(data["scores"]["generated"])
        if "raw" in data["scores"]:
            all_raw.append(data["scores"]["raw"])
        print(f"[{n+1}/{len(plans)}] {stem}: official {args.metrics} done", flush=True)
    report = {"status": "diagnostic_subset" if args.manifest is None else "complete_adapted_protocol",
              "protocol_sha256": signature, "clips": len(plans), "generated": summarize(all_scores),
              "raw_reference": summarize(all_raw) if all_raw else None,
              "ctc_gap10": None, "ctc_gap10_reason": "official LiDARCrafter only implements gaps 1-4",
              "comparable_to_published_table": False}
    if args.num_shards > 1 and not args.merge_only:
        report["status"] = "shard_complete"
        report["shard_id"] = args.shard_id
        report["num_shards"] = args.num_shards
        name = f"scores_shard_{args.shard_id}.json"
    else:
        name = "scores.json"
    write_json(args.output_dir / name, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
