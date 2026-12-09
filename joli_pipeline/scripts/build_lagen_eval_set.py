"""Select nuScenes val keyframes with 57 CAM_FRONT frames and prepare joint i2v clips.

The saved manifest is authoritative: sampling is uniform without replacement over
eligible keyframes, never over existing sliding-window clips. RGB and LiDAR frame 0
belong to the same nuScenes sample. Only RGB frame 0 conditions joint generation.
``--all_keyframes`` instead keeps every val keyframe; see ``extend_past_scene_end``.
Run in the v3dpa environment; no GPU or VAE is needed here.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))
N_FRAMES = 57
# --all_keyframes: every val keyframe, windows cut by the scene end continued by CTRV
# (user decision 2026-10-02; same motion model as the VISTA tails of 2026-09-02).
FIT_FRAMES = 12
ALL_SAMPLING = "all val keyframes, sorted by stem"
ALL_POPULATION = ("every LIDAR_TOP keyframe of the official val split; poses past the scene end "
                  "are CTRV-extrapolated, the last real image and sweep repeated")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def iter_records(path):
    """Stream a nuScenes JSON array without loading the 1.3 GB table into memory."""
    decoder = json.JSONDecoder()
    with open(path) as f:
        buf, pos, eof = "", 0, False
        while True:
            while pos < len(buf) and buf[pos] in " \n\r\t,[":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                record, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise ValueError(f"Incomplete JSON array: {path}")
                chunk = f.read(1024 * 1024)
                buf, pos, eof = buf[pos:] + chunk, 0, not chunk
                continue
            yield record
            pos = end


class ValMetadata:
    """Minimal get(table, token) interface for the existing geometry extractors.

    No annotations or training frames are loaded. Tables and val scene names are
    the official nuScenes v1.0-trainval metadata and devkit split.
    """

    def __init__(self, dataroot, channels=("CAM_FRONT", "LIDAR_TOP")):
        from nuscenes.utils.splits import create_splits_scenes

        self.root = dataroot / "v1.0-trainval"
        val_names = set(create_splits_scenes()["val"])
        self.scene = [s for s in iter_records(self.root / "scene.json") if s["name"] in val_names]
        if {s["name"] for s in self.scene} != val_names:
            raise ValueError("The complete official nuScenes validation split is required")
        scenes = {s["token"] for s in self.scene}
        samples = {s["token"]: {**s, "data": {}} for s in iter_records(self.root / "sample.json")
                   if s["scene_token"] in scenes}
        sensors = {s["token"]: s for s in iter_records(self.root / "sensor.json")}
        calibs = {s["token"]: s for s in iter_records(self.root / "calibrated_sensor.json")
                  if sensors[s["sensor_token"]]["channel"] in set(channels)}
        data = {}
        for sd in iter_records(self.root / "sample_data.json"):
            if sd["sample_token"] not in samples or sd["calibrated_sensor_token"] not in calibs:
                continue
            data[sd["token"]] = sd
            if sd["is_key_frame"]:
                channel = sensors[calibs[sd["calibrated_sensor_token"]]["sensor_token"]]["channel"]
                samples[sd["sample_token"]]["data"][channel] = sd["token"]
        self.tables = {"sample": samples, "sample_data": data, "calibrated_sensor": calibs}
        print(f"[metadata] {len(self.scene)} val scenes, {len(samples)} keyframes", flush=True)

    def get(self, table, token):
        return self.tables[table][token]

    def load_poses(self, sd_tokens):
        needed = {self.get("sample_data", t)["ego_pose_token"] for t in sd_tokens}
        self.tables["ego_pose"] = {p["token"]: p for p in iter_records(self.root / "ego_pose.json")
                                   if p["token"] in needed}
        if needed != self.tables["ego_pose"].keys():
            raise ValueError("Missing ego poses")


def choose_rows(candidates, count, seed):
    candidates = sorted(candidates, key=lambda r: r["sample_token"])
    if len({r["sample_token"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate keyframes in the candidate population")
    if not 0 < count <= len(candidates):
        raise ValueError(f"Requested {count} keyframes, but only {len(candidates)} are eligible")
    return random.Random(seed).sample(candidates, count)


def keyframe_candidates(nusc, val_root, full_only=True):
    """Every val keyframe start; ``full_only`` keeps those followed by 57 real CAM_FRONT frames.

    Without ``full_only``, each row records ``n_real_frames`` (1..57) before the scene end.
    """
    from extract_nuscenes_cameras import get_scene_cam_frames
    from build_vista_segments import _nn_val_clip_idx

    available = defaultdict(list)
    for entry in json.loads((val_root / "val/nuscenes_clips_val_traj.json").read_text()):
        available[entry["scene_name"]].append(int(entry["clip_idx"]))
    candidates, frames_by_scene = [], {}
    for scene in sorted(nusc.scene, key=lambda s: s["name"]):
        frames = get_scene_cam_frames(nusc, scene)
        frames_by_scene[scene["name"]] = frames
        rank = -1
        for start, frame in enumerate(frames):
            cam = nusc.get("sample_data", frame["sd_token"])
            if not cam["is_key_frame"]:
                continue
            rank += 1
            if full_only and start + N_FRAMES > len(frames):
                continue
            sample = nusc.get("sample", cam["sample_token"])
            lidar = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            if not lidar["is_key_frame"] or lidar["sample_token"] != sample["token"]:
                raise ValueError("RGB/LiDAR frame 0 must be keyframes of the same sample")
            caption_idx = _nn_val_clip_idx(start, sorted(available[scene["name"]]))
            row = {
                "stem": f"{scene['name']}_clip{rank:03d}",
                "scene_name": scene["name"], "scene_token": scene["token"],
                "clip_idx": rank, "start_idx": start,
                "sample_token": sample["token"], "cam_token": cam["token"],
                "lidar_token": lidar["token"], "cam_filename": cam["filename"],
                "lidar_filename": lidar["filename"], "cam_timestamp": cam["timestamp"],
                "lidar_timestamp": lidar["timestamp"],
                "caption_from": f"{scene['name']}_clip{caption_idx:03d}",
            }
            if not full_only:
                row["n_real_frames"] = min(N_FRAMES, len(frames) - start)
            candidates.append(row)
    return candidates, frames_by_scene


def make_all_plan(nusc, val_root):
    """All val keyframes, no sampling; windows cut by the scene end are extended later."""
    rows, frames_by_scene = keyframe_candidates(nusc, val_root, full_only=False)
    rows.sort(key=lambda r: r["stem"])
    if len({r["sample_token"] for r in rows}) != len(rows) or len({r["stem"] for r in rows}) != len(rows):
        raise ValueError("Duplicate keyframes in the validation population")
    manifest = {
        "schema_version": 1, "dataset_version": "v1.0-trainval", "split": "val",
        "count": len(rows), "selection_seed": None, "clip_frames": N_FRAMES,
        "population": ALL_POPULATION, "sampling": ALL_SAMPLING,
        "eligible_count": len(rows),
        "full_clip_count": sum(r["n_real_frames"] == N_FRAMES for r in rows),
        "extrapolation": {"model": "CTRV (constant speed and yaw rate), flat road",
                          "fit": f"last {FIT_FRAMES} intervals of real CAM_FRONT frames of the scene",
                          "implementation": "build_vista_segments.extrapolate_poses",
                          "padding": "last real image and LiDAR sweep repeated past the scene end"},
        "population_sha256": fingerprint(sorted(r["sample_token"] for r in rows)),
        "rows": rows, "selection_sha256": fingerprint(rows),
    }
    return manifest, frames_by_scene


def extend_past_scene_end(nusc, scene_frames, row, cam, traj, lidar):
    """Continue a window cut by the scene end up to 57 frames, in place.

    The motion is fitted on the scene's last real second, which can precede the
    window start: the final keyframes of a scene have fewer than two frames after them.
    """
    from extract_nuscenes_cameras import ego_pose_matrix
    from build_vista_segments import _append_extrapolated, extrapolate_poses

    start, n_real = row["start_idx"], row["n_real_frames"]
    if start + n_real != len(scene_frames) or not 0 < n_real < N_FRAMES:
        raise ValueError(f"{row['stem']}: only windows cut by the scene end are extended")

    def pose(frame):
        sd = nusc.get("sample_data", frame["sd_token"])
        return ego_pose_matrix(nusc.get("ego_pose", sd["ego_pose_token"]))

    fit = scene_frames[-(FIT_FRAMES + 1):]
    anchor = np.linalg.inv(pose(scene_frames[start]))
    t0 = int(scene_frames[start]["timestamp"])
    extra_T, extra_dt = extrapolate_poses([anchor @ pose(f) for f in fit],
                                          [(int(f["timestamp"]) - t0) / 1e6 for f in fit],
                                          N_FRAMES - n_real, fit_frames=FIT_FRAMES)
    _append_extrapolated(cam, traj, lidar, extra_T, extra_dt)


def make_plan(nusc, val_root, count, seed):
    candidates, frames_by_scene = keyframe_candidates(nusc, val_root)
    rows = choose_rows(candidates, count, seed)
    manifest = {
        "schema_version": 1, "dataset_version": "v1.0-trainval", "split": "val",
        "count": count, "selection_seed": seed, "clip_frames": N_FRAMES,
        "population": "LIDAR_TOP keyframes with 57 CAM_FRONT frames available; no padding",
        "sampling": "random.Random(seed).sample(sorted(candidates, key=sample_token), count)",
        "eligible_count": len(candidates),
        "population_sha256": fingerprint(sorted(r["sample_token"] for r in candidates)),
        "rows": rows, "selection_sha256": fingerprint(rows),
    }
    return manifest, frames_by_scene


def prepare_json(dataroot, out, val_root, count, seed, all_keyframes=False):
    import torch
    from extract_nuscenes_cameras import build_clip_entry_cam, ego_pose_matrix, calib_to_T_ego_cam
    from extract_nuscenes_traj import build_clip_entry as build_traj
    from extract_nuscenes_lidar import get_scene_lidar_frames, nearest_index
    from build_vista_segments import _lidar_entry, _link_conditions_and_captions, _write_json_atomic

    manifest_path = out / "selection.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if old is None and (out / "dataset.json").exists():
        raise ValueError("This dataset has no LaGen selection manifest; use a new output root")
    if old and ((old.get("sampling") == ALL_SAMPLING) != all_keyframes or not all_keyframes
                and (old["count"] != count or old["selection_seed"] != seed)):
        raise ValueError("This output already has a different selection; use a new output root")
    nusc = ValMetadata(dataroot)
    if all_keyframes:
        manifest, frames = make_all_plan(nusc, val_root)
    else:
        manifest, frames = make_plan(nusc, val_root, count, seed)
    if old is not None and old != manifest:
        raise ValueError("The saved selection differs from the current metadata; refusing to replace it")
    rows = manifest["rows"]
    scenes = {s["name"]: s for s in nusc.scene}
    lidar_frames = {name: get_scene_lidar_frames(nusc, scenes[name]) for name in {r["scene_name"] for r in rows}}
    # These two channels in the selected scenes are a small subset of the ego-pose table.
    tokens = {f["sd_token"] for name in lidar_frames for f in frames[name] + lidar_frames[name]}
    nusc.load_poses(tokens)
    cams, trajs, lidars = [], [], []
    for r in rows:
        window = frames[r["scene_name"]][r["start_idx"]:r["start_idx"] + N_FRAMES]
        if len(window) != r.get("n_real_frames", N_FRAMES) or window[0]["sd_token"] != r["cam_token"]:
            raise ValueError(f"Invalid frame-0 alignment for {r['stem']}")
        if not (dataroot / r["lidar_filename"]).is_file():
            raise FileNotFoundError(dataroot / r["lidar_filename"])
        for fr in window:
            if not (dataroot / fr["filename"]).is_file():
                raise FileNotFoundError(dataroot / fr["filename"])
        cams.append(build_clip_entry_cam(nusc, window, r["scene_name"], r["clip_idx"], f"val/{r['stem']}.mp4"))
        trajs.append(build_traj(nusc, window, r["scene_name"], r["clip_idx"], f"val/{r['stem']}.mp4"))
        lf = lidar_frames[r["scene_name"]]
        lidar = _lidar_entry(nusc, window, r["scene_name"], r["clip_idx"], lf,
                             np.asarray([f["timestamp"] for f in lf], dtype=np.int64),
                             ego_pose_matrix, calib_to_T_ego_cam, nearest_index)
        # Sensor timestamps are asynchronous: force the selected keyframe at t=0,
        # rather than accidentally choosing a closer non-keyframe LiDAR sweep.
        sd = nusc.get("sample_data", r["lidar_token"])
        cam_sd = nusc.get("sample_data", r["cam_token"])
        lidar["lidar_filenames"][0] = r["lidar_filename"]
        lidar["lidar_timestamps"][0] = r["lidar_timestamp"]
        lidar["dt_us"][0] = r["cam_timestamp"] - r["lidar_timestamp"]
        lidar["T_ego_lidar"] = calib_to_T_ego_cam(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])).tolist()
        lidar["T_ego0_ego"][0] = (
            np.linalg.inv(ego_pose_matrix(nusc.get("ego_pose", cam_sd["ego_pose_token"])))
            @ ego_pose_matrix(nusc.get("ego_pose", sd["ego_pose_token"]))
        ).tolist()
        if len(window) < N_FRAMES:
            extend_past_scene_end(nusc, frames[r["scene_name"]], r, cams[-1], trajs[-1], lidar)
        lidars.append(lidar)

    out.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(manifest_path, manifest)
    for name, entries in (("cam", cams), ("traj", trajs), ("lidar", lidars)):
        _write_json_atomic(out / f"nuscenes_clips_val_{name}.json", entries)
    _write_json_atomic(out / "scene_cam_frames.json", {
        name: [f["filename"] for f in frames[name]] for name in sorted(lidar_frames)})
    _link_conditions_and_captions(rows, out, val_root)
    grid_dir = out / ".precomputed/lidar_grid"
    grid_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        # Joint generation reads dimensions/scale only. No GT LiDAR latent exists here.
        torch.save({"num_frames": 8, "height": 8, "width": 32, "lidar_scale": 1.0,
                    "metadata_only": True}, grid_dir / f"{r['stem']}.pt")
    (out / "stems.txt").write_text("".join(r["stem"] + "\n" for r in rows))
    if all_keyframes:
        print(f"[selection] all {manifest['count']} val keyframes, {manifest['full_clip_count']} with 57 real "
              f"frames, SHA256={manifest['selection_sha256']}", flush=True)
        return
    print(f"[selection] {count}/{manifest['eligible_count']} eligible keyframes, seed={seed}, "
          f"SHA256={manifest['selection_sha256']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes"))
    p.add_argument("--val_root", type=Path, default=Path("data/nuscenes_clips"))
    p.add_argument("--out_root", type=Path, required=True, help="New dataset root, containing val/")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--phase", choices=["json", "mp4", "all"], default="json")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--all_keyframes", action="store_true",
                   help="Every val keyframe (no sampling, --count/--seed ignored); tails past the scene end "
                        "are CTRV-extrapolated poses with the last real image repeated")
    args = p.parse_args()
    out = args.out_root.expanduser().resolve() / "val"
    if out == args.val_root.expanduser().resolve() / "val":
        p.error("Use a separate dataset root, not the existing validation tree")
    if not 0 <= args.shard_idx < args.num_shards:
        p.error("Require 0 <= shard_idx < num_shards")
    if args.phase in {"json", "all"}:
        prepare_json(args.dataroot, out, args.val_root.expanduser(), args.count, args.seed,
                     all_keyframes=args.all_keyframes)
    if args.phase in {"mp4", "all"}:
        from build_vista_segments import build_mp4s
        manifest = json.loads((out / "selection.json").read_text())
        if args.all_keyframes:
            if manifest.get("sampling") != ALL_SAMPLING:
                p.error("The saved selection is not the all-keyframes population")
        elif (manifest["count"], manifest["selection_seed"]) != (args.count, args.seed):
            p.error("The saved selection does not match count/seed")
        _, failed = build_mp4s(manifest["rows"], args.dataroot, out,
                               num_shards=args.num_shards, shard_idx=args.shard_idx)
        if failed:
            raise SystemExit(f"{failed} GT clips could not be written")


if __name__ == "__main__":
    main()
