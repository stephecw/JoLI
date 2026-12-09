"""Waymo Open Dataset val clips for the trajectory-control evaluation (MAD, arXiv:2601.09452, Table 3).

User decisions (2026-09-17): WOD perception v1.4.3 **validation** split (202 segments of ~19.7 s),
**808 clips** = 4 non-overlapping windows of 57 frames at 12 fps (4.667 s) per segment; the reference
trajectory is **Waymo's own pose**, the camera geometry **Waymo's calibration**; the LiDAR branch of the
generator gets the **PhysicalAI 128-beam table, column 0 forward, at the position of Waymo's top LiDAR**.

Conventions (see ``src/waymo_io.py`` for the dataset side):
* 57 instants ``t_k = t_0 + k/12 s``, ``t_0`` = ``pose_timestamp`` of a real FRONT image (the i2v frame).
  Waymo's FRONT camera runs at 10 Hz, so the poses at ``t_k`` are interpolated between the image poses
  (linear position, spherical rotation) and the 12 fps mp4 repeats the nearest real image (it only
  serves the i2v latent of frame 0 and the captioner). The windows are spread evenly over the segment.
* Images: lens distortion removed with Waymo's OpenCV coefficients, same K; then rows 80..1199 kept
  -> 1920x1120, the exact 768x448 aspect, so the generator's crop-cover is a pure x0.4 resize.
  ``cam_intrinsics`` is that K with ``c_v - 80`` and ``src_hw = [1120, 1920]``.
* ``T_ego_cam``: camera -> vehicle with OpenCV camera axes (Waymo's extrinsic is in x-forward camera
  axes). ``T_ego0_ego(t)`` = inv(vehicle pose at t_0) @ vehicle pose at t: nuScenes ego convention.
* LiDAR manifest: ``T_ego_lidar`` = identity rotation (PAI range images have column 0 forward) at Waymo's
  top-LiDAR translation; the LiDAR is sampled at the camera instants (``dt_us`` = 0).
* A second tree ``val_10hz/`` holds the SAME windows as native 10 Hz real frames (no repeat), with their
  exact instants, for the extractor passes on the real footage (OccAny+ / MapAnything floors).

Phases (``--phase index,clips,manifests,gate``; every phase is idempotent):
  index      scan the 202 tfrecords (8 processes, ~5 min) -> <out-root>/waymo_val_index.json (+ stems list)
  clips      decode, undistort, crop, write val/<stem>.mp4 (57 f, 12 fps) and val_10hz/<stem>.mp4
             (native frames, 10 fps), h264 crf 18; shardable (--num_shards/--shard_idx) and --workers
  manifests  cam / traj / lidar JSONs of val/, traj JSON of val_10hz/, .precomputed/lidar_grid_stub/
  gate       checks: windows, projection of Waymo's 3D boxes vs its own 2D projections, pose vs
             image velocity, mp4 frame counts, raxel sanity on two clips; PASS writes <out-root>/.waymo_clips_done

``--protocol mad100`` (user decisions 2026-09-30, MAD authors' Waymo protocol): the **100 segments with the most
vehicles** in the FRONT camera (TYPE_VEHICLE boxes of ``projected_lidar_labels`` per FRONT image, averaged over the
segment), cut into **sliding windows at the nuScenes stride of 21 frames** (ideal start every 21/12 s, snapped to the
nearest real FRONT image) -> 9 windows per segment, 900 clips, under a separate root ``waymo_clips_mad100`` with stems
``waymo-<segment>_clip1NN`` (never confused with the 808). The vehicle counts of all 202 segments are kept in the index.

Runs in the v3dpa venv (numpy, scipy, cv2, protobuf 6, imageio-ffmpeg). CPU only.
    python scripts/build_waymo_clips.py --phase index,clips,manifests,gate --workers 8
    python scripts/build_waymo_clips.py --protocol mad100 --phase index,manifests --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src import waymo_io as W  # noqa: E402

DEF_TFREC = W.WOD_ROOT / "validation"
DEF_OUT = Path("data/waymo_clips")
STEMS_TXT = REPO / "data/waymo_val_stems.txt"
STUB_DONOR = Path("data/ncore_clips/val/.precomputed/lidar_range_latents_vae_v2_mix")

FPS = 12.0
N_FRAMES = 57
WINDOW_S = (N_FRAMES - 1) / FPS            # 4.6667 s from the first to the last instant
N_WINDOWS = 4
STRIDE_FRAMES = 21                          # nuScenes eval stride (57-frame clips, 3 s overlap)
PROTOCOLS = {"808": {"out": "waymo_clips", "clip_offset": 0, "n_segments": 202},
             "mad100": {"out": "waymo_clips_mad100", "clip_offset": 100, "n_segments": 100}}
PROTOCOL = "808"                            # set by main(); read by the Pool workers (fork)
TYPE_VEHICLE = 1                            # Label.Type
CROP_TOP, CROP_H = 80, 1120                # 1920x1280 -> 1920x1120 (768x448 aspect)
WAYMO_HW = (1280, 1920)
CRF = 18
LIDAR_NOTE = ("PhysicalAI 128-beam elevation table (src/physicalai_lidar_ring_lut.npz), column 0 = vehicle "
              "forward, at the translation of Waymo's TOP LiDAR; LiDAR sampled at the camera instants "
              "(user decision 2026-09-17). Waymo's own LiDAR (64 beams, mounted ~148 deg yaw) is NOT used.")
TRAJ_CONVENTION = {"traj": "flat [x0,y0,...,xN-1,yN-1], meters, ego at frame 0, Vista convention: x=right, y=forward",
                   "traj_xyz_ego": "nuScenes ego convention: x=forward, y=left, z=up"}


def stem_of(segment: str, clip_idx: int) -> str:  # clip_idx already carries the protocol offset
    return f"waymo-{segment}_clip{clip_idx:03d}"


def write_json_atomic(path: Path, payload, indent=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=indent))
    tmp.replace(path)


# ── index ──────────────────────────────────────────────────────────────────────────────────────

def place_windows(ts: np.ndarray) -> list[int]:
    """Indices (into ``ts``) of the first image of N_WINDOWS non-overlapping windows spread evenly.

    Ideal starts split the free time equally before, between and after nothing: a_j = ts[0] +
    j (span - W) / (N-1). Each start is the real image nearest to a_j that keeps the window inside
    the span and after the previous window's last instant.
    """
    span = ts[-1] - ts[0]
    if span < N_WINDOWS * WINDOW_S:
        raise ValueError(f"segment span {span:.2f} s < {N_WINDOWS} x {WINDOW_S:.3f} s")
    starts, prev_end = [], -np.inf
    for j in range(N_WINDOWS):
        a = ts[0] + j * (span - WINDOW_S) / (N_WINDOWS - 1)
        ok = [i for i in np.argsort(np.abs(ts - a))
              if ts[i] + WINDOW_S <= ts[-1] + 1e-9 and ts[i] >= prev_end - 1e-9]
        if not ok:
            raise ValueError(f"no admissible start for window {j} (ideal {a - ts[0]:.2f} s)")
        starts.append(int(ok[0]))
        prev_end = ts[ok[0]] + WINDOW_S
    return starts


def place_windows_stride(ts: np.ndarray) -> list[int]:
    """Sliding windows: ideal start ts[0] + j * 21/12 s, snapped to the nearest real image that keeps the window
    inside the span and strictly after the previous start. As many windows as fit in the span."""
    step = STRIDE_FRAMES / FPS
    n = int(np.floor((ts[-1] - ts[0] - WINDOW_S) / step + 1e-9)) + 1
    starts = []
    for j in range(n):
        a = ts[0] + j * step
        ok = [i for i in np.argsort(np.abs(ts - a))
              if ts[i] + WINDOW_S <= ts[-1] + 1e-9 and (not starts or i > starts[-1])]
        if not ok:
            raise ValueError(f"no admissible start for window {j} (ideal {a - ts[0]:.2f} s)")
        starts.append(int(ok[0]))
    return starts


def count_vehicles_front(path: Path) -> dict:
    """TYPE_VEHICLE boxes of Waymo's lidar labels projected into the FRONT camera, per record."""
    per = []
    stats = None
    for k, fr in enumerate(W.iter_frames(path)):
        if k == 0:
            stats = {int(o.type): int(o.count) for o in fr.context.stats.camera_object_counts}
        per.append(sum(1 for cl in fr.projected_lidar_labels if cl.name == W.CAMERA_FRONT
                       for lab in cl.labels if lab.type == TYPE_VEHICLE))
    per = np.array(per, dtype=np.float64)
    return {"vehicles_front_per_image": float(per.mean()), "vehicles_front_max": int(per.max()),
            "camera_object_counts_vehicle": stats.get(TYPE_VEHICLE) if stats else None}


def index_segment(path: Path, official_starts=None) -> dict:
    seg = W.scan_segment(path)
    recs = [r for r in seg["records"] if "pose_ts" in r]
    rec_idx = np.array([r["record"] for r in recs])
    ts = np.array([r["pose_ts"] for r in recs])
    poses = np.stack([r["pose"] for r in recs])
    vel = np.array([r["velocity"] for r in recs])
    cam, top = seg["camera"], seg["laser_top"]
    clips = []
    mad = PROTOCOL == "mad100"
    off = PROTOCOLS[PROTOCOL]["clip_offset"]
    if official_starts is None:
        starts = list(enumerate(place_windows_stride(ts) if mad else place_windows(ts), start=off))
    else:
        # Orbis names JPEGs by Frame.timestamp_micros. Resolve the exact record,
        # then use that image's pose_timestamp for geometry (never conflate the two).
        by_frame_ts = {r["frame_ts_us"]: i for i, r in enumerate(recs)}
        starts = [(int(row["index"]) + 200, by_frame_ts[int(row["timestamp_us"])])
                  for row in official_starts]
    for c, s in starts:
        if ts[s] + WINDOW_S > ts[-1] + 1e-9:
            raise ValueError(f"{path}: incomplete 57-frame window at record {rec_idx[s]}")
        t = ts[s] + np.arange(N_FRAMES) / FPS
        rel = W.relative_to_first(W.interpolate_poses(ts, poses, t))
        nearest = [int(rec_idx[np.argmin(np.abs(ts - tk))]) for tk in t]
        last = int(np.searchsorted(ts, t[-1] - 1e-9))          # first image at or after the last instant
        nat = np.arange(s, last + 1)
        rel_nat = W.relative_to_first(poses[nat])
        xyz = rel[:, :3, 3]
        clips.append({
            "stem": stem_of(seg["name"], c), "clip_idx": c, "start_record": int(rec_idx[s]),
            "t0_s": float(ts[s]), "nearest_records": nearest,
            "native_records": [int(x) for x in rec_idx[nat]], "native_dt_s": (ts[nat] - ts[s]).tolist(),
            "T_ego0_ego": np.round(rel, 9).tolist(), "T_ego0_ego_native": np.round(rel_nat, 9).tolist(),
            "path_length_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
            "speed0_mps_image_velocity": float(np.linalg.norm(vel[s])),
        })
    return {"segment": seg["name"], "tfrecord": seg["tfrecord"], "time_of_day": seg["time_of_day"],
            "location": seg["location"], "weather": seg["weather"], "n_records": len(seg["records"]),
            "n_front_images": len(recs), "span_s": float(ts[-1] - ts[0]),
            "K": cam["K"].tolist(), "dist": cam["dist"].tolist(), "wh": list(cam["wh"]),
            "extrinsic_waymo": cam["extrinsic_waymo"].tolist(),
            "rolling_shutter_direction": cam["rolling_shutter_direction"],
            "top_lidar_extrinsic": top["extrinsic"].tolist(),
            "top_lidar_inclination_deg": [float(np.degrees(top["beam_inclinations_rad"].min())),
                                          float(np.degrees(top["beam_inclinations_rad"].max())),
                                          int(top["beam_inclinations_rad"].size)],
            **(count_vehicles_front(path) if mad else {}),
            "clips": clips}


def phase_index(args) -> None:
    out = args.out_root / "waymo_val_index.json"
    if out.exists() and not args.force:
        print(f"[index] {out} exists — skip (--force to rebuild)")
        return
    files = sorted(args.tfrecord_dir.glob("*.tfrecord"))
    assert len(files) == 202, f"expected the 202 WOD v1.4.3 validation tfrecords, found {len(files)}"
    with Pool(args.workers) as p:
        segs = p.map(index_segment, files, chunksize=1)
    extra = {"protocol": PROTOCOL}
    if PROTOCOL == "mad100":
        ranked = sorted(segs, key=lambda s: (-s["vehicles_front_per_image"], s["segment"]))
        extra.update(stride_frames=STRIDE_FRAMES, selection="top 100 of 202 by mean TYPE_VEHICLE boxes projected "
                     "in FRONT per image (ties: segment name)",
                     vehicle_counts_all=[{"segment": s["segment"], "rank": r,
                                          "vehicles_front_per_image": s["vehicles_front_per_image"],
                                          "vehicles_front_max": s["vehicles_front_max"],
                                          "camera_object_counts_vehicle": s["camera_object_counts_vehicle"]}
                                         for r, s in enumerate(ranked)])
        segs = sorted(ranked[:PROTOCOLS["mad100"]["n_segments"]], key=lambda s: s["tfrecord"])
        print(f"[index] vehicles/FRONT image: kept >= {ranked[99]['vehicles_front_per_image']:.2f} "
              f"(max {ranked[0]['vehicles_front_per_image']:.2f}); dropped <= {ranked[100]['vehicles_front_per_image']:.2f}")
    n = sum(len(s["clips"]) for s in segs)
    write_json_atomic(out, {"source": str(args.tfrecord_dir), "fps": FPS, "num_frames": N_FRAMES,
                            "windows_per_segment": sorted({len(s["clips"]) for s in segs}),
                            "crop_top": CROP_TOP, "crop_h": CROP_H, **extra, "segments": segs})
    stems_txt = STEMS_TXT if PROTOCOL == "808" else REPO / f"data/waymo_val_{PROTOCOL}_stems.txt"
    stems_txt.parent.mkdir(parents=True, exist_ok=True)
    stems_txt.write_text("".join(c["stem"] + "\n" for s in segs for c in s["clips"]))
    lens = np.array([c["path_length_m"] for s in segs for c in s["clips"]])
    print(f"[index] {len(segs)} segments, {n} clips -> {out}; path length median {np.median(lens):.1f} m, "
          f"max {lens.max():.1f} m, {(lens < 1).sum()} clips under 1 m")


def load_index(args) -> dict:
    return json.load(open(args.out_root / "waymo_val_index.json"))


# ── clips ──────────────────────────────────────────────────────────────────────────────────────

def _ffmpeg(out_tmp: Path, fps: float, w: int, h: int) -> subprocess.Popen:
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF), "-pix_fmt", "yuv420p",
           "-threads", "2", "-movflags", "+faststart", str(out_tmp)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _n_frames(path: Path) -> int:
    import imageio_ffmpeg
    return int(imageio_ffmpeg.count_frames_and_secs(str(path))[0])


def build_segment_clips(job) -> str:
    seg, tfrec_dir, out_root = job
    todo = []
    for c in seg["clips"]:
        for sub, n in (("val", N_FRAMES), ("val_10hz", len(c["native_records"]))):
            dst = out_root / sub / f"{c['stem']}.mp4"
            if not (dst.exists() and dst.stat().st_size > 0):
                todo.append((c, sub, n, dst))
    if not todo:
        return f"{seg['segment']}: done already"
    K, dist = np.array(seg["K"]), np.array(seg["dist"])
    need = set()
    for c, sub, _, _ in todo:
        need.update(c["nearest_records"] if sub == "val" else c["native_records"])
    # Stream in file order: open one encoder per output, write a record as soon as it is decoded.
    procs = {}
    for c, sub, n, dst in todo:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # one temporary per writer: two jobs that ever write the same clip cannot interleave one file, the last
        # complete one wins through os.replace (leftovers of a killed writer are hidden and removed later)
        tmp = dst.with_name(f".{dst.stem}.{os.uname().nodename}_{os.getpid()}.part.mp4")
        order = c["nearest_records"] if sub == "val" else c["native_records"]
        procs[(c["stem"], sub)] = {"p": _ffmpeg(tmp, FPS if sub == "val" else 10.0, WAYMO_HW[1], CROP_H),
                                   "order": list(order), "pos": 0, "tmp": tmp, "dst": dst, "n": n}
    import cv2
    remaining = set(need)
    for k, fr in enumerate(W.iter_frames(tfrec_dir / seg["tfrecord"])):
        if k not in remaining:
            continue
        im = W.camera_image(fr, W.CAMERA_FRONT)
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(im.image, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert rgb.shape[:2] == WAYMO_HW, f"{seg['segment']} record {k}: {rgb.shape}"
        img = np.ascontiguousarray(W.undistort(rgb, K, dist)[CROP_TOP:CROP_TOP + CROP_H])
        buf = img.tobytes()
        for st in procs.values():
            while st["pos"] < len(st["order"]) and st["order"][st["pos"]] == k:
                st["p"].stdin.write(buf)
                st["pos"] += 1
        remaining.discard(k)
        if not remaining:
            break
    for st in procs.values():
        st["p"].stdin.close()
        if st["p"].wait() != 0 or st["pos"] != len(st["order"]):
            raise RuntimeError(f"{st['dst'].name}: ffmpeg failed or {st['pos']}/{len(st['order'])} frames written")
        got = _n_frames(st["tmp"])
        if got != st["n"]:
            raise RuntimeError(f"{st['dst'].name}: {got} frames in the mp4, expected {st['n']}")
        os.replace(st["tmp"], st["dst"])
    return f"{seg['segment']}: {len(procs)} mp4 written"


def phase_clips(args) -> None:
    idx = load_index(args)
    segs = idx["segments"][args.shard_idx::args.num_shards]
    jobs = [(s, args.tfrecord_dir, args.out_root) for s in segs]
    print(f"[clips] shard {args.shard_idx}/{args.num_shards}: {len(jobs)} segments, {args.workers} workers")
    with Pool(args.workers) as p:
        for i, msg in enumerate(p.imap_unordered(build_segment_clips, jobs), 1):
            print(f"[clips] {i}/{len(jobs)} {msg}", flush=True)


# ── manifests ──────────────────────────────────────────────────────────────────────────────────

def _traj_fields(T_ego0_ego: np.ndarray) -> dict:
    xyz = T_ego0_ego[:, :3, 3]
    return {"traj": np.stack([-xyz[:, 1], xyz[:, 0]], 1).reshape(-1).tolist(),
            "traj_xyz_ego": xyz.tolist(), "yaw_ego": W.yaw_of(T_ego0_ego).tolist()}


def phase_manifests(args) -> None:
    idx = load_index(args)
    cams, trajs, lidars, trajs10, dataset_stems = [], [], [], [], []
    for seg in idx["segments"]:
        K = np.array(seg["K"])
        K_crop = K.copy()
        K_crop[1, 2] -= CROP_TOP
        T_ego_cam = W.opencv_T_vehicle_cam(np.array(seg["extrinsic_waymo"]))
        T_top = np.array(seg["top_lidar_extrinsic"])
        T_ego_lidar = np.eye(4)
        T_ego_lidar[:3, 3] = T_top[:3, 3]
        scene = f"waymo-{seg['segment']}"
        for c in seg["clips"]:
            rel = np.array(c["T_ego0_ego"])
            common = {"scene_name": scene, "clip_idx": c["clip_idx"], "dataset": "waymo"}
            cams.append({**common, "mp4": f"val/{c['stem']}.mp4", "num_frames": N_FRAMES,
                         "cam_intrinsics": K_crop.tolist(), "src_hw": [CROP_H, WAYMO_HW[1]],
                         "src_hw_native": list(WAYMO_HW), "crop_top_px": CROP_TOP,
                         "distortion_removed_k1k2p1p2k3": seg["dist"], "T_ego_cam": T_ego_cam.tolist(),
                         "T_ego0_ego": rel.tolist(), "segment": seg["segment"],
                         "start_record": c["start_record"], "t0_s": c["t0_s"]})
            trajs.append({**common, "frames": [f"{scene}#{r}" for r in c["nearest_records"]],
                          "mp4": f"val/{c['stem']}.mp4", "num_frames": N_FRAMES,
                          "timestamps_us": [int(round((c["t0_s"] + k / FPS) * 1e6)) for k in range(N_FRAMES)],
                          "dt_from_start_s": [k / FPS for k in range(N_FRAMES)],
                          **_traj_fields(rel), "traj_convention": TRAJ_CONVENTION,
                          "pose_source": "Waymo CameraImage(FRONT).pose at pose_timestamp, interpolated at t0 + k/12 s"})
            lidars.append({**common, "num_frames": N_FRAMES, "T_ego_lidar": T_ego_lidar.tolist(),
                           "T_ego0_ego": rel.tolist(), "dt_us": [0] * N_FRAMES, "lidar_geometry": LIDAR_NOTE})
            rel10 = np.array(c["T_ego0_ego_native"])
            trajs10.append({**common, "frames": [f"{scene}#{r}" for r in c["native_records"]],
                            "mp4": f"val_10hz/{c['stem']}.mp4", "num_frames": len(c["native_records"]),
                            "timestamps_us": [int(round((c["t0_s"] + d) * 1e6)) for d in c["native_dt_s"]],
                            "dt_from_start_s": c["native_dt_s"], **_traj_fields(rel10),
                            "traj_convention": TRAJ_CONVENTION,
                            "pose_source": "Waymo CameraImage(FRONT).pose at pose_timestamp, native 10 Hz images"})
            dataset_stems.append(c["stem"])
    val, val10 = args.out_root / "val", args.out_root / "val_10hz"
    write_json_atomic(val / "waymo_clips_val_cam.json", cams)
    write_json_atomic(val / "waymo_clips_val_traj.json", trajs)
    write_json_atomic(val / "waymo_clips_val_lidar.json", lidars)
    write_json_atomic(val10 / "waymo_clips_val_10hz_traj.json", trajs10)
    donors = sorted(STUB_DONOR.glob("*.pt"))
    assert donors, f"no LiDAR latent under {STUB_DONOR} to serve as grid stub"
    stub = val / ".precomputed" / "lidar_grid_stub"
    stub.mkdir(parents=True, exist_ok=True)
    for s in dataset_stems:
        dst = stub / f"{s}.pt"
        if not (dst.is_symlink() or dst.exists()):
            dst.symlink_to(donors[0].resolve())
    (stub / "README.txt").write_text(
        f"NOT LiDAR data. Every file is a symlink to {donors[0]}.\n"
        "generate_val_dual.py reads one LiDAR latent per shard only to learn the token grid (8, 8, 32);\n"
        "under --no_lidar_output the values are never used. Valid for RGB-only evaluation ONLY.\n")
    print(f"[manifests] {len(cams)} clips -> {val} (cam/traj/lidar) and {val10} (10 Hz traj); stub -> {donors[0].name}")


# ── gate ───────────────────────────────────────────────────────────────────────────────────────

def _projection_gate(path: Path, every: int = 20) -> tuple[float, float, int]:
    dc, ious = [], []
    for k, fr in enumerate(W.iter_frames(path)):
        if k % every:
            continue
        cal = W.camera_calibration(fr)
        T = W.opencv_T_vehicle_cam(cal["extrinsic_waymo"])
        w, h = cal["wh"]
        proj = {lab.id: lab.box for cl in fr.projected_lidar_labels if cl.name == W.CAMERA_FRONT for lab in cl.labels}
        for lab in fr.laser_labels:
            b = proj.get(lab.id + "_FRONT")
            if b is None:
                continue
            uv, z = W.project_points(W.box_corners(lab.box), T, cal["K"], cal["dist"])
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            if (z < 2).any() or x0 < 0 or y0 < 0 or x1 > w - 1 or y1 > h - 1:
                continue
            bx0, bx1, by0, by1 = b.center_x - b.length / 2, b.center_x + b.length / 2, \
                b.center_y - b.width / 2, b.center_y + b.width / 2
            inter = max(0, min(x1, bx1) - max(x0, bx0)) * max(0, min(y1, by1) - max(y0, by0))
            ious.append(inter / ((x1 - x0) * (y1 - y0) + b.length * b.width - inter))
            dc.append(np.hypot((x0 + x1) / 2 - b.center_x, (y0 + y1) / 2 - b.center_y))
    return float(np.median(dc)), float(np.median(ious)), len(dc)


def phase_gate(args) -> None:
    idx = load_index(args)
    segs = idx["segments"]
    ok = True
    clips = [c for s in segs for c in s["clips"]]
    # 1. windows
    n_per = {len(s["clips"]) for s in segs}
    overlap = sum(1 for s in segs for a, b in zip(s["clips"], s["clips"][1:])
                  if b["t0_s"] < a["t0_s"] + WINDOW_S - 1e-9)
    print(f"[gate] windows: {len(segs)} segments, {len(clips)} clips, per segment {sorted(n_per)}, overlaps {overlap}")
    if PROTOCOL == "mad100":
        gaps = np.array([b["t0_s"] - a["t0_s"] for s in segs for a, b in zip(s["clips"], s["clips"][1:])])
        print(f"[gate] start spacing (ideal {STRIDE_FRAMES / FPS:.3f} s): min {gaps.min():.3f}, median "
              f"{np.median(gaps):.3f}, max {gaps.max():.3f} s")
        ok &= len(segs) == 100 and n_per == {9} and abs(np.median(gaps) - STRIDE_FRAMES / FPS) < 0.06 \
            and gaps.min() > 0.05
    else:
        ok &= len(segs) == 202 and len(clips) == 808 and n_per == {N_WINDOWS} and overlap == 0
    # 2. poses: frame 0 identity, speed over the first 0.5 s vs the image velocity (same sensor pose stream)
    worst = max(np.abs(np.array(c["T_ego0_ego"][0]) - np.eye(4)).max() for c in clips)
    ratio = []
    for c in clips:
        v_img = c["speed0_mps_image_velocity"]
        if v_img > 3:
            xyz = np.array(c["T_ego0_ego"])[:, :3, 3]
            ratio.append(np.linalg.norm(xyz[6] - xyz[0]) / (6 / FPS) / v_img)
    ratio = np.array(ratio)
    print(f"[gate] poses: max |T_ego0_ego[0] - I| {worst:.2e}; speed(first 0.5 s)/|image velocity| on "
          f"{len(ratio)} moving clips: median {np.median(ratio):.4f}, p5 {np.percentile(ratio, 5):.3f}, "
          f"p95 {np.percentile(ratio, 95):.3f}")
    ok &= worst < 1e-6 and abs(np.median(ratio) - 1) < 0.02
    # 3. camera conventions against Waymo's own projection of its 3D boxes
    for i in sorted({i % len(segs) for i in args.gate_segments}):
        dc, iou, n = _projection_gate(args.tfrecord_dir / segs[i]["tfrecord"])
        print(f"[gate] projection {segs[i]['segment']}: {n} boxes, centre offset median {dc:.2f} px, IoU median {iou:.3f}")
        ok &= n > 20 and dc < 3 and iou > 0.9
    # 4. undistortion displacement on the kept rows
    off = [W.undistort_source_offset_px(np.array(s["K"]), np.array(s["dist"]), tuple(s["wh"]), CROP_TOP, CROP_H)
           for s in segs[:: max(1, len(segs) // 10)]]
    print(f"[gate] undistortion (1920 px wide): max displacement {max(o['max_px'] for o in off):.1f} px, "
          f"p99 {max(o['p99_px'] for o in off):.1f} px, border pixels read outside the sensor "
          f"{100 * max(o['outside_frac'] for o in off):.3f} %")
    # 5. mp4 frame counts (a sample) + completeness
    missing = [c["stem"] for c in clips for sub in ("val", "val_10hz")
               if not (args.out_root / sub / f"{c['stem']}.mp4").exists()]
    print(f"[gate] mp4 present: {2 * len(clips) - len(missing)}/{2 * len(clips)}")
    if not missing:
        rng = np.random.default_rng(0)
        for c in rng.choice(clips, size=min(12, len(clips)), replace=False):
            n57 = _n_frames(args.out_root / "val" / f"{c['stem']}.mp4")
            n10 = _n_frames(args.out_root / "val_10hz" / f"{c['stem']}.mp4")
            if n57 != N_FRAMES or n10 != len(c["native_records"]):
                print(f"[gate] frame count mismatch {c['stem']}: {n57} / {n10}")
                ok = False
        print("[gate] frame counts checked on 12 random clips")
    ok &= not missing
    # 6. raxel sanity on two clips (CPU): centre ray along +x_ego, o(0) = camera position
    cam_json = args.out_root / "val" / "waymo_clips_val_cam.json"
    if cam_json.exists():
        import torch
        from src.raxel import compute_raxel_for_entry
        entries = json.load(open(cam_json))
        for e in (entries[0], entries[len(entries) // 2]):
            r = compute_raxel_for_entry(e, 448, 768)          # (T,3,H,W) = d + o
            r = r.numpy() if isinstance(r, torch.Tensor) else np.asarray(r)
            o0 = np.array(e["T_ego_cam"])[:3, 3]
            K = np.array(e["cam_intrinsics"]) * np.array([[0.4], [0.4], [1]])
            u, v = int(K[0, 2]), int(K[1, 2])
            d0 = r[0, :, v, u] - o0
            print(f"[gate] raxel {e['scene_name'][:30]}.._clip{e['clip_idx']:03d}: shape {r.shape}, finite "
                  f"{np.isfinite(r).all()}, |d|={np.linalg.norm(d0):.4f}, principal-point ray {np.round(d0, 3)}")
            ok &= r.shape == (N_FRAMES, 3, 448, 768) and np.isfinite(r).all() and d0[0] > 0.99
    print("[gate] " + ("PASS" if ok else "FAIL"))
    marker = args.out_root / ".waymo_clips_done"
    if not ok:
        marker.unlink(missing_ok=True)
        sys.exit(1)
    from datetime import datetime
    marker.write_text(datetime.now().isoformat(timespec="seconds") + "\n")   # read by jobs/build_waymo_segments.sh


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", default="index,clips,manifests,gate")
    p.add_argument("--tfrecord_dir", type=Path, default=DEF_TFREC)
    p.add_argument("--protocol", choices=sorted(PROTOCOLS), default="808")
    p.add_argument("--out_root", type=Path, default=None, help="default data/<protocol root>")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--gate_segments", type=int, nargs="*", default=[0, 57, 131, 190])
    p.add_argument("--force", action="store_true", help="rebuild the index even if it exists")
    args = p.parse_args()
    global PROTOCOL
    PROTOCOL = args.protocol
    if args.out_root is None:
        args.out_root = DEF_OUT.parent / PROTOCOLS[PROTOCOL]["out"]
    phases = args.phase.split(",")
    for ph, fn in (("index", phase_index), ("clips", phase_clips), ("manifests", phase_manifests),
                   ("gate", phase_gate)):
        if ph in phases:
            fn(args)


if __name__ == "__main__":
    main()
