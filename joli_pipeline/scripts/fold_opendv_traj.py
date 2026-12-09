"""Fold the OccAny+ pseudo-labels of the OpenDV val clips into the dataset tree.

OpenDV has no ego poses and no camera calibration. Both come from OccAny+ (user decision,
2026-09-07): the poses from `jobs/extract_traj_gt.sh --dataset opendv` (57 frames), the intrinsics
from a short second pass of the same extractor (`--write-intrinsics --max-frames 8`; the focal is
estimated per frame from OccAny's ray map, so a few frames are enough). This script turns those two
outputs into the manifests every downstream script already consumes, in the layout of the `vista`
tree, so `--dataset opendv` is the same gesture as `--dataset vista`.

Inputs
  traj_gt/gt_val_opendv.json                OccAny+ poses on the GT clips. ⚠ They were extracted with
                                            T_ego_cam = IDENTITY, so `traj_xyz_ego` there is in CAMERA
                                            axes (x right, y down, z forward) and `yaw_ego` is a roll,
                                            not a heading. This script is where that gets fixed.
  traj_gt/opendv_intrinsics*.json           the intrinsics pass (one file per GPU shard, globbed)
  <root>/val/opendv_clips_val_{traj,cam}.json  grid-only manifests (build_opendv_segments.py --phase json)
  data/opendv_val_clip_index.json           clip index (video_id, start_time_s, in_full)
  opendv_poses/captions/<video_id>.json     MAD's Qwen captions, keyed by frame index at 24 fps on the
                                            ORIGINAL video timeline (key 2160 = 90 s = discard_start)

Outputs (all in <root>/val/, written atomically)
  opendv_clips_val_cam.json     cam_intrinsics (native 1280x704, crop-cover adjusted), src_hw,
                                T_ego_cam (per clip, rotation only), T_ego0_ego (57 x 4x4)
  opendv_clips_val_traj.json    traj / traj_xyz_ego / yaw_ego in the nuScenes ego convention
                                (x forward, y left, z up) -- THE pseudo-GT the trajectory eval reads
  opendv_clips_val_lidar.json   T_ego_lidar (nuScenes LIDAR_TOP constant) + T_ego0_ego, so
                                precompute_ray_geom.py can build the LiDAR-branch rays (RRE only:
                                the LiDAR branch is never decoded on OpenDV)
  dataset.json                  [{caption, media_path}] (the former meta dict -> opendv_dataset_meta.json)
  opendv_clip_captions.json     stem -> {key_24fps, caption}, for traceability
  opendv_cam_estimates.json     per-video focal / pitch statistics (what was folded, and its spread)
  .precomputed/lidar_grid_stub/ symlinks to ONE real nuScenes LiDAR latent -- NOT LiDAR data, see the
                                vista tree's README (grid dims only)
  data/opendv_val_h25_only_stems.txt   the 5369 - 1348 complement (h25 clips NOT in the full set)

The ego frame (the only real decision in here)
  nuScenes gives a gravity-aligned ego frame and a fixed CAM_FRONT -> ego extrinsic. OpenDV gives a
  camera and nothing else, so the ego frame is DEFINED here, per clip, from the camera:
    1. axes: camera (x right, y down, z fwd) -> ego (x fwd, y left, z up), the constant R_axes;
    2. pitch: dashcams look a few degrees down, so in camera axes the whole trajectory drifts
       "downwards" (measured: +2.3 m of camera-y over 52 m on the 5369 clips, i.e. ~2.5 deg). One
       rotation about the camera x-axis per VIDEO (median over its moving clips) puts the mean
       motion in the ego horizontal plane, which is how a nuScenes trajectory looks (z ~ 0);
    3. yaw: the camera may be mounted a little off the driving axis; the initial heading of each
       clip (tangent over the first 0.5 s) is folded into that clip's T_ego_cam so that
       yaw_ego[0] == 0 and T_ego0_ego[0] == I exactly, as on nuScenes.
  T_ego_cam = R_z(-yaw0) @ R_axes @ R_x(pitch_video), rotation only (the camera IS the ego origin).
  The generated clips are then extracted with THIS per-clip T_ego_cam (--cam-json), so both sides of
  the ADE/FDE live in the same frame. Heading (yaw_ego) on the reference side is the trajectory
  tangent (the rotation from the identity pass is unusable); on the generated side it is OccAny's
  rotation. ADE/FDE compare positions and are consistent; AYE mixes the two heading definitions --
  read it with that caveat.

Intrinsics: OccAny's K is per clip at the working 518x294; a camera's focal is constant over a
video, so the per-VIDEO median (fx, fy, cx, cy) is folded, rescaled to the native 1280x704. Then the
generator's crop-cover (1280x704 -> 768x448 drops 5.7 % of the width) is folded too: `src_hw` is the
equivalent source crop (704 x 1207) and cx is shifted by half the dropped width, so
`scale_intrinsics(K, src_hw, (448, 768))` in raxel.py / ray_encoding.py is isotropic and exact.

Runs in the v3dpa venv (numpy only). CPU, seconds.

Usage:
    python scripts/fold_opendv_traj.py --self-test
    python scripts/fold_opendv_traj.py            # defaults = the paths above
    python scripts/fold_opendv_traj.py --check    # print the folded statistics, write nothing
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("data")

DEFAULT_ROOT = DATA_ROOT / "opendv_clips"
# Since 2026-09-12 (user decision) back to OccAny+ on the whole clip, no windows (the `trajv1` state):
# poses traj_gt/gt_val_opendv.json + the OccAny+ focal pass. MapAnything (2026-09-11 to 09-12) stays on
# disk: traj_gt/gt_val_opendv_mapanything.json, manifests *_mapanything.json (errors.md, implementations.md).
DEFAULT_POSES = REPO_ROOT / "traj_gt/gt_val_opendv.json"
DEFAULT_INTRINSICS_GLOB = str(REPO_ROOT / "traj_gt/opendv_intrinsics_shard*.json")
DEFAULT_INDEX = REPO_ROOT / "data/opendv_val_mad5k_clip_index.json"
DEFAULT_CAPTIONS_DIR = DATA_ROOT / "opendv_poses/captions"
DEFAULT_STUB_DONOR_DIR = DATA_ROOT / "nuscenes_clips/val/.precomputed/lidar_range_latents_vae_v2"
DEFAULT_H25_ONLY_STEMS = REPO_ROOT / "data/opendv_val_h25_only_stems.txt"

CAPTION_FPS = 24.0          # caption keys = frame index at 24 fps on the original timeline
POSE_FPS = 12.0
GEN_HW = (448, 768)         # the generator's grid (and the latents' resolution bucket)
MIN_MOVE_M = 5.0            # a clip must travel this far to vote for its video's pitch / heading
HEADING_WINDOW = 6          # frames (0.5 s) over which the initial heading is read
LOW_SPEED_M_PER_FRAME = 0.05  # below 0.6 m/s the tangent is noise: hold the previous yaw

# nuScenes LIDAR_TOP -> ego of the val clips (nuscenes_clips_val_lidar.json, constant over the set).
# Only used to place the LiDAR-branch rays of the RRE; no LiDAR is ever decoded on OpenDV.
NUSC_T_EGO_LIDAR = [
    [0.0020332717916885855, 0.9997040585673612, 0.02424172208749338, 0.943713],
    [-0.999980529778975, 0.0021756571533340183, -0.005848639064917931, 0.0],
    [-0.005899649886362862, -0.024229358222975846, 0.9996890178106995, 1.84023],
    [0.0, 0.0, 0.0, 1.0],
]

# camera (x right, y down, z fwd) -> ego (x fwd, y left, z up)
R_AXES = np.array([[0.0, 0.0, 1.0],
                   [-1.0, 0.0, 0.0],
                   [0.0, -1.0, 0.0]])

TRAJ_CONVENTION = {
    "traj": "flat [x0,y0,...,xN-1,yN-1], meters, ego at frame 0, "
            "Vista convention: x=right, y=forward",
    "traj_xyz_ego": "nuScenes ego convention: x=forward, y=left, z=up",
}


# ------------------------------------------------------------------ small geometry helpers ----

def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def se3(R: np.ndarray, t: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def stem_of(e: dict) -> str:
    return f"{e['scene_name']}_clip{int(e['clip_idx']):03d}"


def key_of(e: dict) -> tuple[str, int]:
    return e["scene_name"], int(e["clip_idx"])


def smooth_xy(xy: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred moving average along time, edges padded by replication."""
    if k <= 1 or len(xy) < k:
        return xy
    pad = k // 2
    padded = np.concatenate([np.repeat(xy[:1], pad, 0), xy, np.repeat(xy[-1:], pad, 0)], 0)
    ker = np.ones(k) / k
    return np.stack([np.convolve(padded[:, c], ker, mode="valid") for c in range(xy.shape[1])], 1)


def heading_series(xy_ego: np.ndarray) -> np.ndarray:
    """Tangent heading per frame (rad), held constant through low-speed stretches, yaw[0] := 0.

    The caller has already rotated the clip so that its initial heading is the ego x-axis, hence
    the first sample is 0 by construction and the series is continuous (unwrapped)."""
    v = np.gradient(smooth_xy(xy_ego), axis=0)
    speed = np.linalg.norm(v, axis=1)
    yaw = np.arctan2(v[:, 1], v[:, 0])
    yaw = np.unwrap(yaw)
    out = np.zeros_like(yaw)
    prev = 0.0
    for i in range(len(yaw)):
        if speed[i] >= LOW_SPEED_M_PER_FRAME:
            prev = yaw[i]
        out[i] = prev
    out -= out[0]
    return out


def initial_heading(xy_ego: np.ndarray) -> float | None:
    """Heading of the first HEADING_WINDOW frames (rad), None if the clip barely moves there."""
    d = xy_ego[min(HEADING_WINDOW, len(xy_ego) - 1)] - xy_ego[0]
    if np.linalg.norm(d) < HEADING_WINDOW * LOW_SPEED_M_PER_FRAME:
        return None
    return float(np.arctan2(d[1], d[0]))


def pitch_of_clip(xyz_cam: np.ndarray) -> float | None:
    """Rotation about the camera x-axis (rad) that makes the clip's net motion horizontal.

    In camera axes (y down, z forward) a camera looking DOWN sees the road-parallel motion with a
    positive y component; R_x(theta) with theta = atan2(dy, dz) sends (0, dy, dz) onto (0, 0, |d|)."""
    d = xyz_cam[-1] - xyz_cam[0]
    if np.linalg.norm(d) < MIN_MOVE_M:
        return None
    return float(np.arctan2(d[1], d[2]))


def cover_crop_intrinsics(K_native: np.ndarray, native_hw: tuple[int, int],
                          gen_hw: tuple[int, int] = GEN_HW) -> tuple[np.ndarray, list[int]]:
    """Fold the generator's resize-to-cover + centre-crop into (K, src_hw).

    The generator maps native (H, W) onto gen (h, w) by scaling with s = max(h/H, w/W) and
    centre-cropping the excess. The equivalent source rectangle is (h/s x w/s), centred; expressing
    K on THAT rectangle makes `scale_intrinsics(K, src_hw, gen_hw)` isotropic (sx == sy == s), i.e.
    the raxel / RRE rays then land on the pixels the model actually sees."""
    H, W = native_hw
    h, w = gen_hw
    s = max(h / H, w / W)
    crop_h, crop_w = h / s, w / s
    K = K_native.copy()
    K[0, 2] -= (W - crop_w) / 2.0
    K[1, 2] -= (H - crop_h) / 2.0
    return K, [int(round(crop_h)), int(round(crop_w))]


# ----------------------------------------------------------------------------- captions ----

def caption_for(captions: dict[int, str], start_time_s: float) -> tuple[int, str]:
    """The caption whose key (frame at 24 fps on the original timeline) is the last one at or
    before the clip start; the first caption if the clip starts before any key."""
    k_start = int(round(start_time_s * CAPTION_FPS))
    keys = sorted(captions)
    before = [k for k in keys if k <= k_start]
    k = before[-1] if before else keys[0]
    return k, captions[k]


# ---------------------------------------------------------------------------------- core ----

def fold(poses: list[dict], intr: dict[tuple[str, int], dict], traj_grid: list[dict],
         cam_grid: list[dict], index: dict, captions_dir: Path | None,
         verbose: bool = True, frozen_pitch: dict[str, float] | None = None) -> dict:
    """Pure function: returns the folded manifests + statistics. No I/O except reading captions.

    ``frozen_pitch`` (video -> pitch in radians, e.g. from a previous opendv_cam_estimates.json) replaces
    the per-video pitch estimate: re-folding after rebuilding a few clips then leaves every other clip's
    T_ego_cam, hence its raxels and ray geometry, bit-identical. The pitch that WOULD have been
    re-estimated is still reported (``pitch_shift_if_reestimated_deg``)."""
    by_key_pose = {key_of(e): e for e in poses}
    by_key_clip = {(c["scene"], int(c["clip_idx"])): c for c in index["clips"]}
    videos = index["videos"]

    # ---- 1. per-video pitch (camera mount), per-video intrinsics (camera) --------------------
    pitch_votes: dict[str, list[float]] = {}
    K_votes: dict[str, list[np.ndarray]] = {}
    work_hw_seen = set()
    for e in poses:
        xyz_cam = np.asarray(e["traj_xyz_ego"], dtype=np.float64)   # identity pass -> camera axes
        p = pitch_of_clip(xyz_cam)
        if p is not None:
            pitch_votes.setdefault(e["scene_name"], []).append(p)
        it = intr.get(key_of(e))
        if it is not None and it.get("intrinsics_work") is not None:
            K_votes.setdefault(e["scene_name"], []).append(np.asarray(it["intrinsics_work"]))
            work_hw_seen.add(tuple(it["work_hw"]))
    if len(work_hw_seen) > 1:
        raise SystemExit(f"[FATAL] intrinsics were estimated at several working sizes: {work_hw_seen}")
    if not work_hw_seen:
        raise SystemExit("[FATAL] no intrinsics found -- run the --write-intrinsics pass first")
    work_hw = next(iter(work_hw_seen))

    video_pitch = {v: float(np.median(p)) for v, p in pitch_votes.items()}
    video_K_work = {v: np.median(np.stack(ks), axis=0) for v, ks in K_votes.items()}
    missing_pitch = sorted(set(e["scene_name"] for e in poses) - set(video_pitch))
    missing_K = sorted(set(e["scene_name"] for e in poses) - set(video_K_work))
    if missing_K:
        raise SystemExit(f"[FATAL] videos without any intrinsics estimate: {missing_K}")
    for v in missing_pitch:
        video_pitch[v] = 0.0   # a video where nothing ever moves: no pitch evidence, keep the camera
    reestimated_pitch = dict(video_pitch)
    if frozen_pitch is not None:
        absent = sorted(set(video_pitch) - set(frozen_pitch))
        if absent:
            raise SystemExit(f"[FATAL] no frozen pitch for videos {absent}")
        video_pitch = {v: float(frozen_pitch[v]) for v in video_pitch}

    # ---- 2. per clip: ego frame, poses, intrinsics ---------------------------------------
    cam_out, traj_out, lidar_out, dataset_out, cap_out = [], [], [], [], {}
    native_hw = None
    n_static = n_no_heading = 0
    yaw0_deg, speeds, z_end = [], [], []
    caption_cache: dict[str, dict[int, str]] = {}
    for tg, cg in zip(traj_grid, cam_grid):
        k = key_of(tg)
        assert key_of(cg) == k, "traj/cam manifests out of order"
        e = by_key_pose.get(k)
        if e is None:
            raise SystemExit(f"[FATAL] no OccAny+ pose for {stem_of(tg)}")
        n = int(tg["num_frames"])
        xyz_cam = np.asarray(e["traj_xyz_ego"], dtype=np.float64)
        if xyz_cam.shape != (n, 3):
            raise SystemExit(f"[FATAL] {stem_of(tg)}: {xyz_cam.shape[0]} poses for {n} frames")
        video = tg["scene_name"]
        R_ec = R_AXES @ rot_x(video_pitch[video])           # camera -> pitch-corrected ego axes
        xyz_e = xyz_cam @ R_ec.T
        psi = initial_heading(xyz_e[:, :2])
        if psi is None:
            n_no_heading += 1
            psi = 0.0
        R_ec = rot_z(-psi) @ R_ec                            # initial heading := ego x-axis
        xyz_e = xyz_cam @ R_ec.T
        yaw = heading_series(xyz_e[:, :2])
        if np.linalg.norm(xyz_e[-1] - xyz_e[0]) < 1.0:
            n_static += 1
        T_ego0_ego = [se3(rot_z(float(yaw[t])), xyz_e[t]).tolist() for t in range(n)]
        assert np.allclose(T_ego0_ego[0], np.eye(4), atol=1e-12)
        yaw0_deg.append(np.degrees(psi))
        speeds.append(np.linalg.norm(xyz_e[-1, :2] - xyz_e[0, :2]) / ((n - 1) / POSE_FPS))
        z_end.append(xyz_e[-1, 2])

        # intrinsics: per-video median at the working size -> native -> crop-cover adjusted
        # The NATIVE size: once folded, `src_hw` holds the crop-cover rectangle (704 x 1207), and
        # re-folding from it scaled fx by 1207/1280 (-5.7 %) — caught by the re-fold gate, 2026-09-10.
        src_hw_in = cg.get("src_hw_native", cg["src_hw"])
        src_h, src_w = int(src_hw_in[0]), int(src_hw_in[1])
        native_hw = (src_h, src_w)
        wh, ww = work_hw
        S = np.diag([src_w / ww, src_h / wh, 1.0])
        K_native = S @ video_K_work[video]
        K_cc, src_hw_cc = cover_crop_intrinsics(K_native, (src_h, src_w))

        win_spec = (e.get("windows") or {}).get("spec")
        pose_source = ("OccAny+ pseudo-label" if not win_spec else
                       f"OccAny+ pseudo-label on windows {win_spec}, stitched by pose_chain.py")
        cam_out.append({
            **{kk: cg[kk] for kk in ("scene_name", "clip_idx", "mp4", "num_frames")},
            "cam_intrinsics": K_cc.tolist(),
            "src_hw": src_hw_cc,
            "cam_intrinsics_native": K_native.tolist(),
            "src_hw_native": [src_h, src_w],
            "T_ego_cam": se3(R_ec).tolist(),
            "T_ego0_ego": T_ego0_ego,
            "dataset": "opendv",
            "ego_frame": {"pitch_video_deg": float(np.degrees(video_pitch[video])),
                          "yaw0_deg": float(np.degrees(psi)),
                          "source": f"{pose_source} (fold_opendv_traj.py)"},
        })
        traj_flat = []
        for t in range(n):
            x, y = float(xyz_e[t, 0]), float(xyz_e[t, 1])
            traj_flat.extend([-y, x])                          # Vista: x=right, y=forward
        traj_out.append({
            **{kk: tg[kk] for kk in tg if kk not in ("traj", "traj_xyz_ego", "yaw_ego")},
            "traj": traj_flat,
            "traj_xyz_ego": xyz_e.tolist(),
            "yaw_ego": yaw.tolist(),
            "traj_convention": TRAJ_CONVENTION,
            "traj_source": (f"OccAny+ on the real clip (pseudo-label{', windows ' + win_spec + ' stitched' if win_spec else ''}), "
                            "ego frame per fold_opendv_traj.py"),
        })
        lidar_out.append({
            "scene_name": tg["scene_name"], "clip_idx": int(tg["clip_idx"]), "num_frames": n,
            "T_ego_lidar": NUSC_T_EGO_LIDAR, "T_ego0_ego": T_ego0_ego,
            "note": "NO LiDAR on OpenDV. T_ego_lidar is the nuScenes LIDAR_TOP extrinsic, used only "
                    "to place the LiDAR-branch RRE rays; the LiDAR stream is never decoded here.",
        })

        # caption
        stem = stem_of(tg)
        clip = by_key_clip[k]
        vid = videos[video]["video_id"]
        if captions_dir is not None:
            if vid not in caption_cache:
                raw = json.load(open(captions_dir / f"{vid}.json"))
                caption_cache[vid] = {int(kk): vv for kk, vv in raw.items()}
            ck, ctext = caption_for(caption_cache[vid], float(clip["start_time_s"]))
        else:
            ck, ctext = -1, ""
        dataset_out.append({"caption": ctext, "media_path": f"{stem}.mp4"})
        cap_out[stem] = {"video_id": vid, "key_24fps": ck,
                         "caption_time_s": ck / CAPTION_FPS, "clip_start_s": clip["start_time_s"],
                         "caption": ctext}

    stats = {
        "n_clips": len(cam_out),
        "n_clips_from_windows": sum(1 for e in poses if (e.get("windows") or {}).get("spec")),
        "pitch_frozen": frozen_pitch is not None,
        "pitch_shift_if_reestimated_deg": {
            v: float(np.degrees(reestimated_pitch[v] - video_pitch[v])) for v in sorted(video_pitch)},
        "work_hw": list(work_hw),
        "native_hw": list(native_hw) if native_hw else None,
        "n_static_clips(<1m)": n_static,
        "n_clips_without_initial_heading": n_no_heading,
        "videos_without_pitch_evidence": missing_pitch,
        "per_video": {
            v: {
                "pitch_deg": float(np.degrees(video_pitch[v])),
                "n_pitch_votes": len(pitch_votes.get(v, [])),
                "pitch_vote_std_deg": float(np.degrees(np.std(pitch_votes[v]))) if v in pitch_votes else None,
                "fx_work": float(video_K_work[v][0, 0]), "fy_work": float(video_K_work[v][1, 1]),
                "cx_work": float(video_K_work[v][0, 2]), "cy_work": float(video_K_work[v][1, 2]),
                "fx_over_W": float(video_K_work[v][0, 0] / work_hw[1]),
                "hfov_deg": float(np.degrees(2 * np.arctan(work_hw[1] / (2 * video_K_work[v][0, 0])))),
                "fx_vote_std_rel": float(np.std([k[0, 0] for k in K_votes[v]]) / video_K_work[v][0, 0]),
                "n_K_votes": len(K_votes[v]),
            } for v in sorted(video_K_work)
        },
        "yaw0_abs_deg_median": float(np.median(np.abs(yaw0_deg))),
        "yaw0_abs_deg_p90": float(np.percentile(np.abs(yaw0_deg), 90)),
        "mean_speed_mps_median": float(np.median(speeds)),
        "z_end_m_median": float(np.median(z_end)),
        "z_end_m_abs_p90": float(np.percentile(np.abs(z_end), 90)),
    }
    if verbose:
        print(f"[fold] {stats['n_clips']} clips, work {work_hw} -> native {native_hw}")
        print(f"[fold] static clips {n_static}, no initial heading {n_no_heading}, "
              f"videos w/o pitch evidence {missing_pitch}")
        print(f"[fold] |yaw0| median {stats['yaw0_abs_deg_median']:.2f} deg (p90 "
              f"{stats['yaw0_abs_deg_p90']:.2f}); speed median {stats['mean_speed_mps_median']:.1f} m/s; "
              f"z_end median {stats['z_end_m_median']:+.2f} m (|z| p90 {stats['z_end_m_abs_p90']:.2f})")
        for v, st in stats["per_video"].items():
            print(f"   {v}: pitch {st['pitch_deg']:+5.2f} deg ({st['n_pitch_votes']} votes, "
                  f"std {st['pitch_vote_std_deg'] or 0:.2f}) | fx/W {st['fx_over_W']:.3f} "
                  f"(HFOV {st['hfov_deg']:.1f} deg, rel std {st['fx_vote_std_rel']:.3f}, "
                  f"{st['n_K_votes']} votes)")
    return {"cam": cam_out, "traj": traj_out, "lidar": lidar_out, "dataset": dataset_out,
            "captions": cap_out, "stats": stats}


# ------------------------------------------------------------------------------------ I/O ----

def write_json_atomic(path: Path, payload, indent=None) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=indent))
    tmp.replace(path)


def link_lidar_grid_stub(stems: list[str], pre: Path, donor_dir: Path) -> None:
    donors = sorted(p.name for p in donor_dir.glob("*.pt"))
    if not donors:
        raise SystemExit(f"[FATAL] no donor LiDAR latent under {donor_dir}")
    donor = (donor_dir / donors[0]).resolve()
    dst_dir = pre / "lidar_grid_stub"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for s in stems:
        dst = dst_dir / f"{s}.pt"
        if not (dst.is_symlink() or dst.exists()):
            dst.symlink_to(donor)
    (dst_dir / "README.txt").write_text(
        "NOT LiDAR data. Every file is a symlink to " + str(donor) + ".\n"
        "generate_val_dual.py reads one LiDAR latent per shard only to learn the token grid\n"
        "(8, 8, 32); under --no_lidar_output the values are never used. OpenDV has no LiDAR at all,\n"
        "so this tree is valid for RGB-only evaluation ONLY.\n")
    print(f"[write] {dst_dir}  ({len(stems)} grid-stub symlinks -> {donor.name})")


def load_intrinsics(pattern: str) -> dict[tuple[str, int], dict]:
    files = sorted(glob.glob(pattern))
    out: dict[tuple[str, int], dict] = {}
    for f in files:
        for e in json.load(open(f)):
            if e.get("intrinsics_work") is not None:
                out[key_of(e)] = e
    print(f"[intrinsics] {len(out)} clips from {len(files)} file(s) matching {pattern}")
    return out


# ------------------------------------------------------------------------------ self-test ----

def self_test() -> None:
    # A camera 3 deg pitched down and 2 deg yawed left, car driving straight at 10 m/s.
    n = 57
    t = np.arange(n) / POSE_FPS
    L = 10.0 * t
    pitch, yaw_mount = np.radians(3.0), np.radians(2.0)
    # ego-true motion along +x; express it in camera axes: cam = (R_axes @ R_x(pitch))^T @ ego,
    # then a mount yaw about the ego z (= about camera -y) -> apply on the ego side first.
    R_true = R_AXES @ rot_x(pitch)                              # cam -> ego(pitch-corrected)
    R_mount = rot_z(-yaw_mount)                                  # extra mount yaw in ego axes
    ego = np.stack([L, np.zeros(n), np.zeros(n)], 1)
    xyz_cam = ego @ np.linalg.inv(R_mount @ R_true).T           # ego -> camera axes, row-wise
    # check: pitch recovered
    p = pitch_of_clip(xyz_cam)
    assert p is not None and abs(p - pitch) < 1e-6, (p, pitch)
    R_ec = R_AXES @ rot_x(p)
    xyz_e = xyz_cam @ R_ec.T
    psi = initial_heading(xyz_e[:, :2])
    assert abs(psi - yaw_mount) < 1e-6, (psi, yaw_mount)
    R_ec = rot_z(-psi) @ R_ec
    xyz_e = xyz_cam @ R_ec.T
    assert np.allclose(xyz_e, ego, atol=1e-6)
    yaw = heading_series(xyz_e[:, :2])
    assert abs(yaw).max() < 1e-6
    # T_ego_cam consistency: c2w = T_ego0_ego @ T_ego_cam must map the camera forward (0,0,1) onto
    # the true forward direction in ego0, i.e. R_ec @ (0,0,1) = ego x-axis rotated by (-mount, +pitch)
    fwd_ego = R_ec @ np.array([0.0, 0.0, 1.0])
    assert abs(np.degrees(np.arccos(fwd_ego[0])) - np.degrees(np.arccos(np.cos(pitch) * np.cos(yaw_mount)))) < 1e-6
    # crop-cover intrinsics: isotropic scaling afterwards
    K = np.array([[1000.0, 0, 640.0], [0, 1000.0, 352.0], [0, 0, 1.0]])
    Kc, src = cover_crop_intrinsics(K, (704, 1280))
    assert src == [704, 1207], src
    sx, sy = GEN_HW[1] / src[1], GEN_HW[0] / src[0]
    assert abs(sx - sy) < 2e-3, (sx, sy)
    assert abs(Kc[0, 2] - (640.0 - (1280 - 768 / max(448 / 704, 768 / 1280)) / 2)) < 1e-6
    # caption lookup: last key at or before the start
    caps = {2160: "a", 2208: "b", 2256: "c"}
    assert caption_for(caps, 92.0) == (2208, "b")       # 92 s * 24 = 2208
    assert caption_for(caps, 93.9) == (2208, "b")
    assert caption_for(caps, 10.0) == (2160, "a")
    # heading hold at low speed
    xy = np.zeros((n, 2)); xy[:, 0] = np.linspace(0, 0.1, n)
    assert abs(heading_series(xy)).max() < 1e-9
    print("fold_opendv_traj self-test: OK")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--poses", type=Path, default=DEFAULT_POSES)
    p.add_argument("--intrinsics", type=str, default=DEFAULT_INTRINSICS_GLOB,
                   help="glob over the --write-intrinsics pass outputs (one per shard)")
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--captions-dir", type=Path, default=DEFAULT_CAPTIONS_DIR)
    p.add_argument("--stub-donor-dir", type=Path, default=DEFAULT_STUB_DONOR_DIR)
    p.add_argument("--h25-only-stems", type=Path, default=DEFAULT_H25_ONLY_STEMS)
    p.add_argument("--check", action="store_true", help="fold in memory, print stats, write nothing")
    p.add_argument("--poses-override", type=Path, default=None,
                   help="poses of rebuilt clips (extract_traj_from_generated.py --windows, identity "
                        "T_ego_cam) that REPLACE those of --poses for the same clips")
    p.add_argument("--video-pitch-from", type=Path, default=None,
                   help="a previous opendv_cam_estimates.json: reuse its per-video pitch instead of "
                        "re-estimating it, so the clips that were not rebuilt keep their T_ego_cam")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="write the manifests here instead of <root>/val (e.g. to compare before "
                        "replacing); the LiDAR stub and the h25-only stem list are then not touched")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return

    val = args.root.expanduser() / "val"
    out_dir = (args.out_dir or val).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_grid = json.load(open(val / "opendv_clips_val_traj.json"))
    cam_grid = json.load(open(val / "opendv_clips_val_cam.json"))
    if traj_grid and traj_grid[0].get("traj") is not None:
        print("[fold] the traj manifest already carries trajectories: re-folding from the raw poses")
    poses = json.load(open(args.poses))
    if args.poses_override is not None:
        slot = {key_of(e): i for i, e in enumerate(poses)}
        override = json.load(open(args.poses_override))
        for e in override:
            if key_of(e) not in slot:
                raise SystemExit(f"[FATAL] override for a clip absent from --poses: {stem_of(e)}")
            poses[slot[key_of(e)]] = e
        print(f"[override] {len(override)} clips taken from {args.poses_override}")
    frozen = None
    if args.video_pitch_from is not None:
        est = json.load(open(args.video_pitch_from))
        frozen = {v: float(np.radians(d["pitch_deg"])) for v, d in est["per_video"].items()}
        print(f"[pitch] per-video pitch frozen from {args.video_pitch_from} ({len(frozen)} videos)")
    intr = load_intrinsics(args.intrinsics)
    index = json.load(open(args.index))
    out = fold(poses, intr, traj_grid, cam_grid, index, args.captions_dir, frozen_pitch=frozen)
    shifts = out["stats"]["pitch_shift_if_reestimated_deg"]
    print(f"[pitch] largest shift a re-estimate would have made: "
          f"{max((abs(x) for x in shifts.values()), default=0.0):.3f} deg")
    if args.check:
        return

    # dataset.json: the grid-only builder wrote a META dict; keep it aside, the consumers want a list.
    ds_path = out_dir / "dataset.json"
    if out_dir == val and ds_path.exists():
        old = json.load(open(ds_path))
        if isinstance(old, dict):
            write_json_atomic(val / "opendv_dataset_meta.json", old, indent=1)
            print(f"[write] {val / 'opendv_dataset_meta.json'} (former dataset.json meta dict)")
    write_json_atomic(out_dir / "opendv_clips_val_cam.json", out["cam"])
    write_json_atomic(out_dir / "opendv_clips_val_traj.json", out["traj"])
    write_json_atomic(out_dir / "opendv_clips_val_lidar.json", out["lidar"])
    write_json_atomic(ds_path, out["dataset"], indent=1)
    write_json_atomic(out_dir / "opendv_clip_captions.json", out["captions"], indent=1)
    write_json_atomic(out_dir / "opendv_cam_estimates.json", out["stats"], indent=1)
    for name in ("opendv_clips_val_cam.json", "opendv_clips_val_traj.json",
                 "opendv_clips_val_lidar.json", "dataset.json", "opendv_clip_captions.json",
                 "opendv_cam_estimates.json"):
        print(f"[write] {out_dir / name}")
    if out_dir != val:
        return

    stems = [stem_of(e) for e in out["cam"]]
    link_lidar_grid_stub(stems, val / ".precomputed", args.stub_donor_dir.expanduser())

    full = {c["stem"] for c in index["clips"] if c["in_full"]}
    h25_only = [s for s in stems if s not in full]
    args.h25_only_stems.parent.mkdir(parents=True, exist_ok=True)
    args.h25_only_stems.write_text("\n".join(h25_only) + "\n")
    print(f"[write] {args.h25_only_stems} ({len(h25_only)} = {len(stems)} - {len(full)} stems)")


if __name__ == "__main__":
    main()
