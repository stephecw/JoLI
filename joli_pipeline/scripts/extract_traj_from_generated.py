"""Extract ego trajectories from generated LTX videos using OccAny DA3.

For each `scene-XXXX_clipYYY_generated.mp4` in a directory, decode frames,
run OccAny reconstruction, extract camera-to-world poses, convert to the
GT schema (traj / traj_xyz_ego / yaw_ego), and write a single JSON matching
the schema of `nuscenes_clips_val_traj.json`.

Usage:
    python extract_traj_from_generated.py \
        --output-json .../generated_val_precompute_step5000_traj.json
"""

import argparse
import json
import os
import re
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image
# pyquaternion is only needed by _calib_to_4x4 (used when running OccAny on real
# nuScenes data). Importing this module from a venv without pyquaternion (e.g.
# the LTX trainer venv used by eval_raxel_decoded.py to reuse c2w_to_traj_fields)
# should still work — so the import is deferred to where it's used.
from torchvision import transforms
from tqdm import tqdm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


DEFAULT_VIDEO_DIR = "outputs/generated"
DEFAULT_GT_JSON = "nuscenes_clips/val/nuscenes_clips_val_traj.json"
DEFAULT_OUTPUT_JSON = "outputs/generated_traj.json"
from _occany_paths import DEFAULT_OCCANY_CKPT, DEFAULT_OCCANY_REPO

# Clip stems are "<scene_name>_clip<NNN>". nuScenes scene names are `scene-0003`; NCore's
# are `ncore-pai_<uuid>` (see ncore_clips_val_traj.json). The pattern is therefore a parameter
# (--scene-name-re) rather than a constant: leaving it hardcoded to `scene-\d+` made every NCore
# mp4 a silent "bad-name" skip, i.e. an eval that "succeeds" on 0 clips.
DEFAULT_SCENE_NAME_RE = r"scene-\d+"
NCORE_SCENE_NAME_RE = r"ncore-\S+"


def build_video_name_re(suffix: str, scene_re: str = DEFAULT_SCENE_NAME_RE) -> re.Pattern:
    return re.compile(rf"({scene_re})_clip(\d+){re.escape(suffix)}\.mp4$")


def parse_video_name(path: Path, video_name_re: re.Pattern) -> tuple[str, int] | None:
    m = video_name_re.search(path.name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def load_gt_index(gt_json_path: Path) -> dict[tuple[str, int], dict]:
    with open(gt_json_path) as f:
        entries = json.load(f)
    return {(e["scene_name"], int(e["clip_idx"])): e for e in entries}


def build_transform(img_size: tuple[int, int], crop_img_size: tuple[int, int]) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(img_size, antialias=True),
        transforms.CenterCrop(crop_img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def decode_video_frames(mp4_path: Path, transform: transforms.Compose,
                        max_frames: int | None = None) -> torch.Tensor:
    """Decode a clip, optionally only its first ``max_frames`` frames.

    The cap is applied HERE, not after the fact, because the pose reconstruction is a joint
    optimisation over the frames it is given: feeding 57 and cutting the metric to 25 afterwards
    would let the unscored tail move the poses of the scored window.
    """
    vr = VideoReader(str(mp4_path), ctx=cpu(0))
    n = len(vr) if max_frames is None else min(len(vr), max_frames)
    frames_np = vr.get_batch(list(range(n))).asnumpy()  # (T, H, W, 3), uint8
    tensors = [transform(Image.fromarray(f)) for f in frames_np]
    return torch.stack(tensors, dim=0)  # (T, 3, H, W)


def prefetch(items, load_fn, lookahead: int = 1, workers: int = 1):
    """Yield ``(item, future)`` in order, with ``load_fn(item)`` already running
    ``lookahead`` steps ahead on ``workers`` background threads.

    Decoding is deterministic and CPU-only, so this only overlaps it with the
    caller's GPU work — the yielded values and their order are unchanged. The
    future is yielded (rather than its result) so the caller can decide whether a
    load failure is fatal or a skip. decord releases the GIL while decoding, so
    several threads do speed the decode up; with ``workers`` > 1 give a matching
    ``lookahead`` or the extra threads have nothing to chew on.
    """
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        it = iter(items)
        pending: deque = deque()

        def submit_next() -> bool:
            try:
                nxt = next(it)
            except StopIteration:
                return False
            pending.append((nxt, pool.submit(load_fn, nxt)))
            return True

        for _ in range(lookahead + 1):
            if not submit_next():
                break
        while pending:
            item, fut = pending.popleft()
            submit_next()
            yield item, fut


def build_occany_recon_views(batch: torch.Tensor) -> list[dict]:
    if batch.ndim != 5:
        raise ValueError(f"Expected (B,T,C,H,W), got {tuple(batch.shape)}")
    bsz, n_frames, _, h, w = batch.shape
    true_shape = [[int(h), int(w)] for _ in range(bsz)]
    return [
        {
            "img": batch[:, t],
            "true_shape": true_shape,
            "timestep": torch.full((bsz,), t, dtype=torch.int64),
        }
        for t in range(n_frames)
    ]


def _intrinsics_from_output(output) -> np.ndarray | None:
    """(B, T, 3, 3) pinhole intrinsics in the model's WORKING resolution, or None.

    OccAny's ray-based pose path (`pose_from_depth_ray=True`) returns `intrinsics` alongside `c2w`
    (model_da3._process_ray_pose_estimation) -- the focal is estimated per frame from the predicted
    ray map, at the resolution the frames were fed at (args.img_size). Nothing extra is computed
    here; the tensor was simply dropped before. Used for datasets with no calibration (OpenDV).
    """
    K = output.get("intrinsics") if hasattr(output, "get") else None
    if K is None:
        return None
    return K.detach().float().cpu().numpy()


def _attach_intrinsics(entry: dict, K_bt: np.ndarray | None, frames: torch.Tensor) -> dict:
    """Store the per-clip mean intrinsics (over frames) + the working (H, W) they refer to."""
    if K_bt is not None:
        entry["intrinsics_work"] = K_bt.mean(axis=0).tolist()          # (3, 3)
        entry["intrinsics_work_std"] = K_bt.std(axis=0)[[0, 1], [0, 1]].tolist()  # (fx, fy) spread
        entry["work_hw"] = [int(frames.shape[-2]), int(frames.shape[-1])]
    return entry


def _to_homogeneous_4x4(c2w_np: np.ndarray) -> np.ndarray:
    if c2w_np.shape[-2:] == (4, 4):
        return c2w_np
    if c2w_np.shape[-2:] == (3, 4):
        h = np.zeros(c2w_np.shape[:-2] + (4, 4), dtype=c2w_np.dtype)
        h[..., :3, :4] = c2w_np
        h[..., 3, 3] = 1.0
        return h
    raise ValueError(f"Unsupported c2w shape: {c2w_np.shape}")


class _MiniNusc:
    """Lightweight NuScenes loader for the 4 JSON tables used by
    `_get_cam_front_to_ego`. Avoids the upstream `NuScenes()` constructor,
    which also loads lidarseg/panoptic and asserts file counts — fragile
    when those auxiliary directories are partial or missing.
    Mirrors the subset of the API actually used: `.scene` and `.get(table, token)`.
    """

    def __init__(self, dataroot: str, version: str):
        table_root = os.path.join(dataroot, version)

        def _load(name):
            with open(os.path.join(table_root, f"{name}.json")) as f:
                return json.load(f)

        self.scene = _load("scene")
        sample = _load("sample")
        sample_data = _load("sample_data")
        calibrated_sensor = _load("calibrated_sensor")
        sensor = _load("sensor")

        self._tables = {
            "sample": sample,
            "sample_data": sample_data,
            "calibrated_sensor": calibrated_sensor,
            "sensor": sensor,
        }
        self._idx = {
            name: {r["token"]: i for i, r in enumerate(rows)}
            for name, rows in self._tables.items()
        }

        # Mirror NuScenes.__make_reverse_index__: sample.data[channel] = sd_token
        for s in sample:
            s["data"] = {}
        for sd in sample_data:
            if sd.get("is_key_frame"):
                cs = calibrated_sensor[self._idx["calibrated_sensor"][sd["calibrated_sensor_token"]]]
                channel = sensor[self._idx["sensor"][cs["sensor_token"]]]["channel"]
                sample[self._idx["sample"][sd["sample_token"]]]["data"][channel] = sd["token"]

    def get(self, table: str, token: str) -> dict:
        return self._tables[table][self._idx[table][token]]


def _get_cam_front_to_ego(nusc: "_MiniNusc", scene_name: str, cache: dict) -> np.ndarray:
    """Return T_ego_cam (4x4) for CAM_FRONT in the given scene. Cached per scene."""
    if scene_name in cache:
        return cache[scene_name]
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    sample = nusc.get("sample", scene["first_sample_token"])
    sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
    calib = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    from pyquaternion import Quaternion  # lazy import, see top of file
    T = np.eye(4)
    T[:3, :3] = Quaternion(calib["rotation"]).rotation_matrix
    T[:3, 3] = np.asarray(calib["translation"])
    cache[scene_name] = T
    return T


def load_cam_extrinsics(cam_json_path: Path) -> dict[tuple[str, int], np.ndarray]:
    """{(scene_name, clip_idx): T_ego_cam (4x4)} from a `<dataset>_<split>_cam.json`.

    The nuScenes path reads CAM_FRONT->ego from the devkit tables (`_get_cam_front_to_ego`);
    datasets that ship their own extrinsics per clip (NCore: `ncore_clips_val_cam.json`, whose
    `T_ego_cam` is the RECTIFIED pinhole camera -> rig transform) use this instead, so no
    nuScenes dataroot is needed and the extrinsic is the right one for the clip.
    """
    with open(cam_json_path) as f:
        entries = json.load(f)
    out: dict[tuple[str, int], np.ndarray] = {}
    for e in entries:
        T = np.asarray(e["T_ego_cam"], dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"{cam_json_path}: T_ego_cam must be 4x4, got {T.shape}")
        out[(e["scene_name"], int(e["clip_idx"]))] = T
    return out


def _ego_to_vista_xy(x_ego: float, y_ego: float) -> tuple[float, float]:
    """nuScenes ego (x=forward, y=left) -> Vista (x=right, y=forward)."""
    return (-y_ego, x_ego)


def _yaw_from_ego_matrix(T: np.ndarray) -> float:
    """Yaw around up-axis assuming nuScenes ego convention (x=forward)."""
    return float(np.arctan2(T[1, 0], T[0, 0]))


def c2w_to_traj_fields(c2w_b: np.ndarray, T_ego_cam: np.ndarray) -> dict:
    """Convert (T,4,4) c2w → GT-schema trajectory fields, expressed in the ego
    frame at frame 0 (matching extract_nuscenes_traj.py).

    T_ego_cam is the constant CAM_FRONT→ego extrinsic from `calibrated_sensor`.
    With e2w[i] = c2w[i] @ inv(T_ego_cam), the per-frame pose relative to
    frame 0 is  T_ego0_ego_i = inv(e2w[0]) @ e2w[i], whose translation is
    directly in nuScenes ego axes (x=forward, y=left, z=up).
    """
    c2w_h = _to_homogeneous_4x4(c2w_b.astype(np.float64))
    T_ego_cam = T_ego_cam.astype(np.float64)
    T_cam_ego = np.linalg.inv(T_ego_cam)
    e2w = c2w_h @ T_cam_ego
    pose0_inv = np.linalg.inv(e2w[0])

    traj_flat: list[float] = []
    traj_xyz_ego: list[list[float]] = []
    yaw_ego: list[float] = []

    for i in range(c2w_h.shape[0]):
        local = pose0_inv @ e2w[i]
        x, y, z = local[:3, 3].tolist()
        vx, vy = _ego_to_vista_xy(x, y)
        traj_flat.extend([vx, vy])
        traj_xyz_ego.append([x, y, z])
        yaw_ego.append(_yaw_from_ego_matrix(local))

    return {"traj": traj_flat, "traj_xyz_ego": traj_xyz_ego, "yaw_ego": yaw_ego}


def resample_traj_fields_to_grid(traj_xyz_ego, yaw_ego, src_dt, tgt_dt) -> tuple[dict, int]:
    """Resample pose-space trajectory fields from a source time grid onto a target one.

    Used when the generated video sits on a DIFFERENT temporal grid than our GT (e.g. GEM
    @ 10 fps vs our 12 fps). We resample the EXTRACTED trajectory (in pose space — no video
    interpolation) onto the GT ``dt_from_start_s`` instants so per-frame ADE/FDE/AYE compare
    like-for-like times. Target times beyond the source span are dropped (truncated), so the
    returned ``M`` <= len(tgt_dt). Translation: linear interp; yaw: linear on the unwrapped
    angle, re-wrapped to [-pi, pi]. traj (flat Vista x=right,y=fwd) recomputed from resampled
    xyz so it stays consistent.
    """
    src = np.asarray(src_dt, dtype=np.float64)
    xyz = np.asarray(traj_xyz_ego, dtype=np.float64)
    yaw = np.unwrap(np.asarray(yaw_ego, dtype=np.float64))
    tgt = np.asarray([t for t in tgt_dt if t <= src[-1] + 1e-6], dtype=np.float64)
    M = len(tgt)
    xyz_out = np.stack([np.interp(tgt, src, xyz[:, c]) for c in range(3)], axis=1)
    yaw_out = np.interp(tgt, src, yaw)
    yaw_out = np.arctan2(np.sin(yaw_out), np.cos(yaw_out))  # re-wrap
    traj_flat: list[float] = []
    for i in range(M):
        vx, vy = _ego_to_vista_xy(float(xyz_out[i, 0]), float(xyz_out[i, 1]))
        traj_flat.extend([vx, vy])
    return {"traj": traj_flat,
            "traj_xyz_ego": xyz_out.tolist(),
            "yaw_ego": yaw_out.tolist()}, M


def build_entry(gt_entry: dict, c2w_b: np.ndarray, N: int, T_ego_cam: np.ndarray,
                gen_fps: float | None = None) -> dict:
    traj_fields = c2w_to_traj_fields(c2w_b[:N], T_ego_cam)
    if gen_fps is None:
        # Same-grid case (our own / MAD-resampled): generated frame t == GT frame t.
        M = N
        frames = list(gt_entry["frames"][:N])
        ts = list(gt_entry["timestamps_us"][:N])
        dt = list(gt_entry["dt_from_start_s"][:N])
    else:
        # Time-aware: generated frames sit on a uniform gen_fps grid; resample the extracted
        # pose-space trajectory onto the GT instants so index-pairing in compute_traj_metrics
        # compares the same times. frames/timestamps/dt come from the GT instants we land on.
        src_dt = [k / gen_fps for k in range(N)]
        traj_fields, M = resample_traj_fields_to_grid(
            traj_fields["traj_xyz_ego"], traj_fields["yaw_ego"], src_dt, gt_entry["dt_from_start_s"])
        frames = list(gt_entry["frames"][:M])
        ts = list(gt_entry["timestamps_us"][:M])
        dt = list(gt_entry["dt_from_start_s"][:M])
    return {
        "frames": frames,
        "traj": traj_fields["traj"],
        "scene_name": gt_entry["scene_name"],
        "clip_idx": int(gt_entry["clip_idx"]),
        "mp4": gt_entry["mp4"],
        "num_frames": M,
        "timestamps_us": ts,
        "dt_from_start_s": dt,
        "traj_xyz_ego": traj_fields["traj_xyz_ego"],
        "yaw_ego": traj_fields["yaw_ego"],
        "traj_convention": gt_entry["traj_convention"],
    }


def load_model(args):
    from occany.utils.io_da3 import load_da3_model_from_checkpoint

    output_resolution = args.crop_img_size if args.crop_img_size is not None else args.img_size
    print(f"Loading OccAny model from: {args.occany_ckpt}")
    model, _ = load_da3_model_from_checkpoint(
        weights_path=args.occany_ckpt,
        output_resolution=output_resolution,
        semantic_feat_src=None,
        semantic_family=None,
        device=args.device,
        is_gen_model=False,
    )
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=str, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--gt-json", type=str, default=DEFAULT_GT_JSON)
    parser.add_argument("--output-json", type=str, default=DEFAULT_OUTPUT_JSON)
    # OCCANY_CKPT / OCCANY_REPO: set by the Karolina wrapper (jobs_kar/opendv_eval/), where the defaults don't exist.
    parser.add_argument("--occany-ckpt", type=str,
                        default=os.environ.get("OCCANY_CKPT", DEFAULT_OCCANY_CKPT))
    parser.add_argument("--occany-repo", type=str,
                        default=os.environ.get("OCCANY_REPO", DEFAULT_OCCANY_REPO))
    parser.add_argument("--img-size", type=int, nargs=2, default=(294, 518), metavar=("H", "W"))
    parser.add_argument("--crop-img-size", type=int, nargs=2, default=(294, 518), metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Videos per forward pass. >1 requires identical T across the chunk "
                             "(true for any fixed-length clip set, capped or not by --max-frames). "
                             "A short --max-frames pass leaves a GPU idle at 1: use 8-16 there.")
    parser.add_argument("--prefetch-workers", type=int, default=1,
                        help="Decode threads feeding the GPU (default 1 = the historical single "
                             "background thread).")
    parser.add_argument("--prefetch-lookahead", type=int, default=1,
                        help="Chunks decoded ahead of the forward pass (default 1). Raise it with "
                             "--prefetch-workers, e.g. 4 and 4.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-videos", type=int, default=-1,
                        help="Process at most this many videos (-1 = all).")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Data-parallel sharding: split the sorted video list into this many "
                             "shards (one process/GPU each). Each writes its own --output-json; "
                             "merge the shard JSONs (concat) before compute_traj_metrics.py.")
    parser.add_argument("--shard-id", type=int, default=0,
                        help="Which shard this process handles (0..num_shards-1).")
    parser.add_argument("--dataroot", type=str, default="data/nuscenes",
                        help="NuScenes dataroot (used to read CAM_FRONT→ego extrinsics). "
                             "Ignored when --cam-json is given.")
    parser.add_argument("--nuscenes-version", type=str, default="v1.0-trainval")
    parser.add_argument("--cam-json", type=str, default=None,
                        help="Per-clip camera JSON (<dataset>_<split>_cam.json) supplying T_ego_cam. "
                             "Given => the nuScenes devkit tables are NOT read at all (use for NCore: "
                             "ncore_clips/val/ncore_clips_val_cam.json).")
    parser.add_argument("--scene-name-re", type=str, default=DEFAULT_SCENE_NAME_RE,
                        help="Regex matching the scene-name part of '<scene>_clip<NNN>' in the mp4 "
                             f"filenames. Default {DEFAULT_SCENE_NAME_RE!r} (nuScenes); NCore needs "
                             f"{NCORE_SCENE_NAME_RE!r}.")
    parser.add_argument("--filename-suffix", type=str, default="_generated",
                        help="Suffix between clipYYY and .mp4 in video filenames. "
                             "Use '' for GT clips (scene-XXXX_clipYYY.mp4).")
    parser.add_argument("--max-frames", type=int, default=None,
                       help="Reconstruct only the first N frames of every clip (e.g. 25 = VISTA's "
                            "window on a 57-frame generation). Applied at decode time, so the "
                            "unscored tail cannot influence the scored window's poses.")
    parser.add_argument("--write-intrinsics", action="store_true",
                        help="Also store OccAny's per-clip estimated pinhole intrinsics "
                             "(`intrinsics_work`, 3x3 at the working --img-size, mean over frames, "
                             "plus `work_hw`). Free: the ray-based pose path already estimates them "
                             "with the poses. For datasets with no calibration (OpenDV); pair with "
                             "--max-frames 8 for a cheap focal-only pass.")
    parser.add_argument("--gen-fps", type=float, default=None,
                        help="If set, the generated video is on a uniform gen_fps grid that "
                             "DIFFERS from our 12fps GT (e.g. 10.0 for GEM). The extracted "
                             "trajectory is resampled (pose space) onto the GT dt grid so "
                             "ADE/FDE/AYE pair the same instants. Omit for same-grid runs.")
    parser.add_argument("--stems-file", type=str, default=None,
                        help="Only the clips whose stem (<scene>_clip<NNN>) is listed in this file "
                             "(one per line, '#' comments). Applied before sharding.")
    parser.add_argument("--windows", type=str, default=None,
                        help="Reconstruct each clip on overlapping windows and stitch them, e.g. "
                             "'0:31,26:57' (python slices, end exclusive; first starts at 0, last ends "
                             "at the clip length, consecutive windows overlap). Each window is given to "
                             "OccAny alone, which keeps it under OccAny's ~100 m reach "
                             "(errors.md 2026-09-10); scripts/pose_chain.py aligns them on the shared "
                             "frames. One clip per forward pass (its windows are batched together).")
    parser.add_argument("--no-window-scale", action="store_true",
                        help="--windows: align the windows rigidly, without the scale measured on the "
                             "shared frames.")
    parser.add_argument("--save-c2w", action="store_true",
                        help="Also store the camera-to-first-camera matrices of every frame "
                             "(`c2w_occany`, OpenCV camera axes, before any T_ego_cam) and, with "
                             "--windows, the raw per-window ones (`c2w_windows`).")
    args = parser.parse_args()

    args.img_size = tuple(args.img_size)
    args.crop_img_size = tuple(args.crop_img_size) if args.crop_img_size is not None else None

    video_dir = Path(args.video_dir).expanduser()
    gt_json = Path(args.gt_json).expanduser()
    output_json = Path(args.output_json).expanduser()
    occany_ckpt = Path(args.occany_ckpt).expanduser()
    occany_repo = Path(args.occany_repo).expanduser()

    if not video_dir.is_dir():
        parser.error(f"Video dir not found: {video_dir}")
    if not gt_json.is_file():
        parser.error(f"GT JSON not found: {gt_json}")
    if not occany_ckpt.is_file():
        parser.error(f"OccAny checkpoint not found: {occany_ckpt}")
    if not occany_repo.is_dir():
        parser.error(f"OccAny repo not found: {occany_repo}")

    args.occany_ckpt = str(occany_ckpt)
    args.device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Running on device: {args.device}")

    # Mirror sh/train_common.sh:occany_prepend_pythonpath — vendored paths OccAny needs.
    vendored = [
        occany_repo,
        occany_repo / "third_party",
        occany_repo / "third_party" / "dust3r",
        occany_repo / "third_party" / "croco" / "models" / "curope",
        occany_repo / "third_party" / "Grounded-SAM-2",
        occany_repo / "third_party" / "Grounded-SAM-2" / "grounding_dino",
        occany_repo / "third_party" / "sam3",
        occany_repo / "third_party" / "Depth-Anything-3" / "src",
    ]
    for p in reversed(vendored):
        if p.is_dir():
            sys.path.insert(0, str(p))

    from occany.da3_inference import inference_occany_da3
    from occany.trajectory_eval import get_output_c2w

    gt_index = load_gt_index(gt_json)
    print(f"GT entries: {len(gt_index)}")

    video_name_re = build_video_name_re(args.filename_suffix, args.scene_name_re)
    all_videos = sorted(video_dir.glob(f"*{args.filename_suffix}.mp4"))
    if args.stems_file:
        keep = {ln.strip() for ln in open(Path(args.stems_file).expanduser())
                if ln.strip() and not ln.startswith("#")}
        all_videos = [v for v in all_videos
                      if (k := parse_video_name(v, video_name_re)) is not None
                      and f"{k[0]}_clip{k[1]:03d}" in keep]
        print(f"--stems-file: {len(all_videos)} videos of the {len(keep)} listed stems")
    # Data-parallel sharding (mirrors generate_val_traj.py): keep every num_shards-th video
    # on the sorted list. Each shard writes its OWN output_json; the caller merges the lists
    # (a plain concat — results is a flat list of per-clip dicts). Defaults (1/0) = all videos.
    if args.num_shards > 1:
        all_videos = [v for i, v in enumerate(all_videos) if i % args.num_shards == args.shard_id]
        print(f"[shard {args.shard_id}/{args.num_shards}] {len(all_videos)} videos on this shard")
    jobs: list[tuple[Path, dict]] = []
    skipped_no_match = 0
    skipped_bad_name = 0
    for vp in all_videos:
        key = parse_video_name(vp, video_name_re)
        if key is None:
            skipped_bad_name += 1
            continue
        gt_entry = gt_index.get(key)
        if gt_entry is None:
            skipped_no_match += 1
            print(f"[skip] no GT match for {vp.name}")
            continue
        jobs.append((vp, gt_entry))

    if args.max_videos > 0:
        jobs = jobs[:args.max_videos]

    print(f"Videos to process: {len(jobs)} (skipped: {skipped_no_match} no-match, {skipped_bad_name} bad-name)")

    # Extrinsics source: a per-clip *_cam.json when given (NCore), else the nuScenes tables.
    cam_ext_by_key: dict[tuple[str, int], np.ndarray] | None = None
    nusc = None
    cam_ext_cache: dict[str, np.ndarray] = {}
    if args.cam_json:
        cam_json = Path(args.cam_json).expanduser()
        if not cam_json.is_file():
            parser.error(f"--cam-json not found: {cam_json}")
        cam_ext_by_key = load_cam_extrinsics(cam_json)
        print(f"Camera extrinsics: {len(cam_ext_by_key)} clips from {cam_json}")
        missing = [k for _, gt in jobs if (k := (gt["scene_name"], int(gt["clip_idx"]))) not in cam_ext_by_key]
        if missing:
            parser.error(f"--cam-json has no T_ego_cam for {len(missing)} clip(s), e.g. {missing[:3]}")
    else:
        print(f"Loading NuScenes tables ({args.nuscenes_version}) from {args.dataroot} ...")
        nusc = _MiniNusc(dataroot=args.dataroot, version=args.nuscenes_version)

    def _ego_cam_for(gt_entry: dict) -> np.ndarray:
        if cam_ext_by_key is not None:
            return cam_ext_by_key[(gt_entry["scene_name"], int(gt_entry["clip_idx"]))]
        return _get_cam_front_to_ego(nusc, gt_entry["scene_name"], cam_ext_cache)

    transform = build_transform(args.img_size, args.crop_img_size or args.img_size)
    model = load_model(args)

    def _c2w_list(c2w_np: np.ndarray) -> list:
        from pose_chain import relative_to_first
        return np.round(relative_to_first(c2w_np), 6).tolist()

    results: list[dict] = []
    bsz = max(1, args.batch_size)
    if args.windows:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from pose_chain import parse_windows, stitch_windows
        if bsz > 1:
            print("[windows] one clip per forward pass (its windows are the batch): --batch-size ignored")
        bsz = 1
        if args.write_intrinsics:
            parser.error("--windows and --write-intrinsics are not meant to be combined")
    chunks = [jobs[start:start + bsz] for start in range(0, len(jobs), bsz)]

    def decode_chunk(chunk):
        return [(vp, gt, decode_video_frames(vp, transform, args.max_frames)) for vp, gt in chunk]

    with torch.inference_mode():
        # Decode of chunk i+1 overlaps the GPU forward of chunk i (see `prefetch`).
        bar = tqdm(prefetch(chunks, decode_chunk, lookahead=args.prefetch_lookahead,
                            workers=args.prefetch_workers),
                   total=len(chunks), dynamic_ncols=True, desc="Extracting trajectories")
        for _, decoded_fut in bar:
            decoded = decoded_fut.result()

            if args.windows:
                for vp, gt, frames in decoded:
                    T_all = frames.shape[0]
                    wins = parse_windows(args.windows, T_all)
                    lengths = {b - a for a, b in wins}
                    if len(lengths) == 1:        # equal windows: one forward pass for all of them
                        batch = torch.stack([frames[a:b] for a, b in wins], dim=0).to(args.device)
                        out = inference_occany_da3(
                            build_occany_recon_views(batch), model, args.device,
                            dtype=torch.float32, sam_model="SAM2",
                            pose_from_depth_ray=True, point_from_depth_and_pose=False)
                        c2w_w = list(get_output_c2w(out).detach().float().cpu().numpy())
                        if args.device.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        c2w_w = [_infer_one(frames[a:b], model, args, inference_occany_da3,
                                            get_output_c2w)[0] for a, b in wins]
                    C, diag = stitch_windows([(a, c2w_w[i]) for i, (a, _) in enumerate(wins)],
                                             T_all, scale=not args.no_window_scale)
                    entry = build_entry(gt, C, T_all, _ego_cam_for(gt), args.gen_fps)
                    entry["windows"] = {"spec": args.windows, "scale": not args.no_window_scale, **diag}
                    if args.save_c2w:
                        entry["c2w_occany"] = np.round(C, 6).tolist()
                        entry["c2w_windows"] = [{"start": a, "c2w": _c2w_list(c2w_w[i])}
                                                for i, (a, _) in enumerate(wins)]
                    results.append(entry)
                continue

            if bsz > 1:
                Ts = {d[2].shape[0] for d in decoded}
                if len(Ts) > 1:
                    # Fall back to one-by-one for this chunk.
                    for vp, gt, frames in decoded:
                        out, K_one = _infer_one(frames, model, args, inference_occany_da3, get_output_c2w)
                        T_ego_cam = _ego_cam_for(gt)
                        entry = build_entry(gt, out, out.shape[0], T_ego_cam, args.gen_fps)
                        if args.write_intrinsics:
                            entry = _attach_intrinsics(entry, K_one, frames)
                        if args.save_c2w:
                            entry["c2w_occany"] = _c2w_list(out)
                        results.append(entry)
                    continue

            frames_stack = torch.stack([d[2] for d in decoded], dim=0).to(args.device)
            views = build_occany_recon_views(frames_stack)
            output = inference_occany_da3(
                views, model, args.device,
                dtype=torch.float32,
                sam_model="SAM2",
                pose_from_depth_ray=True,
                point_from_depth_and_pose=False,
            )
            c2w = get_output_c2w(output).detach().float().cpu().numpy()  # (B, T, 4, 4) or (B, T, 3, 4)
            K_all = _intrinsics_from_output(output) if args.write_intrinsics else None

            for b, (vp, gt, frames) in enumerate(decoded):
                T_b = frames.shape[0]
                T_ego_cam = _ego_cam_for(gt)
                entry = build_entry(gt, c2w[b], T_b, T_ego_cam, args.gen_fps)
                if args.write_intrinsics:
                    entry = _attach_intrinsics(entry, None if K_all is None else K_all[b], frames)
                if args.save_c2w:
                    entry["c2w_occany"] = _c2w_list(c2w[b][:T_b])
                results.append(entry)

            if args.device.type == "cuda":
                torch.cuda.empty_cache()

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)

    required_keys = {"frames", "traj", "scene_name", "clip_idx", "mp4", "num_frames",
                     "timestamps_us", "dt_from_start_s", "traj_xyz_ego", "yaw_ego", "traj_convention"}
    if results:
        missing = required_keys - set(results[0].keys())
        if missing:
            print(f"WARNING: output entry missing keys: {missing}")

    print(f"\nWrote {len(results)} trajectories to {output_json}")
    print(f"Skipped: {skipped_no_match} no-match, {skipped_bad_name} bad-name")


def _infer_one(frames, model, args, inference_fn, get_c2w_fn):
    """Run inference on a single clip; returns ((T,4,4) c2w, (T,3,3) intrinsics-or-None)."""
    batch = frames.unsqueeze(0).to(args.device)
    views = build_occany_recon_views(batch)
    output = inference_fn(
        views, model, args.device,
        dtype=torch.float32,
        sam_model="SAM2",
        pose_from_depth_ray=True,
        point_from_depth_and_pose=False,
    )
    c2w = get_c2w_fn(output).detach().float().cpu().numpy()
    K = _intrinsics_from_output(output)
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
    return c2w[0], (None if K is None else K[0])


def _self_test():
    """Pure-math gate for the time-aware resampling (no OccAny/GPU)."""
    # Source: 5 frames @ 10 fps (0,0.1,..,0.4 s), straight drive +x at 10 m/s, yaw ramp.
    src_dt = [k / 10.0 for k in range(5)]
    xyz = [[10.0 * t, 0.0, 0.0] for t in src_dt]
    yaw = [0.5 * t for t in src_dt]
    # Target: our 12 fps grid; only t <= 0.4 s survive (0, .0833, .1667, .25, .3333, .4167->dropped)
    tgt_dt = [k / 12.0 for k in range(7)]
    fields, M = resample_traj_fields_to_grid(xyz, yaw, src_dt, tgt_dt)
    assert M == sum(1 for t in tgt_dt if t <= 0.4 + 1e-6), M
    assert len(fields["traj"]) == 2 * M and len(fields["traj_xyz_ego"]) == M
    # linear interp exactness: x = 10*t at every target time
    for i, t in enumerate([t for t in tgt_dt if t <= 0.4 + 1e-6]):
        assert abs(fields["traj_xyz_ego"][i][0] - 10.0 * t) < 1e-9
        # Vista xy = (-y, x) = (0, 10t)
        assert abs(fields["traj"][2 * i] - 0.0) < 1e-9
        assert abs(fields["traj"][2 * i + 1] - 10.0 * t) < 1e-9
    # build_entry with gen_fps resamples onto GT grid and shortens to M
    c2w = np.tile(np.eye(4), (5, 1, 1))
    for k in range(5):
        c2w[k, 0, 3] = 1.7  # constant cam->ego x offset; trajectory becomes ~0 after frame-0 ref
    gt = {"scene_name": "scene-0000", "clip_idx": 0, "mp4": "val/x.mp4",
          "frames": [f"f{i}" for i in range(57)], "timestamps_us": list(range(57)),
          "dt_from_start_s": [k / 12.0 for k in range(57)], "traj_convention": {}}
    T_ego_cam = np.eye(4); T_ego_cam[0, 3] = 1.7
    e = build_entry(gt, c2w, 5, T_ego_cam, gen_fps=10.0)
    assert e["num_frames"] == 5 and len(e["frames"]) == 5  # 4 of source span / 12fps -> 5 pts
    assert len(e["traj"]) == 2 * e["num_frames"]
    # --windows wiring: two halves of a 57-frame straight drive at 30 m/s (camera z forward), each
    # handed back in its own frame, stitched, then turned into the GT schema with an identity
    # T_ego_cam (the OpenDV pseudo-label pass) -> positions in camera axes, z = 2.5 m per frame.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pose_chain import parse_windows, stitch_windows
    n = 57
    full = np.tile(np.eye(4), (n, 1, 1))
    full[:, 2, 3] = np.arange(n) * 2.5
    wins = parse_windows("0:31,26:57", n)
    per_win = [np.linalg.inv(full[a]) @ full[a:b] for a, b in wins]
    C, diag = stitch_windows([(a, per_win[i]) for i, (a, _) in enumerate(wins)], n)
    gt57 = dict(gt, frames=[f"f{i}" for i in range(n)])
    e = build_entry(gt57, C, n, np.eye(4))
    assert np.allclose(np.asarray(e["traj_xyz_ego"])[:, 2], np.arange(n) * 2.5)
    assert abs(diag["window_extent_m"][1] - 75.0) < 1e-9 and diag["junctions"][0]["n_shared"] == 5
    print("extract_traj_from_generated self-test: OK (time-aware resample onto GT grid, --windows stitch)")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        main()
