"""Thin wrapper over the NVIDIA NCore V4 SDK (``ncore.data.v4`` / ``ncore.sensors``).

Single place that touches the NCore SDK, so the extractor scripts
(``extract_ncore_{clips,traj,cameras}.py`` + ``build_ncore_split.py``) stay small
and mirror their nuScenes twins. Runs in ``ncore_venv`` (``pip install nvidia-ncore``).

A NCore V4 clip on disk is one directory ::

    clips/<uuid>/
        pai_<uuid>.json                                 # component-group manifest
        pai_<uuid>.ncore4.zarr.itar                     # main (poses / intrinsics / cuboids)
        pai_<uuid>.ncore4-camera_<cam>.zarr.itar        # one per camera (8)
        pai_<uuid>.ncore4-lidar_top_360fov.zarr.itar    # lidar

opened via ``SequenceComponentGroupsReader([pai_<uuid>.json])`` + ``SequenceLoaderV4``.

Conventions (NCore docs): the **rig** frame is x=forward, y=left, z=up — IDENTICAL to
the nuScenes ego frame — and ``T_source_target`` maps points *from* source *to* target
(so ``get_frames_T_source_target("rig","world", i)`` == ``T_world_rig`` per frame, the
analogue of nuScenes ``ego_pose_matrix``). This is asserted, not assumed, by the
cross-dataset axis check in ``extract_ncore_traj.py`` (see the plan's Verification).

Camera handling: the front-wide camera is an **FTheta** (wide, distorted) model; we
rectify it to an **ideal pinhole** whose intrinsics match nuScenes CAM_FRONT
(1600x900, HFOV ~= 64.6 deg, fx == fy ~= 1266) so the emitted clips are drop-in
identical to the nuScenes ones downstream (raxel / ray-geom read only the pinhole K).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# NCore SDK (only importable in ncore_venv).
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4
from ncore.sensors import Rectificator

# Shared FTheta rectifier (also used by src/physicalai_io.py). Re-export the nuScenes
# reference constants + K_matrix so existing importers (extract_ncore_clips.py) keep working.
from src.ftheta_rectify import (  # noqa: F401
    NUSCENES_H,
    NUSCENES_HFOV_DEG,
    NUSCENES_W,
    K_matrix,
    apply_rectifier,
    build_rectifier_from_params,
)

FRONT_WIDE = "camera_front_wide_120fov"
LIDAR_TOP = "lidar_top_360fov"


def _is_manifest(p: Path) -> bool:
    """A NCore V4 component-group manifest is ``pai_<uuid>.json`` (no ``.ncore4-`` suffix)."""
    return p.name.startswith("pai_") and p.suffix == ".json" and ".ncore4-" not in p.name


def find_clip_manifest(clip_dir: Path) -> Path:
    """Return the ``pai_<uuid>.json`` component-group manifest inside a clip dir."""
    clip_dir = Path(clip_dir)
    manifests = sorted(p for p in clip_dir.glob("pai_*.json") if _is_manifest(p))
    if not manifests:
        raise FileNotFoundError(f"No NCore component-group manifest (pai_*.json) in {clip_dir}")
    return manifests[0]


def list_clip_dirs(clips_root: Path) -> list[Path]:
    """All per-clip directories under an NCore download root, found by locating the
    ``pai_<uuid>.json`` manifests at ANY depth (handles ``<root>/clips/<uuid>/`` or flat)."""
    clips_root = Path(clips_root)
    dirs = {p.parent for p in clips_root.rglob("pai_*.json") if _is_manifest(p)}
    return sorted(dirs)


class NCoreClip:
    """One opened NCore V4 clip, exposing the camera frames / poses / intrinsics
    that the nuScenes-style extractors need. Camera-centric (RGB-first scope);
    LiDAR accessors are provided for the deferred LiDAR pass.
    """

    def __init__(self, clip_dir: str | Path, camera_id: str = FRONT_WIDE,
                 lidar_id: str = LIDAR_TOP):
        self.clip_dir = Path(clip_dir)
        self.manifest = find_clip_manifest(self.clip_dir)
        self.reader = SequenceComponentGroupsReader([self.manifest])
        self.loader = SequenceLoaderV4(self.reader)
        self.clip_id = str(self.loader.sequence_id)
        self.camera_id = camera_id
        self.cam = self.loader.get_camera_sensor(camera_id)
        self.lidar_id = lidar_id
        self._lidar = None

    # ----- camera frames / timing -----
    @property
    def num_frames(self) -> int:
        return int(self.cam.frames_count)

    def timestamps_us(self) -> np.ndarray:
        """Per-frame timestamps (us), END-of-exposure (the SDK default)."""
        return np.asarray(self.cam.get_frames_timestamps_us(), dtype=np.int64)

    def frame_rgb(self, idx: int) -> np.ndarray:
        """Frame ``idx`` as HxWx3 uint8 (SDK returns RGB)."""
        return np.asarray(self.cam.get_frame_image_array(int(idx)))

    # ----- poses -----
    def T_world_rig(self, frame_indices: np.ndarray) -> np.ndarray:
        """Per-frame ego(rig)->world 4x4 (== nuScenes ego_pose_matrix). (N,4,4)."""
        idx = np.asarray(frame_indices, dtype=np.int64)
        T = np.asarray(self.cam.get_frames_T_source_target("rig", "world", idx),
                       dtype=np.float64)
        return T.reshape(-1, 4, 4)

    def T_ego_cam(self) -> np.ndarray:
        """Camera->ego(rig) 4x4 (== nuScenes T_ego_cam). Constant per clip."""
        return np.asarray(self.cam.T_sensor_rig, dtype=np.float64).reshape(4, 4)

    def cam_model_parameters(self):
        return self.cam.model_parameters

    # ----- rectification (FTheta wide -> nuScenes-matched ideal pinhole) -----
    def build_rectifier(
        self,
        out_w: int = NUSCENES_W,
        out_h: int = NUSCENES_H,
        hfov_deg: float = NUSCENES_HFOV_DEG,
        device: str = "cpu",
    ) -> tuple[Rectificator, np.ndarray, tuple[int, int]]:
        """Rectificator mapping the (FTheta) source camera onto an ideal pinhole with
        nuScenes-matched intrinsics. Returns ``(rect, K, (out_h, out_w))``. Delegates to
        the shared :mod:`src.ftheta_rectify` (same path used by PhysicalAI-AV)."""
        return build_rectifier_from_params(
            self.cam.model_parameters, self.frame_rgb(0).shape,
            out_w=out_w, out_h=out_h, hfov_deg=hfov_deg, device=device,
        )

    def rectified_frame(self, rect: Rectificator, idx: int, out_hw: tuple[int, int]) -> np.ndarray:
        """Rectify frame ``idx`` to HxWx3 uint8 RGB at ``out_hw``."""
        return apply_rectifier(rect, self.frame_rgb(idx), out_hw)

    # ----- LiDAR (Hesai 128-beam, RowOffset structured spinning) -----
    @property
    def lidar(self):
        if self._lidar is None:
            self._lidar = self.loader.get_lidar_sensor(self.lidar_id)
        return self._lidar

    @property
    def lidar_num_frames(self) -> int:
        return int(self.lidar.frames_count)

    def lidar_timestamps_us(self) -> np.ndarray:
        return np.asarray(self.lidar.get_frames_timestamps_us(), dtype=np.int64)

    def T_ego_lidar(self) -> np.ndarray:
        """LiDAR sensor -> ego(rig) 4x4 (== nuScenes T_ego_lidar). Constant per clip."""
        return np.asarray(self.lidar.T_sensor_rig, dtype=np.float64).reshape(4, 4)

    def lidar_ring_lut(self) -> tuple[np.ndarray, np.ndarray]:
        """128-row ring LUT from the model's ``row_elevations_rad`` (sorted ascending),
        mirroring nuScenes ``compute_ring_elevation_lut`` but using the GIVEN elevations
        instead of estimating them from points. Returns (row_of_ring, elev_of_row)."""
        elev = np.asarray(self.lidar.model_parameters.row_elevations_rad, dtype=np.float64).reshape(-1)
        n = elev.shape[0]
        order = np.argsort(elev)
        row_of_ring = np.empty(n, dtype=np.int64)
        row_of_ring[order] = np.arange(n)
        elev_of_row = elev[order]
        return row_of_ring, elev_of_row

    def lidar_points(self, frame_idx: int) -> np.ndarray:
        """Valid LiDAR returns of frame ``frame_idx`` as (N,5) = (x,y,z,intensity,row)
        in the LiDAR sensor frame — the SAME layout nuScenes ``load_sweep`` returns, so
        ``range_image.project_sweep`` consumes it directly. ``row`` is the per-point beam
        index (0..127) from the structured ray-bundle ``model_element``."""
        ls = self.lidar
        i = int(frame_idx)
        fpc = ls.get_frame_point_cloud(i, motion_compensation=True, with_start_points=False)
        xyz = np.asarray(fpc.xyz_m_end, dtype=np.float32)                                  # (N,3)
        inten = np.asarray(ls.get_frame_ray_bundle_return_intensity(i), dtype=np.float32)  # (N,)
        rowcol = np.asarray(ls.get_frame_ray_bundle_model_element(i))                       # (N,2) uint16
        valid = np.asarray(ls.get_frame_ray_bundle_return_valid_mask(i), dtype=bool)        # (N,)
        row = rowcol[:, 0].astype(np.float32)
        pts = np.concatenate([xyz, inten[:, None], row[:, None]], axis=1)                   # (N,5)
        return pts[valid]

    def T_world_rig_at_lidar(self, frame_indices: np.ndarray) -> np.ndarray:
        """Per-lidar-frame ego(rig)->world 4x4. (N,4,4). Same pose graph as the camera,
        queried at the lidar frame timestamps."""
        idx = np.asarray(frame_indices, dtype=np.int64)
        T = np.asarray(self.lidar.get_frames_T_source_target("rig", "world", idx), dtype=np.float64)
        return T.reshape(-1, 4, 4)


# ----- helpers -----

def _selfcheck(clip_dir: str) -> None:
    """Smoke test on one real downloaded clip dir (run inside ncore_venv)."""
    clip = NCoreClip(clip_dir)
    n = clip.num_frames
    ts = clip.timestamps_us()
    print(f"clip_id={clip.clip_id}  camera={clip.camera_id}  frames={n}")
    print(f"  timestamps: {ts[:3]} ... span={ (ts[-1]-ts[0])/1e6:.2f}s  dt~={np.median(np.diff(ts))/1e3:.1f}ms")
    img = clip.frame_rgb(0)
    print(f"  raw frame0 shape={img.shape} dtype={img.dtype}")
    rect, K, out_hw = clip.build_rectifier()
    rimg = clip.rectified_frame(rect, 0, out_hw)
    print(f"  rectified frame0 shape={rimg.shape} K=\n{K}")
    hfov = 2 * math.degrees(math.atan(out_hw[1] / (2 * K[0, 0])))
    print(f"  HFOV={hfov:.2f} deg (target {NUSCENES_HFOV_DEG})")
    T = clip.T_world_rig(np.arange(min(n, 5)))
    print(f"  T_world_rig[0]=\n{T[0]}")
    print(f"  T_ego_cam=\n{clip.T_ego_cam()}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python -m src.ncore_io <clip_dir>")
        raise SystemExit(2)
    _selfcheck(sys.argv[1])
