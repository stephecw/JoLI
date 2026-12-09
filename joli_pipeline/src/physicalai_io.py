"""Reader for the FULL NVIDIA PhysicalAI-Autonomous-Vehicles dataset (HF parquet format).

Mirrors the public surface of ``src/ncore_io.py``'s :class:`NCoreClip` so the SAME
extractor (``scripts/extract_ncore_clips.py --reader physicalai``) and the SAME
downstream precompute (caption / latents / raxel / ray_geom / classify) are reused
unchanged. NCore is a curated subset of this dataset and SHARES the clip UUID space
(NCore clip id ``pai_<uuid>`` == our :attr:`clip_id`), so dedup is uniform.

On-disk layout (per-clip, keyed by ``<uuid>``), read-only:

    camera/<cam>/<uuid>.<cam>.mp4                       # HEVC, 1920x1080 @ 30 fps
    camera/<cam>/<uuid>.<cam>.timestamps.parquet        # per-frame: timestamp(us), frame_index
    camera/<cam>/<uuid>.<cam>.blurred_boxes.parquet     # privacy boxes (unused)
    labels/egomotion/<uuid>.egomotion.parquet           # timestamp(us) + quat(qx,qy,qz,qw) + (x,y,z) + vel/acc
    calibration/camera_intrinsics.offline/...chunk_<C>.parquet   # FTheta model_parameters JSON
    calibration/sensor_extrinsics.offline/...chunk_<C>.parquet   # sensor->rig quat+trans
    clip_index.parquet                                  # clip_id, clip_is_valid, chunk, split
    metadata/feature_presence.parquet                   # per-modality bool

Camera frames are an MP4 video (NO per-clip image parquet); the FTheta intrinsics live
in the ``calibration/*.offline`` chunk file selected by the ``chunk`` column of
``clip_index``. Poses are at the egomotion clock (us); we SLERP/lerp them onto the
camera-frame timestamps (the egomotion log may span longer than the 20 s camera clip).

Runs in ``physicalai_venv`` (pyarrow + av + opencv + nvidia-ncore for the FTheta model).
"""

from __future__ import annotations

import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

# The camera (FTheta) path needs the ncore SDK; the LiDAR path does NOT (draco + pyarrow only).
# Import it softly so PhysicalAIClip's LiDAR surface works in venvs without the SDK (e.g. the
# LTX trainer venv, where the fused lidar->VAE job runs). Camera methods raise if it's missing.
try:
    from src.ftheta_rectify import (
        NUSCENES_H,
        NUSCENES_HFOV_DEG,
        NUSCENES_W,
        apply_rectifier,
        build_rectifier_from_params,
        ftheta_params_from_json,
    )
    _FTHETA_IMPORT_ERROR = None
except Exception as _e:  # noqa: BLE001 — ncore SDK absent: LiDAR-only use is still valid
    NUSCENES_W, NUSCENES_H, NUSCENES_HFOV_DEG = 1600, 900, 64.6   # plain constants, no SDK needed
    apply_rectifier = build_rectifier_from_params = ftheta_params_from_json = None
    _FTHETA_IMPORT_ERROR = _e


def _require_ftheta() -> None:
    if _FTHETA_IMPORT_ERROR is not None:
        raise ImportError(
            "the camera/FTheta path needs the ncore SDK (src.ftheta_rectify), which failed to "
            f"import here: {_FTHETA_IMPORT_ERROR!r}. The LiDAR surface does not need it."
        )

FRONT_WIDE = "camera_front_wide_120fov"
LIDAR_TOP = "lidar_top_360fov"


# ----- dataset-level enumeration / presence (read clip_index + feature_presence once) -----

def enumerate_candidates(data_root: str | Path, camera_id: str = FRONT_WIDE,
                         require_valid: bool = True) -> list[dict]:
    """All clips that HAVE the chosen camera (per ``feature_presence``) + the calibration
    we need, returned as dicts ``{uuid, chunk, split, valid}``. The ``chunk`` is needed to
    locate the per-clip calibration row, so we carry it from ``clip_index`` here.

    NOTE: ``feature_presence`` reflects what the dataset CONTAINS (NVIDIA side), not what is
    downloaded locally — callers still filter on local file existence (see ``has_local_files``).
    """
    data_root = Path(data_root)
    ci = pq.read_table(data_root / "clip_index.parquet",
                       columns=["clip_id", "clip_is_valid", "chunk", "split"])
    chunk_of = dict(zip(ci["clip_id"].to_pylist(), ci["chunk"].to_pylist()))
    split_of = dict(zip(ci["clip_id"].to_pylist(), ci["split"].to_pylist()))
    valid_of = dict(zip(ci["clip_id"].to_pylist(), ci["clip_is_valid"].to_pylist()))

    fp = pq.read_table(data_root / "metadata" / "feature_presence.parquet",
                       columns=["clip_id", camera_id, "egomotion",
                                "camera_intrinsics.offline", "sensor_extrinsics.offline"])
    fp = fp.to_pydict()
    out = []
    for i, uuid in enumerate(fp["clip_id"]):
        if not (fp[camera_id][i] and fp["egomotion"][i]
                and fp["camera_intrinsics.offline"][i] and fp["sensor_extrinsics.offline"][i]):
            continue
        if require_valid and not valid_of.get(uuid, False):
            continue
        out.append({"uuid": uuid, "chunk": chunk_of.get(uuid),
                    "split": split_of.get(uuid), "valid": valid_of.get(uuid)})
    return out


def has_local_files(data_root: str | Path, uuid: str, camera_id: str = FRONT_WIDE) -> bool:
    """True iff the camera mp4 + timestamps + egomotion are present locally (download
    completeness check — the colleague's snapshot is volatile / partially downloaded)."""
    d = Path(data_root)
    mp4 = d / "camera" / camera_id / f"{uuid}.{camera_id}.mp4"
    ts = d / "camera" / camera_id / f"{uuid}.{camera_id}.timestamps.parquet"
    eg = d / "labels" / "egomotion" / f"{uuid}.egomotion.parquet"
    inc = mp4.with_suffix(mp4.suffix + ".incomplete")
    return mp4.exists() and ts.exists() and eg.exists() and not inc.exists()


def list_clip_uuids(data_root: str | Path, camera_id: str = FRONT_WIDE) -> list[str]:
    """UUIDs that have the camera modality AND complete local files (for the extractor)."""
    return [c["uuid"] for c in enumerate_candidates(data_root, camera_id)
            if has_local_files(data_root, c["uuid"], camera_id)]


# ----- quaternion helpers (numpy-only SLERP; avoids a scipy runtime dependency) -----

def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(...,4) [x,y,z,w] unit quaternions -> (...,3,3) rotation matrices."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Per-row SLERP between unit quaternions q0,q1 (N,4) at fractions t (N,)."""
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    dot = np.sum(q0 * q1, axis=-1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)      # shortest path
    dot = np.abs(dot)
    out = np.empty_like(q0)
    lin = dot > 0.9995                            # near-parallel -> nlerp
    if lin.any():
        out[lin] = q0[lin] + t[lin, None] * (q1[lin] - q0[lin])
    sph = ~lin
    if sph.any():
        th0 = np.arccos(dot[sph]); s0 = np.sin(th0)
        a = np.sin((1 - t[sph]) * th0) / s0
        b = np.sin(t[sph] * th0) / s0
        out[sph] = a[:, None] * q0[sph] + b[:, None] * q1[sph]
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _T_from_qt(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(N,4)[x,y,z,w] + (N,3) -> (N,4,4) homogeneous transforms."""
    n = q.shape[0]
    T = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    T[:, :3, :3] = _quat_to_rotmat(q)
    T[:, :3, 3] = t
    return T


def _chunk_file(dir_: Path, prefix: str, chunk: int) -> Path | None:
    for name in (f"{prefix}.chunk_{int(chunk):04d}.parquet", f"{prefix}.chunk_{int(chunk)}.parquet"):
        p = dir_ / name
        if p.exists():
            return p
    hits = sorted(dir_.glob(f"{prefix}.chunk_*{int(chunk)}*.parquet"))
    return hits[0] if hits else None


class PhysicalAIClip:
    """One PhysicalAI-AV clip, exposing the camera frames / poses / intrinsics the
    nuScenes-style extractor needs — same public surface as :class:`NCoreClip`.
    Read-only; opens the mp4 lazily (pose-only paths never decode video)."""

    def __init__(self, uuid: str, data_root: str | Path, camera_id: str = FRONT_WIDE,
                 lidar_id: str = LIDAR_TOP, chunk: int | None = None):
        self.uuid = str(uuid)
        self.data_root = Path(data_root)
        self.camera_id = camera_id
        self.lidar_id = lidar_id
        self.clip_id = f"pai_{self.uuid}"
        self._chunk = chunk
        cam_dir = self.data_root / "camera" / camera_id
        self._mp4 = cam_dir / f"{self.uuid}.{camera_id}.mp4"
        self._ts_path = cam_dir / f"{self.uuid}.{camera_id}.timestamps.parquet"
        self._eg_path = self.data_root / "labels" / "egomotion" / f"{self.uuid}.egomotion.parquet"
        # lazy state
        self._ts = None              # (N,) int64 camera-frame timestamps (us), ordered by frame_index
        self._eg = None              # (ts(M,), quat(M,4), trans(M,3))
        self._params = None          # FThetaCameraModelParameters
        self._container = None       # av container
        self._gen = None             # frame generator
        self._next_idx = 0           # index the generator will yield next
        self._lidar_tbl = None       # per-clip spin table (from the chunk zip)
        self._lidar_mp = None        # lidar model_parameters dict (row-offset-spinning)

    # ----- camera frames / timing -----
    @property
    def num_frames(self) -> int:
        return int(self._cam_timestamps().shape[0])

    def timestamps_us(self) -> np.ndarray:
        """Per-frame camera timestamps (us), ordered by frame_index."""
        return self._cam_timestamps()

    def _cam_timestamps(self) -> np.ndarray:
        if self._ts is None:
            t = pq.read_table(self._ts_path, columns=["timestamp", "frame_index"]).to_pydict()
            order = np.argsort(np.asarray(t["frame_index"], dtype=np.int64))
            self._ts = np.asarray(t["timestamp"], dtype=np.int64)[order]
        return self._ts

    def frame_rgb(self, idx: int) -> np.ndarray:
        """Frame ``idx`` as HxWx3 uint8 RGB (sequential HEVC decode with a forward cursor —
        the extractor requests frames in non-decreasing order, so this is a single pass)."""
        import av
        idx = int(idx)
        if self._gen is None or idx < self._next_idx:
            if self._container is not None:
                self._container.close()
            self._container = av.open(str(self._mp4))
            self._gen = self._container.decode(video=0)
            self._next_idx = 0
        frame = None
        while self._next_idx <= idx:
            frame = next(self._gen)
            self._next_idx += 1
        return frame.to_ndarray(format="rgb24")

    # ----- poses (egomotion at the camera-frame timestamps, SLERP+lerp) -----
    def _egomotion(self):
        if self._eg is None:
            t = pq.read_table(self._eg_path,
                              columns=["timestamp", "qx", "qy", "qz", "qw", "x", "y", "z"]).to_pydict()
            ts = np.asarray(t["timestamp"], dtype=np.int64)
            order = np.argsort(ts)
            ts = ts[order]
            quat = np.stack([t["qx"], t["qy"], t["qz"], t["qw"]], axis=1).astype(np.float64)[order]
            trans = np.stack([t["x"], t["y"], t["z"]], axis=1).astype(np.float64)[order]
            self._eg = (ts, quat, trans)
        return self._eg

    def T_world_rig(self, frame_indices: np.ndarray) -> np.ndarray:
        """Per-frame rig(ego)->world 4x4 (== nuScenes ego_pose_matrix), interpolated from
        the egomotion log onto the requested camera frames' timestamps. (N,4,4)."""
        idx = np.asarray(frame_indices, dtype=np.int64)
        return self._pose_at_us(self.timestamps_us()[idx].astype(np.float64))

    def _pose_at_us(self, q_t: np.ndarray) -> np.ndarray:
        """rig(ego)->world 4x4 at ARBITRARY query timestamps (us), SLERP+lerp on the egomotion
        log. Shared by the camera-frame poses (T_world_rig) and the lidar-spin poses."""
        q_t = np.asarray(q_t, dtype=np.float64)
        ets, equat, etrans = self._egomotion()
        ets = ets.astype(np.float64)
        hi = np.clip(np.searchsorted(ets, q_t, side="left"), 1, len(ets) - 1)
        lo = hi - 1
        denom = (ets[hi] - ets[lo])
        alpha = np.clip(np.where(denom > 0, (q_t - ets[lo]) / denom, 0.0), 0.0, 1.0)
        q = _slerp(equat[lo], equat[hi], alpha)
        tr = etrans[lo] + alpha[:, None] * (etrans[hi] - etrans[lo])
        return _T_from_qt(q, tr)

    # ----- LiDAR (Hesai 128-beam row-offset-spinning; draco spins inside the chunk zips) -----
    # Mirrors NCoreClip's LiDAR surface so extract_physicalai_lidar reuses extract_ncore_lidar's
    # flow. The REAL points live in the ~30 GB chunk zip (member <uuid>.<lidar_id>.parquet, 199
    # draco-encoded spins); the tiny top-level per-clip parquet is timestamps-only (stripped).
    def _lidar_zip(self) -> Path:
        d = self.data_root / "lidar" / self.lidar_id
        return d / f"{self.lidar_id}.chunk_{self._chunk_id():04d}.zip"

    def _lidar_table(self) -> dict:
        """Per-clip spins {start, end (us), draco[list of bytes]}, read once from the chunk
        zip and sorted by spin_index."""
        if self._lidar_tbl is None:
            zp = self._lidar_zip()
            if not zp.exists():
                raise FileNotFoundError(f"lidar chunk zip absent (not downloaded / deleted): {zp}")
            with zipfile.ZipFile(zp) as z:
                raw = z.read(f"{self.uuid}.{self.lidar_id}.parquet")
            t = pq.read_table(io.BytesIO(raw)).to_pydict()
            order = np.argsort(np.asarray(t["spin_index"], dtype=np.int64))
            self._lidar_tbl = {
                "start": np.asarray(t["spin_start_timestamp"], dtype=np.int64)[order],
                "end":   np.asarray(t["spin_end_timestamp"], dtype=np.int64)[order],
                "draco": [t["draco_encoded_pointcloud"][int(i)] for i in order],
            }
        return self._lidar_tbl

    @property
    def lidar_num_frames(self) -> int:
        return len(self._lidar_table()["draco"])

    def lidar_timestamps_us(self) -> np.ndarray:
        """Per-spin timestamps (us) = spin midpoint. SAME clip-relative clock as the camera
        timestamps (verified), so nearest-frame matching against the RGB window works."""
        t = self._lidar_table()
        return ((t["start"] + t["end"]) // 2).astype(np.int64)

    def _lidar_model_params(self) -> dict:
        if self._lidar_mp is None:
            row = self._calib_row("lidar_intrinsics.offline", "lidar_intrinsics.offline",
                                  "lidar_name", self.lidar_id)
            assert row["model_type"] == "row-offset-spinning", f"unexpected lidar model: {row['model_type']}"
            mp = row["model_parameters"]
            self._lidar_mp = json.loads(mp) if isinstance(mp, str) else mp
        return self._lidar_mp

    def lidar_ring_lut(self) -> tuple[np.ndarray, np.ndarray]:
        """128-row ring LUT from ``row_elevations_rad`` (sorted ascending), mirroring
        NCore ``lidar_ring_lut``. Returns (row_of_ring, elev_of_row)."""
        elev = np.asarray(self._lidar_model_params()["row_elevations_rad"], dtype=np.float64).reshape(-1)
        order = np.argsort(elev)
        row_of_ring = np.empty(elev.shape[0], dtype=np.int64)
        row_of_ring[order] = np.arange(elev.shape[0])
        return row_of_ring, elev[order]

    def T_ego_lidar(self) -> np.ndarray:
        """LiDAR sensor -> ego(rig) 4x4 (== nuScenes T_ego_lidar), constant per clip, from the
        sensor extrinsics (sensor pose expressed in the rig frame)."""
        row = self._calib_row("sensor_extrinsics.offline", "sensor_extrinsics.offline",
                              "sensor_name", self.lidar_id)
        q = np.array([[row["qx"], row["qy"], row["qz"], row["qw"]]], dtype=np.float64)
        t = np.array([[row["x"], row["y"], row["z"]]], dtype=np.float64)
        return _T_from_qt(q, t)[0]

    def lidar_points(self, frame_idx: int) -> np.ndarray:
        """Valid returns of spin ``frame_idx`` as (N,5) = (x,y,z,intensity,row) in the LiDAR
        sensor frame — the SAME layout NCore ``lidar_points`` returns, so
        ``range_image.sweep_to_range_tensor`` consumes it directly. ``row`` is the per-point
        beam index (0..127, canonical order) derived by nearest canonical elevation (the draco
        stores NO explicit beam attribute; only valid returns are encoded, so no mask needed)."""
        import DracoPy
        m = DracoPy.decode(self._lidar_table()["draco"][int(frame_idx)])
        xyz = np.asarray(m.points, dtype=np.float32).reshape(-1, 3)                 # (N,3) sensor frame
        a = m.get_attribute_by_name("intensity")
        inten = next(v for v in a.values() if isinstance(v, np.ndarray)).reshape(-1).astype(np.float32)
        if inten.shape[0] != xyz.shape[0]:                                          # defensive
            inten = np.zeros(xyz.shape[0], dtype=np.float32)
        # derive beam row from elevation via the canonical 128 elevations (nearest neighbour)
        elev = np.asarray(self._lidar_model_params()["row_elevations_rad"], dtype=np.float64).reshape(-1)
        order = np.argsort(elev)
        e_sorted = elev[order]
        r = np.linalg.norm(xyz, axis=1)
        el = np.arcsin(np.clip(xyz[:, 2] / np.maximum(r, 1e-9), -1.0, 1.0))
        pos = np.clip(np.searchsorted(e_sorted, el), 1, len(e_sorted) - 1)
        left_closer = (el - e_sorted[pos - 1]) <= (e_sorted[pos] - el)
        row = order[np.where(left_closer, pos - 1, pos)].astype(np.float32)          # canonical beam idx
        return np.concatenate([xyz, inten[:, None], row[:, None]], axis=1)           # (N,5)

    def T_world_rig_at_lidar(self, lidar_indices: np.ndarray) -> np.ndarray:
        """Per-lidar-frame rig(ego)->world 4x4 (N,4,4), egomotion SLERP'd onto the spin-midpoint
        timestamps (same pose graph as the camera)."""
        idx = np.asarray(lidar_indices, dtype=np.int64)
        return self._pose_at_us(self.lidar_timestamps_us()[idx].astype(np.float64))

    def _chunk_id(self) -> int:
        if self._chunk is None:
            ci = pq.read_table(self.data_root / "clip_index.parquet", columns=["clip_id", "chunk"])
            m = pc.equal(ci["clip_id"], self.uuid)
            r = ci.filter(m).to_pydict()
            if not r["clip_id"]:
                raise KeyError(f"{self.uuid} not in clip_index.parquet")
            self._chunk = int(r["chunk"][0])
        return self._chunk

    def _calib_row(self, sub: str, prefix: str, name_col: str, name_val: str | None = None) -> dict:
        name_val = self.camera_id if name_val is None else name_val
        d = self.data_root / "calibration" / sub
        fp = _chunk_file(d, prefix, self._chunk_id())
        if fp is None:
            raise FileNotFoundError(f"no {prefix} chunk {self._chunk_id()} under {d}")
        t = pq.read_table(fp)
        m = pc.and_(pc.equal(t["clip_id"], self.uuid), pc.equal(t[name_col], name_val))
        r = t.filter(m).to_pydict()
        if not r["clip_id"]:
            raise KeyError(f"no {name_val} row for {self.uuid} in {fp.name}")
        return {k: r[k][0] for k in r}

    def cam_model_parameters(self):
        """SDK ``FThetaCameraModelParameters`` parsed from the calibration JSON (cached)."""
        _require_ftheta()
        if self._params is None:
            row = self._calib_row("camera_intrinsics.offline", "camera_intrinsics.offline", "camera_name")
            assert row["model_type"] == "ftheta", f"unexpected camera model: {row['model_type']}"
            self._params = ftheta_params_from_json(json.loads(row["model_parameters"]))
        return self._params

    def T_ego_cam(self) -> np.ndarray:
        """Camera->ego(rig) 4x4 (== nuScenes T_ego_cam), constant per clip, from the
        sensor extrinsics (sensor pose expressed in the rig frame)."""
        row = self._calib_row("sensor_extrinsics.offline", "sensor_extrinsics.offline", "sensor_name")
        q = np.array([[row["qx"], row["qy"], row["qz"], row["qw"]]], dtype=np.float64)
        t = np.array([[row["x"], row["y"], row["z"]]], dtype=np.float64)
        return _T_from_qt(q, t)[0]

    # ----- rectification (delegates to shared src/ftheta_rectify) -----
    def build_rectifier(self, out_w: int = NUSCENES_W, out_h: int = NUSCENES_H,
                        hfov_deg: float = NUSCENES_HFOV_DEG, device: str = "cpu"):
        _require_ftheta()
        return build_rectifier_from_params(
            self.cam_model_parameters(), self.frame_rgb(0).shape,
            out_w=out_w, out_h=out_h, hfov_deg=hfov_deg, device=device,
        )

    def rectified_frame(self, rect, idx: int, out_hw: tuple[int, int]) -> np.ndarray:
        return apply_rectifier(rect, self.frame_rgb(idx), out_hw)

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
            self._container = self._gen = None


def _selfcheck(data_root: str, uuid: str) -> None:
    """Smoke test on one clip (run inside physicalai_venv with the SDK importable)."""
    import math
    clip = PhysicalAIClip(uuid, data_root)
    n = clip.num_frames
    ts = clip.timestamps_us()
    print(f"clip_id={clip.clip_id}  camera={clip.camera_id}  frames={n}")
    print(f"  timestamps: {ts[:3]} ... span={(ts[-1]-ts[0])/1e6:.2f}s  dt~={np.median(np.diff(ts))/1e3:.1f}ms")
    img = clip.frame_rgb(0)
    print(f"  raw frame0 shape={img.shape} dtype={img.dtype}")
    rect, K, out_hw = clip.build_rectifier()
    rimg = clip.rectified_frame(rect, 0, out_hw)
    hfov = 2 * math.degrees(math.atan(out_hw[1] / (2 * K[0, 0])))
    print(f"  rectified frame0 shape={rimg.shape}  fx={K[0,0]:.2f}  HFOV={hfov:.2f} deg (target {NUSCENES_HFOV_DEG})")
    T = clip.T_world_rig(np.arange(min(n, 5)))
    R = T[0, :3, :3]
    print(f"  T_world_rig[0]=\n{T[0]}")
    print(f"  R orthonormal? det={np.linalg.det(R):.4f}  ||RtR-I||={np.linalg.norm(R.T@R-np.eye(3)):.2e}")
    print(f"  T_ego_cam=\n{clip.T_ego_cam()}")
    clip.close()


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("usage: python -m src.physicalai_io <data_root> <uuid>")
        raise SystemExit(2)
    _selfcheck(sys.argv[1], sys.argv[2])
