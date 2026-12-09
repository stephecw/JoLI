"""Reader for the Waymo Open Dataset (WOD) perception v1.4.3 tfrecords, without TensorFlow.

Used to build the Waymo val clips of the trajectory-control evaluation (MAD, arXiv:2601.09452,
Table 3), see ``scripts/build_waymo_clips.py``. A tfrecord is read record by record (uint64 length,
uint32 CRC, payload, uint32 CRC) and each payload is a ``waymo.open_dataset.Frame`` decoded with the
official protos vendored in ``third_party/waymo_protos`` (generated for protobuf 6, v3dpa venv).

Conventions, all from the official ``dataset.proto`` comments unless stated otherwise:

* **Vehicle frame**: x forward, y left, z up. Origin on the ground (checked 2026-09-17: the bottom of
  the 3D vehicle boxes within 25 m sits at z = -0.05 m). This is the ego convention of nuScenes and
  PhysicalAI, so ``T_ego0_ego`` / ``traj_xyz_ego`` mean the same thing on the three datasets.
* **Camera frame (Waymo)**: x along the optical axis (out of the lens), y left, z up. It is NOT the
  OpenCV frame (x right, y down, z forward) that every consumer of our cam JSON assumes (raxels, UCPE
  rays, the OccAny+/MapAnything extractors), hence :data:`OPENCV_TO_WAYMO_CAM` and
  :func:`opencv_T_vehicle_cam`. ``CameraCalibration.extrinsic`` maps camera -> vehicle.
* **Intrinsics**: ``[f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3]``, pinhole + OpenCV distortion model.
* **Poses**: ``CameraImage.pose`` is the vehicle -> global pose at ``CameraImage.pose_timestamp``
  (seconds). ``Frame.pose`` is only "roughly the middle of the frame" and ``Frame.timestamp_micros``
  is the start of the top-LiDAR sweep, which does NOT correspond to ``Frame.pose``: never pair them.
  We interpolate the camera image poses at their own timestamps.
* The FRONT camera is a rolling shutter (readout ~44 ms, right->left or left->right depending on the
  vehicle); like nuScenes, we treat each image as taken at ``pose_timestamp``.

Self-test (no data needed): ``python -m src.waymo_io``.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

WOD_ROOT = Path("data/waymo_open_dataset_v_1_4_3")
CAMERA_FRONT = 1   # CameraName.FRONT
LASER_TOP = 1      # LaserName.TOP

# Columns = OpenCV camera axes (x right, y down, z forward) expressed in the Waymo camera axes
# (x forward, y left, z up):  x_cv -> -y_w,  y_cv -> -z_w,  z_cv -> +x_w.
OPENCV_TO_WAYMO_CAM = np.array([[0.0, 0.0, 1.0, 0.0],
                                [-1.0, 0.0, 0.0, 0.0],
                                [0.0, -1.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 1.0]])


def iter_records(path: str | Path):
    """Raw payloads of a TFRecord file (length / CRC framing read by hand, CRCs not checked)."""
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            payload = f.read(n)
            if len(payload) != n or len(f.read(4)) != 4:
                raise IOError(f"truncated record in {path}")
            yield payload


def iter_frames(path: str | Path):
    """``dataset_pb2.Frame`` objects of a tfrecord, in file order."""
    from waymo_open_dataset import dataset_pb2
    for payload in iter_records(path):
        frame = dataset_pb2.Frame()
        frame.ParseFromString(payload)
        yield frame


def mat44(transform) -> np.ndarray:
    """Row-major 16-value ``Transform`` -> (4, 4) float64."""
    return np.asarray(list(transform.transform), dtype=np.float64).reshape(4, 4)


def opencv_T_vehicle_cam(extrinsic_waymo: np.ndarray) -> np.ndarray:
    """Waymo camera->vehicle extrinsic (Waymo camera axes) -> camera->vehicle with OpenCV camera axes."""
    return np.asarray(extrinsic_waymo, dtype=np.float64) @ OPENCV_TO_WAYMO_CAM


def camera_calibration(frame, name: int = CAMERA_FRONT) -> dict:
    for cc in frame.context.camera_calibrations:
        if cc.name == name:
            f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3 = list(cc.intrinsic)
            return {
                "K": np.array([[f_u, 0.0, c_u], [0.0, f_v, c_v], [0.0, 0.0, 1.0]]),
                "dist": np.array([k1, k2, p1, p2, k3]),       # OpenCV order
                "extrinsic_waymo": mat44(cc.extrinsic),        # camera (Waymo axes) -> vehicle
                "wh": (int(cc.width), int(cc.height)),
                "rolling_shutter_direction": int(cc.rolling_shutter_direction),
            }
    raise KeyError(f"camera {name} not in the context of segment {frame.context.name}")


def laser_calibration(frame, name: int = LASER_TOP) -> dict:
    for lc in frame.context.laser_calibrations:
        if lc.name == name:
            inc = np.asarray(list(lc.beam_inclinations), dtype=np.float64)
            return {"extrinsic": mat44(lc.extrinsic), "beam_inclinations_rad": inc}
    raise KeyError(f"laser {name} not in the context of segment {frame.context.name}")


def camera_image(frame, name: int = CAMERA_FRONT):
    for im in frame.images:
        if im.name == name:
            return im
    return None


def scan_segment(path: str | Path, camera: int = CAMERA_FRONT) -> dict:
    """One pass over a segment: context, calibrations and, per record, the camera image pose + time.

    Records without an image of ``camera`` are kept (``pose_ts`` None) so record indices stay the
    file indices used later to decode the pixels.
    """
    out = {"tfrecord": Path(path).name, "records": []}
    for k, fr in enumerate(iter_frames(path)):
        if k == 0:
            c = fr.context
            out.update(name=c.name, time_of_day=c.stats.time_of_day, location=c.stats.location,
                       weather=c.stats.weather, camera=camera_calibration(fr, camera),
                       laser_top=laser_calibration(fr, LASER_TOP))
        im = camera_image(fr, camera)
        rec = {"record": k, "frame_ts_us": int(fr.timestamp_micros)}
        if im is not None:
            rec.update(pose_ts=float(im.pose_timestamp), pose=mat44(im.pose),
                       velocity=[im.velocity.v_x, im.velocity.v_y, im.velocity.v_z])
        out["records"].append(rec)
    return out


def decode_images(path: str | Path, records: set[int], camera: int = CAMERA_FRONT) -> dict[int, np.ndarray]:
    """RGB uint8 images of ``camera`` for the given record indices (one pass over the file)."""
    import cv2
    want = set(int(r) for r in records)
    out: dict[int, np.ndarray] = {}
    for k, fr in enumerate(iter_frames(path)):
        if k in want:
            im = camera_image(fr, camera)
            if im is None:
                raise KeyError(f"record {k} of {path} has no camera {camera} image")
            bgr = cv2.imdecode(np.frombuffer(im.image, dtype=np.uint8), cv2.IMREAD_COLOR)
            out[k] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if len(out) == len(want):
                break
    missing = want - set(out)
    if missing:
        raise KeyError(f"{path}: records {sorted(missing)[:5]} not found")
    return out


# ── pose interpolation ─────────────────────────────────────────────────────────────────────────

def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()          # (x, y, z, w)


def interpolate_poses(ts: np.ndarray, poses: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """(N,4,4) poses at increasing times ``ts`` -> (M,4,4) at ``t_query`` (inside [ts[0], ts[-1]]).

    Translation: linear between the two bracketing poses. Rotation: spherical linear interpolation
    (scipy ``Slerp``). No extrapolation: a query outside the span raises.
    """
    from scipy.spatial.transform import Rotation, Slerp
    ts = np.asarray(ts, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    tq = np.asarray(t_query, dtype=np.float64)
    if np.any(np.diff(ts) <= 0):
        raise ValueError("pose timestamps must be strictly increasing")
    eps = 1e-9
    if tq.min() < ts[0] - eps or tq.max() > ts[-1] + eps:
        raise ValueError(f"query [{tq.min():.6f}, {tq.max():.6f}] outside pose span [{ts[0]:.6f}, {ts[-1]:.6f}]")
    tq = np.clip(tq, ts[0], ts[-1])
    out = np.tile(np.eye(4), (len(tq), 1, 1))
    for k in range(3):
        out[:, k, 3] = np.interp(tq, ts, poses[:, k, 3])
    slerp = Slerp(ts, Rotation.from_matrix(poses[:, :3, :3]))
    out[:, :3, :3] = slerp(tq).as_matrix()
    return out


def relative_to_first(poses: np.ndarray) -> np.ndarray:
    """(N,4,4) vehicle->global -> (N,4,4) T_ego0_ego = inv(pose_0) @ pose_t."""
    poses = np.asarray(poses, dtype=np.float64)
    return np.linalg.inv(poses[0]) @ poses


def yaw_of(T: np.ndarray) -> np.ndarray:
    """Yaw about +z of (..., 4, 4) ego transforms (x forward): atan2(R10, R00)."""
    T = np.asarray(T)
    return np.arctan2(T[..., 1, 0], T[..., 0, 0])


# ── image geometry ─────────────────────────────────────────────────────────────────────────────

_MAPS: dict = {}


def undistort(img: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Remove the lens distortion, keeping the SAME pinhole matrix K (no rescale, no black border:
    the few edge pixels whose source lies just outside the sensor replicate the border)."""
    import cv2
    h, w = img.shape[:2]
    key = (h, w, tuple(np.round(K.ravel(), 6)), tuple(np.round(dist, 9)))
    if key not in _MAPS:
        _MAPS.clear()
        _MAPS[key] = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    m1, m2 = _MAPS[key]
    return cv2.remap(img, m1, m2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def undistort_source_offset_px(K: np.ndarray, dist: np.ndarray, wh: tuple[int, int],
                               crop_top: int = 0, crop_h: int | None = None) -> dict:
    """How far (px) the undistorted pixels of the kept rows are from where they are read in the raw
    image, and how many read outside the sensor (then replicated). Diagnostic for the gate."""
    import cv2
    w, h = wh
    crop_h = h - 2 * crop_top if crop_h is None else crop_h
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    sl = slice(crop_top, crop_top + crop_h)
    d = np.hypot(m1[sl] - xs[sl], m2[sl] - ys[sl])
    outside = (m1[sl] < 0) | (m1[sl] > w - 1) | (m2[sl] < 0) | (m2[sl] > h - 1)
    return {"max_px": float(d.max()), "p99_px": float(np.percentile(d, 99)),
            "outside_frac": float(outside.mean())}


def project_points(p_vehicle: np.ndarray, T_vehicle_cam_cv: np.ndarray, K: np.ndarray,
                   dist: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vehicle-frame points (N,3) -> pixels (N,2) and depth (N,) with an OpenCV-axes camera.
    ``dist`` None = ideal pinhole (the undistorted image)."""
    import cv2
    T_cam_vehicle = np.linalg.inv(T_vehicle_cam_cv)
    p_cam = (T_cam_vehicle[:3, :3] @ np.asarray(p_vehicle, dtype=np.float64).T).T + T_cam_vehicle[:3, 3]
    z = p_cam[:, 2]
    if dist is None:
        uv = (K[:2, :2] @ (p_cam[:, :2] / z[:, None]).T).T + K[:2, 2]
    else:
        uv, _ = cv2.projectPoints(p_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        uv = uv.reshape(-1, 2)
    return uv, z


def box_corners(box) -> np.ndarray:
    """8 corners (vehicle frame) of a 7-DOF ``Label.Box`` (length along its heading)."""
    c, s = np.cos(box.heading), np.sin(box.heading)
    dx, dy, dz = box.length / 2.0, box.width / 2.0, box.height / 2.0
    local = np.array([[sx * dx, sy * dy, sz * dz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return local @ R.T + np.array([box.center_x, box.center_y, box.center_z])


def _run_tests() -> None:
    # 1. axes: the OpenCV optical axis is the vehicle forward axis for an identity Waymo extrinsic,
    #    OpenCV x (right) is vehicle -y, OpenCV y (down) is vehicle -z.
    T = opencv_T_vehicle_cam(np.eye(4))
    assert np.allclose(T[:3, :3] @ [0, 0, 1], [1, 0, 0])
    assert np.allclose(T[:3, :3] @ [1, 0, 0], [0, -1, 0])
    assert np.allclose(T[:3, :3] @ [0, 1, 0], [0, 0, -1])
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
    # 2. a point 10 m ahead, 1 m left, 0.5 m up of the camera projects left of and above the centre
    K = np.array([[2000.0, 0, 960], [0, 2000.0, 640], [0, 0, 1]])
    E = np.eye(4); E[:3, 3] = [1.5, 0.0, 2.1]
    uv, z = project_points(np.array([[11.5, 1.0, 2.6]]), opencv_T_vehicle_cam(E), K)
    assert np.isclose(z[0], 10.0) and uv[0, 0] < 960 and uv[0, 1] < 640
    assert np.allclose(uv[0], [960 - 200, 640 - 100])
    # 3. interpolation: constant velocity + constant yaw rate are reproduced exactly at mid-points
    ts = np.array([0.0, 0.1, 0.2, 0.3])
    P = np.tile(np.eye(4), (4, 1, 1))
    for i, t in enumerate(ts):
        a = 0.2 * t
        P[i, :3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
        P[i, :3, 3] = [15.0 * t + 100.0, 2.0 * t, 0.0]
    Q = interpolate_poses(ts, P, np.array([0.05, 1 / 12.0, 0.25]))
    for q, t in zip(Q, [0.05, 1 / 12.0, 0.25]):
        assert np.allclose(q[:3, 3], [15.0 * t + 100.0, 2.0 * t, 0.0])
        assert np.isclose(yaw_of(q), 0.2 * t)
    rel = relative_to_first(P)
    assert np.allclose(rel[0], np.eye(4)) and np.isclose(yaw_of(rel[-1]), 0.2 * 0.3)
    try:
        interpolate_poses(ts, P, np.array([0.31]))
        raise AssertionError("extrapolation must raise")
    except ValueError:
        pass
    # 4. undistortion with zero coefficients is the identity
    img = (np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(48, 64, 3)
    Ks = np.array([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]])
    assert np.array_equal(undistort(img, Ks, np.zeros(5)), img)
    # 5. box corners: an axis-aligned box centred at (10, 0, 1) spans x in [8, 12]
    class _B:
        center_x, center_y, center_z, length, width, height, heading = 10.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0
    c = box_corners(_B)
    assert np.allclose(c.min(0), [8, -1, 0]) and np.allclose(c.max(0), [12, 1, 2])
    print("waymo_io self-test: OK (axes, projection, pose interpolation, undistortion, box corners)")


if __name__ == "__main__":
    _run_tests()
