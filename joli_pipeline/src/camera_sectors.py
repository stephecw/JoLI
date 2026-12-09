"""Which camera of the nuScenes ring looks at which azimuth sector of the LiDAR range image.

The 6-camera ring model (``..._vae_v2_ring6_local``) restricts the inter-modal cross-attention to
tokens that look at the SAME PART OF THE WORLD: an RGB token of camera ``c`` may only read the LiDAR
tokens whose azimuth falls inside ``c``'s horizontal field of view (and conversely, a LiDAR token may
only read the cameras whose field of view contains its own azimuth). This module owns that mapping,
and nothing else: it turns the camera calibration and the range-image azimuth convention into a
static boolean table ``(n_cameras, lidar_latent_width)``.

Two conventions meet here and they do NOT agree, which is exactly why this lives in one place:

* the range image bins the azimuth of the **LiDAR sensor frame**, where column 0 looks to the
  vehicle's right and ego-forward sits at sensor azimuth ≈ +90° (see ``range_image.col_of_azimuth``
  and the ``selfflow._front_fov_columns`` entry of ``errors.md``, where forgetting this put a front
  sector 90° off);
* the cameras are given in the **ego frame** by ``T_ego_cam``.

Everything below is in ego-frame degrees, in ``(-180, 180]``, and the conversion from the sensor
frame is a single constant (``LIDAR_FORWARD_AZIMUTH_DEG``).

The sectors are MEASURED, not assumed. ``CAMERA_SECTORS_DEG`` is the widest sector each camera ever
covers over the whole ``nuscenes_clips_ring`` train split (6288 clips per camera): for each clip the
optical axis yaw comes from ``T_ego_cam`` and the horizontal field of view from ``2*atan(W/2fx)``,
and we keep the smallest lower bound and the largest upper bound. The calibration moves a little from
scene to scene (up to 3.4° of yaw on CAM_RIGHT), so taking the union over the split guarantees the
table never drops a direction a camera actually sees. The val split's sectors are strictly inside
these bounds.
"""

from __future__ import annotations

import numpy as np

from .range_image import RangeImageConfig

# Ring order of the nuScenes cameras, the canonical token order of the multi-camera dataset.
RING_CAMERAS = ("front", "left", "backleft", "back", "backright", "right")

# Ego-frame azimuth sector of each camera, in degrees: (lower bound, upper bound) of the union over
# the train split. "back" is written beyond 180° so that its sector stays a single interval instead
# of wrapping; every comparison below is done cyclically anyway.
CAMERA_SECTORS_DEG: dict[str, tuple[float, float]] = {
    "front": (-32.620, 33.143),
    "left": (21.600, 87.794),
    "backleft": (76.061, 141.410),
    "back": (133.913, 224.588),
    "backright": (-145.143, -78.345),
    "right": (-90.059, -21.872),
}

# Ego-forward in the LiDAR SENSOR azimuth convention of ``range_image`` (LIDAR_TOP is yawed ≈ -90°).
# Measured at 89.95° over 20 val clips by ``scripts/viz_range_camera_fov.py``.
LIDAR_FORWARD_AZIMUTH_DEG = 90.0

# Added on both sides of every camera sector before the columns are assigned. It absorbs the residual
# between the nominal -90° sensor yaw and the real one (measured 0.7° against the stored ray
# directions) plus the last fraction of a degree of calibration spread. Widening a sector can only
# ADD a camera to a column, never remove one, so the margin is the safe direction: no token ever ends
# up unable to read the camera that sees it.
SECTOR_MARGIN_DEG = 1.5


def wrap180(a):
    """Fold an angle in degrees into ``(-180, 180]``."""
    return -((-np.asarray(a, dtype=np.float64) + 180.0) % 360.0 - 180.0)


def latent_column_azimuth_spans(lidar_w: int, cfg: RangeImageConfig | None = None) -> np.ndarray:
    """``(lidar_w, 2)`` ego-frame azimuth span ``[start, end]`` (degrees) of each LATENT column.

    A latent column of the range-image VAE covers ``cfg.W / lidar_w`` native azimuth bins — 32 bins,
    i.e. 11.25°, on the 8x8x32 grid of the v2 LiDAR latents. ``end`` is always ``start`` plus that
    width (the spans are returned unwrapped, so a span may run past 180°).
    """
    cfg = cfg or RangeImageConfig()
    assert cfg.W % lidar_w == 0, f"latent width {lidar_w} does not divide the native width {cfg.W}"
    per = cfg.W // lidar_w
    native_edges = np.arange(lidar_w + 1, dtype=np.float64) * per          # left edge of each column
    az_sensor = native_edges / cfg.W * 360.0                              # sensor frame, [0, 360]
    az_ego = az_sensor - LIDAR_FORWARD_AZIMUTH_DEG
    start = wrap180(az_ego[:-1])
    return np.stack([start, start + 360.0 / lidar_w], axis=1)


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    """Do the cyclic angular intervals ``[a0, a1]`` and ``[b0, b1]`` (degrees) share any direction?"""
    for shift in (-360.0, 0.0, 360.0):
        if a0 + shift < b1 and a1 + shift > b0:
            return True
    return False


def camera_sector_column_mask(
    cameras: tuple[str, ...] | list[str],
    lidar_w: int,
    margin_deg: float = SECTOR_MARGIN_DEG,
    cfg: RangeImageConfig | None = None,
) -> np.ndarray:
    """``(n_cameras, lidar_w)`` boolean table: True where that camera sees that latent column.

    A column belongs to a camera as soon as their angular spans OVERLAP, so a column straddling the
    ~9° where two neighbouring cameras overlap belongs to both (user decision, 2026-09-18): the
    relation stays symmetric between the two cross-attention directions and no camera gets its field
    of view cut in the middle. On the 32-column grid each column has one or two cameras and each
    camera has 6 to 9 columns.
    """
    spans = latent_column_azimuth_spans(lidar_w, cfg)
    out = np.zeros((len(cameras), lidar_w), dtype=bool)
    for i, cam in enumerate(cameras):
        assert cam in CAMERA_SECTORS_DEG, f"unknown camera {cam!r}; known: {sorted(CAMERA_SECTORS_DEG)}"
        lo, hi = CAMERA_SECTORS_DEG[cam]
        lo, hi = lo - margin_deg, hi + margin_deg
        for w, (a0, a1) in enumerate(spans):
            out[i, w] = _intervals_overlap(float(a0), float(a1), lo, hi)
    assert out.any(axis=0).all(), "some latent column is seen by no camera — the ring must cover 360°"
    assert out.any(axis=1).all(), "some camera sees no latent column"
    return out


def describe(cameras: tuple[str, ...] | list[str], lidar_w: int) -> str:
    """Human-readable dump of the table (used by the self-check and the job preflights)."""
    m = camera_sector_column_mask(cameras, lidar_w)
    spans = latent_column_azimuth_spans(lidar_w)
    lines = [f"latent width {lidar_w} ({360.0 / lidar_w:.2f}° per column), cameras {list(cameras)}"]
    for i, cam in enumerate(cameras):
        cols = np.nonzero(m[i])[0]
        lines.append(f"  {cam:10s} {CAMERA_SECTORS_DEG[cam]}  ->  {m[i].sum():2d} columns {cols.tolist()}")
    for w, (a0, a1) in enumerate(spans):
        seen = [cameras[i] for i in np.nonzero(m[:, w])[0]]
        lines.append(f"  col {w:2d} [{a0:8.2f},{a1:8.2f}] -> {seen}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- self-check


def _run_tests() -> None:
    import json
    import os
    from pathlib import Path

    W_LAT = 32
    m = camera_sector_column_mask(RING_CAMERAS, W_LAT)
    per_col = m.sum(axis=0)
    assert per_col.min() == 1 and per_col.max() == 2, f"columns per camera count {np.unique(per_col)}"
    print(f"[1] OK every column has 1 or 2 cameras (mean {per_col.mean():.2f})")

    per_cam = m.sum(axis=1)
    assert per_cam.min() >= 6, f"a camera got too few columns: {per_cam}"
    assert per_cam.sum() == per_col.sum()
    print(f"[2] OK columns per camera: {dict(zip(RING_CAMERAS, per_cam.tolist()))}")

    # The table must be rotation-consistent: shifting every sector by one full column shifts the
    # table by one column.
    spans = latent_column_azimuth_spans(W_LAT)
    widths = spans[:, 1] - spans[:, 0]
    assert np.allclose(widths, 360.0 / W_LAT), widths
    assert np.allclose(np.diff(wrap180(spans[:, 0] + 1e-9)) % 360.0, 360.0 / W_LAT)
    print(f"[3] OK column spans are {360.0 / W_LAT:.2f}° wide and contiguous, col 0 starts at "
          f"{spans[0, 0]:.2f}°")

    # A camera's columns are contiguous on the ring (no hole in a field of view).
    for i, cam in enumerate(RING_CAMERAS):
        cols = np.nonzero(m[i])[0]
        # Rotate the ring so the camera's first column sits at 0, then the columns must be 0..n-1.
        start = next(int(c) for c in cols if not m[i, (int(c) - 1) % W_LAT])
        rolled = np.sort((cols - start) % W_LAT)
        assert (rolled == np.arange(len(cols))).all(), f"{cam} has a hole in its columns: {cols}"
    print("[4] OK each camera's columns are contiguous on the ring")

    # Only neighbouring cameras may share a column.
    for w in range(W_LAT):
        idx = np.nonzero(m[:, w])[0]
        if len(idx) == 2:
            d = abs(int(idx[0]) - int(idx[1]))
            assert min(d, len(RING_CAMERAS) - d) == 1, f"column {w} shared by non-adjacent cameras {idx}"
    print("[5] OK a shared column is only ever shared by two adjacent cameras")

    # Against the REAL data: the stored LiDAR ray directions give each latent column's ego azimuth
    # directly, so they check the sensor->ego convention (the 90° pitfall) end to end.
    root = Path(os.path.expanduser("data/nuscenes_clips_ring/train/.precomputed"))
    ray_dir = root / "ray_geom_lidar"
    if ray_dir.is_dir():
        import torch

        files = sorted(ray_dir.glob("*.pt"))[:20]
        worst = 0.0
        for f in files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            r = d["rays"].reshape(d["num_frames"], d["height"], d["width"], 6).float()
            dirs = r[0, :, :, 3:6]                                   # frame 0 ~ the ego frame itself
            az = np.degrees(np.arctan2(dirs[..., 1], dirs[..., 0]).numpy()).mean(axis=0)
            centres = spans[:, 0] + 180.0 / d["width"]
            worst = max(worst, float(np.abs(wrap180(az - centres)).max()))
        assert worst < 2.0, f"column azimuths disagree with the stored rays by {worst:.2f}°"
        print(f"[6] OK column azimuths match the stored LiDAR rays within {worst:.2f}° "
              f"(margin is {SECTOR_MARGIN_DEG}°, on {len(files)} clips)")
    else:
        print("[6] SKIP (ring dataset not mounted here)")

    # Against the frozen CAM_FRONT band of range_image, measured by a rigorous reprojection.
    from .range_image import FRONT_FOV_COLS

    cfg = RangeImageConfig()
    per = cfg.W // W_LAT
    front_latent = sorted({c // per for c in range(FRONT_FOV_COLS[0], FRONT_FOV_COLS[1] + 1)})
    ours = np.nonzero(m[RING_CAMERAS.index("front")])[0].tolist()
    assert set(front_latent) <= set(ours), (
        f"the rigorously measured CAM_FRONT band {front_latent} is not covered by {ours}")
    print(f"[7] OK the measured CAM_FRONT band {front_latent} is inside our columns {ours}")

    print("\n" + describe(RING_CAMERAS, W_LAT))
    print("\nALL CAMERA-SECTOR SELF-CHECKS PASSED")


if __name__ == "__main__":
    _run_tests()
