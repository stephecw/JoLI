"""Range-image projection for nuScenes LiDAR sweeps (RangeLDM recipe, LTX-VAE friendly).

Build a ``(3, H, W)`` range image from a single LiDAR sweep, in the **LiDAR sensor
frame**, following the RangeLDM recipe (https://github.com/woodwindhu/rangeldm)
adapted so the tensor lands in the LTX VAE's ~[-1, 1] input distribution:

  - row    = ring index, with the 32 rings **sorted by elevation** so rows are
             spatially ordered (exact beam assignment read from the .bin — no
             Hough/elevation voting).
  - column = azimuth ``atan2(y, x)`` binned over ``W`` (360° wrap); on collision
             the **nearest** point (smallest range) is kept.
  - channels = ``(range, intensity, validity mask)``. RangeLDM stores only the
             first two; the mask is added for the RGB VAE and to handle raydrop.

Normalisation (RangeLDM s50-style):
  - range:     ``clip(r, 0, range_clip_max) -> (r - 50) / 50`` ; empties -> sentinel.
  - intensity: ``i / 255 * 2 - 1``                              ; empties -> sentinel.
  - mask:      ``+1`` where a point landed, else ``-1``.

The LTX VAE compresses ×32 spatially, so the native 32 rings would collapse to a
single latent row. We upsample the height ``32 -> 256`` (nearest) **before** the
VAE so the beam dimension survives (256 / 32 = 8 latent rows).

Pure numpy/torch (no nuscenes-devkit, no diffusers) so it imports in any env and is
CPU unit-testable. Run ``python -m src.range_image`` for the self-test, or
``python -m src.range_image --build-lut --bins a.bin b.bin ...`` to freeze the
ring→elevation LUT used by the precompute/eval scripts.
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class RangeImageConfig:
    H_native: int = 32          # LIDAR_TOP beams (HDL-32E)
    W: int = 1024               # azimuth bins
    H_up: int = 256             # upsampled height before the VAE (×8 of 32)
    min_range: float = 1.0      # drop self-hits / too-close returns (metres)
    range_clip_max: float = 80.0
    range_center: float = 50.0  # RangeLDM s50 convention
    range_scale: float = 50.0
    sentinel: float = -1.0      # empty / raydrop fill for the range & intensity channels
    mask_lo: float = -1.0       # mask value for empty cells
    mask_hi: float = 1.0        # mask value for filled cells
    intensity_max: float = 255.0


# --------------------------------------------------------------- geometry ---
# Single-sourced azimuth/elevation <-> cell mapping. Forward projection and the
# inverse round-trip BOTH go through these so they can never drift apart.

def col_of_azimuth(az, cfg: RangeImageConfig):
    """Azimuth (rad, any range) -> column index in ``[0, W)`` with 360° wrap.

    Convention: column 0 at ``az = 0``, increasing CCW. ⚠️ The azimuth is the one of
    the **LiDAR SENSOR frame** (``project_sweep`` bins ``atan2(y, x)`` of sensor-frame
    points) — NOT the ego frame. LIDAR_TOP is yawed ≈ −90°, so **ego-forward sits at
    sensor azimuth ≈ +90°, i.e. column W/4** (measured 89.95° over 20 val clips), and
    column 0 looks to the vehicle's **right**. Anything selecting a front sector by
    ``|azimuth_of_col(c)| <= hfov/2`` is 90° off (see ``FRONT_FOV_COLS`` below and the
    ``selfflow._front_fov_columns`` entry in ``errors.md``).
    Works on scalars and arrays.
    """
    a = np.asarray(az, dtype=np.float64) % TWO_PI
    col = np.floor(a / TWO_PI * cfg.W).astype(np.int64) % cfg.W
    return col


def azimuth_of_col(col, cfg: RangeImageConfig):
    """Column index -> azimuth (rad) at the **bin centre**, in ``[0, 2π)``."""
    return (np.asarray(col, dtype=np.float64) + 0.5) / cfg.W * TWO_PI


def ring_elevation_of_row(row, elev_of_row: np.ndarray):
    """Row index -> the beam's representative elevation (rad)."""
    return elev_of_row[np.asarray(row)]


# ------------------------------------------------- front-camera FOV band ---
# Frozen (row, column) band of the native 32×1024 range image that CAM_FRONT sees.
#
# Measured 2026-07-28 on 20 random val clips × 3 frames with the RIGOROUS per-cell
# reprojection of ``scripts/viz_range_camera_fov.py`` (rebuild the sensor-frame point
# from (range, elev_of_row, azimuth_of_col), push it through
# ``T_cam_lidar = inv(T_ego_cam) @ T_ego_lidar`` and ``K``, keep iff ``z > 0`` and
# ``(u, v)`` lands inside the native 1600×900 image — cam↔LiDAR parallax included):
#
#   - ego-forward sits at SENSOR azimuth 89.95° (spread 89.88–90.03° over the clips)
#     -> column 256, NOT column 0.
#   - visible columns 167..351: 185 cols = 65.04°, matching the 64.6° CAM_FRONT HFOV;
#     contiguous, no 0/2π wrap.
#   - visible rows: 0..9 are NEVER visible (elev ≤ −18.5° -> ground closer than the
#     image bottom); 11..31 are ~fully visible inside the azimuth band; row 10
#     (elev −17.15°) is partial (~24% within the band) and is KEPT — the band must
#     never drop a cell the camera does see.
#
# The band keeps 11.2% of the returns and reproduces the rigorous per-frame mask
# almost exactly, while staying static (no dependence on the frame's content).
# The RGB clips are a pure 900×1600 -> 448×768 resize (``plucker.scale_intrinsics``,
# no crop), so the native image bounds ARE the clip's field of view.
FRONT_FOV_ROWS = (10, 31)      # inclusive native beam rows (0 = lowest elevation)
FRONT_FOV_COLS = (167, 351)    # inclusive azimuth columns of the W=1024 grid


def front_camera_fov_mask(cfg: RangeImageConfig,
                          rows: tuple[int, int] = FRONT_FOV_ROWS,
                          cols: tuple[int, int] = FRONT_FOV_COLS,
                          height: int | None = None) -> np.ndarray:
    """Boolean ``(H, W)`` mask: True for cells inside the CAM_FRONT band.

    ``height`` defaults to ``cfg.H_native``; pass ``cfg.H_up`` to get the mask on the
    upsampled grid (the row band is repeated by the same ×8 nearest stride the
    upsample uses, so masking before or after ``upsample_range_image`` is identical).
    ``cols`` may wrap (``col_lo > col_hi``); the measured band does not.
    """
    H = int(cfg.H_native if height is None else height)
    assert H % cfg.H_native == 0, f"height {H} is not a multiple of H_native {cfg.H_native}"
    stride = H // cfg.H_native
    r0, r1 = int(rows[0]), int(rows[1])
    c0, c1 = int(cols[0]), int(cols[1])
    assert 0 <= r0 <= r1 < cfg.H_native, f"bad row band {rows} for H_native={cfg.H_native}"
    assert 0 <= c0 < cfg.W and 0 <= c1 < cfg.W, f"bad col band {cols} for W={cfg.W}"

    rowm = np.zeros(cfg.H_native, dtype=bool)
    rowm[r0:r1 + 1] = True
    rowm = np.repeat(rowm, stride)                    # (H,)

    colm = np.zeros(cfg.W, dtype=bool)
    if c0 <= c1:
        colm[c0:c1 + 1] = True
    else:                                             # wrapping band
        colm[c0:] = True
        colm[:c1 + 1] = True
    return rowm[:, None] & colm[None, :]              # (H, W)


_FOV_KEEP_CACHE: dict[tuple, torch.Tensor] = {}


def _fov_keep_mask(cfg: RangeImageConfig, rows, cols, height: int, device) -> torch.Tensor:
    """Cached torch version of :func:`front_camera_fov_mask` on ``device``.

    The mask depends only on ``(cfg grid, rows, cols, height)`` — all constant for a whole run
    — but ``mask_range_image_to_fov`` is called once per frame, so rebuilding the numpy mask
    and re-copying it host->device every time was pure overhead. Only ever read (indexed by
    ``torch.where``), so one shared tensor per ``(key, device)`` is safe.
    """
    key = (int(cfg.H_native), int(cfg.W), int(height),
           (int(rows[0]), int(rows[1])), (int(cols[0]), int(cols[1])), str(device))
    keep = _FOV_KEEP_CACHE.get(key)
    if keep is None:
        keep = torch.from_numpy(
            front_camera_fov_mask(cfg, rows, cols, height=height)).to(device)
        _FOV_KEEP_CACHE[key] = keep
    return keep


def mask_range_image_to_fov(t: torch.Tensor, cfg: RangeImageConfig,
                            rows: tuple[int, int] = FRONT_FOV_ROWS,
                            cols: tuple[int, int] = FRONT_FOV_COLS) -> torch.Tensor:
    """Blank every cell outside the CAM_FRONT band, so it is EXACTLY an empty cell.

    ``range -> cfg.sentinel``, ``intensity -> cfg.sentinel``, ``validity -> cfg.mask_lo``
    — the same values ``build_range_image_tensor`` writes where no point landed, so the
    out-of-FOV region is indistinguishable from a total raydrop (a distribution the
    VAE already sees) rather than a new symbol.

    Accepts ``(3, H, W)`` or ``(T, 3, H, W)``, native or upsampled height; shape,
    dtype and device are preserved. Idempotent.
    """
    assert t.dim() in (3, 4) and t.shape[-3] == 3, (
        f"expected (...,3,H,W), got {tuple(t.shape)}"
    )
    keep = _fov_keep_mask(cfg, rows, cols, t.shape[-2], t.device)
    out = t.clone()
    for c, fill in enumerate((cfg.sentinel, cfg.sentinel, cfg.mask_lo)):
        ch = out[..., c, :, :]
        out[..., c, :, :] = torch.where(keep, ch, torch.full_like(ch, fill))
    return out


# ----------------------------------------------------------- ring LUT I/O ---
# The beam->elevation geometry is fixed for LIDAR_TOP, so the row permutation is
# frozen ONCE and reused for every sweep/scene (per-sweep sorting would break the
# temporal row correspondence the VAE relies on).

RING_LUT_PATH = Path(__file__).resolve().parent / "nuscenes_lidar_ring_lut.npz"


def compute_ring_elevation_lut(points, n_rings: int = 32, min_range: float = 1.0):
    """Compute the ring->row permutation by sorting rings on their **median** elevation.

    ⚠️ MEDIAN over points with ``‖xyz‖ > min_range``, NOT the mean over everything — a
    no-return shot is stored at ≈(0,0,0), so its elevation is arbitrary and a plain mean
    drags every ring towards 0°. That bug produced the original nuScenes LUT (−28.68…+6.54°,
    fake 0.16–1.84° spacing, and the three bottom rings ordered by noise); the median over
    valid returns recovers the HDL-32E catalogue grid (−30.67…+10.67°, 1.333° flat) to the
    hundredth of a degree. See ``errors.md``.

    Args:
        points: a single ``(N, 5)`` sweep or a list of them ``(x,y,z,intensity,ring)``.
        n_rings: number of beams (32 for LIDAR_TOP).
        min_range: drop returns closer than this (metres) before estimating elevations.

    Returns:
        ``(row_of_ring (n_rings,) int64, elev_of_row (n_rings,) float64)`` where
        ``row_of_ring[ring_id]`` is that beam's row (0 = lowest elevation) and
        ``elev_of_row[row]`` is the row's representative elevation, ascending.
    """
    if isinstance(points, (list, tuple)):
        points = np.concatenate([np.asarray(p) for p in points], axis=0)
    points = np.asarray(points)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    ring = points[:, 4].astype(np.int64)
    valid = np.sqrt(x * x + y * y + z * z) > min_range
    el = np.arctan2(z, np.hypot(x, y))

    elev_per_ring = np.full(n_rings, np.nan, dtype=np.float64)
    for r in range(n_rings):
        m = (ring == r) & valid
        if m.any():
            elev_per_ring[r] = float(np.median(el[m]))
    assert np.isfinite(elev_per_ring).all(), (
        f"some rings had no points; cannot order them: {elev_per_ring}"
    )

    order = np.argsort(elev_per_ring)              # ring ids, ascending elevation
    row_of_ring = np.empty(n_rings, dtype=np.int64)
    row_of_ring[order] = np.arange(n_rings)
    elev_of_row = elev_per_ring[order]
    return row_of_ring, elev_of_row


def save_ring_lut(row_of_ring, elev_of_row, path: Path = RING_LUT_PATH,
                  allow_row_change: bool = False) -> None:
    """Freeze a ring LUT. Refuses to change an existing file's ``row_of_ring``.

    ``row_of_ring`` is baked into every range image / LiDAR latent ever encoded with this LUT:
    silently rewriting it desynchronises the frozen ``.pt`` from the code that reads them.
    ``elev_of_row`` is only a *labelling* of the rows, so it can be corrected in place.
    Pass ``allow_row_change=True`` only together with a full re-encode of the latents.
    """
    row_of_ring = np.asarray(row_of_ring, dtype=np.int64)
    path = Path(path)
    if path.exists() and not allow_row_change:
        prev = np.load(path)["row_of_ring"]
        if prev.shape == row_of_ring.shape and not np.array_equal(prev, row_of_ring):
            raise ValueError(
                f"{path} already exists with a DIFFERENT row_of_ring; overwriting it would "
                f"invalidate every range image / latent encoded with it.\n"
                f"  stored: {prev.tolist()}\n     new: {row_of_ring.tolist()}\n"
                f"Pass allow_row_change=True only if you are re-encoding the latents too."
            )
    np.savez(path, row_of_ring=row_of_ring,
             elev_of_row=np.asarray(elev_of_row, dtype=np.float64))


def get_ring_lut(path: Path = RING_LUT_PATH):
    """Load the frozen ring LUT, or raise a clear error pointing to --build-lut."""
    if not Path(path).exists():
        if Path(path).name == "physicalai_lidar_ring_lut.npz":
            raise FileNotFoundError(
                f"Missing {path}. From the JoLI root, run python recipes/build_physicalai_ring_lut.py "
                "--data-root PATH --clip-id UUID with your local PhysicalAI-AV calibration."
            )
        if Path(path).name in ("nuscenes_lidar_ring_lut.npz", "nuscenes_lidar_ring_lut_legacy.npz"):
            raise FileNotFoundError(
                f"Missing {path}. From the JoLI root, run python recipes/build_nuscenes_calibration.py "
                "lut --raw PATH with your nuScenes trainval dataset."
            )
        raise FileNotFoundError(
            f"ring LUT not found at {path}. Build it once from a few sweeps:\n"
            f"  python -m src.range_image --build-lut --bins <a.pcd.bin> <b.pcd.bin> ...\n"
            f"(extract_nuscenes_lidar.py builds it automatically when it runs)."
        )
    d = np.load(path)
    return d["row_of_ring"], d["elev_of_row"]


# ------------------------------------------------------------- projection ---

def load_sweep(bin_path) -> np.ndarray:
    """Load a nuScenes LiDAR ``.pcd.bin`` as ``(N, 5)`` ``(x,y,z,intensity,ring)``."""
    return np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 5)


def filter_points(points: np.ndarray, cfg: RangeImageConfig,
                  return_range: bool = False):
    """Drop NaN/inf rows, exact-zero xyz, and self-hits/too-close returns.

    Applied BEFORE projection so spurious points don't claim cells.

    With ``return_range=True`` also returns the kept points' ``‖xyz‖``, which the
    projectors accept as ``r=`` to skip recomputing it.
    """
    points = np.asarray(points)
    xyz = points[:, :3]
    finite = np.isfinite(points).all(axis=1)
    rng = np.sqrt((xyz * xyz).sum(axis=1))
    # `rng > 0` is NOT redundant with `rng >= cfg.min_range`: it only looks that way at the default
    # min_range=1.0. --min_range is a CLI flag on the precompute/eval scripts, and at 0 (another
    # LiDAR source, or an ablation) the documented exact-zero drop would silently vanish. Exact-zero
    # xyz must go regardless of min_range: atan2(0,0)=0 gives it a bogus azimuth AND range 0, so in
    # project_sweep's nearest-wins collision rule a self-hit would beat every real return in
    # whatever cell it lands in.
    keep = finite & (rng > 0.0) & (rng >= cfg.min_range)
    return (points[keep], rng[keep]) if return_range else points[keep]


def project_sweep(points: np.ndarray, row_of_ring: np.ndarray,
                  cfg: RangeImageConfig, r: np.ndarray | None = None) -> dict:
    """Spherical projection of a (filtered) sweep to the native ``(32, W)`` grid.

    ``row = row_of_ring[ring]``, ``col = col_of_azimuth(atan2(y, x))``,
    ``r = ‖xyz‖``. On collision the nearest point (smallest range) wins, and its
    intensity is the one kept.

    Returns dict of float32 native arrays: ``range`` (∞ where empty),
    ``intensity`` (0 where empty), ``mask`` (1 filled / 0 empty).

    ``r`` is the per-point ``‖xyz‖``; pass ``filter_points(..., return_range=True)``'s
    second output to reuse it instead of recomputing.
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    inten = points[:, 3]
    ring = points[:, 4].astype(np.int64)
    assert ring.min() >= 0 and ring.max() < cfg.H_native, (
        f"ring index out of [0,{cfg.H_native}): [{ring.min()}, {ring.max()}]"
    )

    if r is None:
        r = np.sqrt(x * x + y * y + z * z)
    assert r.shape == x.shape, f"r has {r.shape} entries, expected {x.shape}"
    az = np.arctan2(y, x)
    col = col_of_azimuth(az, cfg)
    row = row_of_ring[ring]

    # Sort by DESCENDING range so that scatter-assignment (last-write-wins) keeps
    # the nearest point per cell, with its matching intensity.
    order = np.argsort(-r)
    row_s, col_s = row[order], col[order]
    r_s, i_s = r[order], inten[order]

    range_native = np.full((cfg.H_native, cfg.W), np.inf, dtype=np.float32)
    intensity_native = np.zeros((cfg.H_native, cfg.W), dtype=np.float32)
    mask_native = np.zeros((cfg.H_native, cfg.W), dtype=np.float32)
    range_native[row_s, col_s] = r_s.astype(np.float32)
    intensity_native[row_s, col_s] = i_s.astype(np.float32)
    mask_native[row_s, col_s] = 1.0
    return {"range": range_native, "intensity": intensity_native, "mask": mask_native}


def build_range_image_tensor(proj: dict, cfg: RangeImageConfig,
                             upsample: bool = True) -> torch.Tensor:
    """Normalise the 3 channels and (optionally) upsample height ``32 -> H_up``.

    Returns ``(3, H_up, W)`` fp32 in ~[-1, 1] (range, intensity, mask) by default.
    With ``upsample=False`` returns the **native** ``(3, H_native, W)`` — the compact
    form to persist (8× smaller); call ``upsample_range_image`` to restore it.
    """
    r = proj["range"]
    inten = proj["intensity"]
    valid = proj["mask"] > 0

    r_clip = np.clip(r, 0.0, cfg.range_clip_max)
    r_norm = (r_clip - cfg.range_center) / cfg.range_scale
    r_norm = np.where(valid, r_norm, cfg.sentinel).astype(np.float32)

    i_norm = inten / cfg.intensity_max * 2.0 - 1.0
    i_norm = np.where(valid, i_norm, cfg.sentinel).astype(np.float32)

    m = np.where(valid, cfg.mask_hi, cfg.mask_lo).astype(np.float32)

    img = np.stack([r_norm, i_norm, m], axis=0)            # (3, 32, W)
    t = torch.from_numpy(img)                              # (3, 32, W) fp32
    if not upsample:
        return t.contiguous()                              # native (3, H_native, W)
    return upsample_range_image(t, cfg)                    # (3, H_up, W)


def upsample_range_image(t: torch.Tensor, cfg: RangeImageConfig) -> torch.Tensor:
    """Nearest ``H_native -> H_up`` upsample (exact inverse of the build-time stride).

    Accepts ``(3, H_native, W)`` or ``(T, 3, H_native, W)``; preserves the rank,
    mapping height to ``H_up``. Nearest keeps the beam/mask/sentinel discreteness.
    """
    squeeze = t.dim() == 3
    x = t.unsqueeze(0) if squeeze else t                   # (N, 3, H_native, W)
    assert x.dim() == 4 and x.shape[1] == 3, f"expected (...,3,H,W), got {tuple(t.shape)}"
    x = F.interpolate(x.float(), size=(cfg.H_up, cfg.W), mode="nearest")
    return x[0].contiguous() if squeeze else x.contiguous()


def sweep_to_range_tensor(points: np.ndarray, row_of_ring: np.ndarray,
                          cfg: RangeImageConfig, upsample: bool = True) -> torch.Tensor:
    """Convenience: filter -> project -> build. Returns ``(3, H_up, W)`` fp32
    (or native ``(3, H_native, W)`` with ``upsample=False``)."""
    pts, r = filter_points(points, cfg, return_range=True)
    proj = project_sweep(pts, row_of_ring, cfg, r=r)
    return build_range_image_tensor(proj, cfg, upsample=upsample)


# ----------------------------------------------- ring-less projection ---
# A real nuScenes sweep carries a `ring` column; a GENERATED point cloud (RangeLDM/LiDM
# inverted, UniScene/X-Drive output) does not. To score it through the SAME range-view
# pipeline as the reference, we assign each point's row by nearest beam elevation.

def nearest_row_by_elevation(el: np.ndarray, elev_of_row: np.ndarray) -> np.ndarray:
    """Map point elevations (rad) to the nearest beam row, given the ascending
    ``elev_of_row`` LUT (vectorized, edge-clamped)."""
    el = np.asarray(el, dtype=np.float64)
    eor = np.asarray(elev_of_row, dtype=np.float64)
    idx = np.searchsorted(eor, el)                         # insertion point in [0, H]
    idx = np.clip(idx, 1, len(eor) - 1)
    left = idx - 1
    choose_left = (el - eor[left]) <= (eor[idx] - el)      # nearer of the two neighbours
    return np.where(choose_left, left, idx).astype(np.int64)


def project_points_by_elevation(points: np.ndarray, elev_of_row: np.ndarray,
                                cfg: RangeImageConfig, r: np.ndarray | None = None) -> dict:
    """Spherical projection of a RING-LESS point cloud onto the native ``(H_native, W)`` grid.

    ``project_sweep`` needs the ``ring`` column of a real nuScenes sweep; this twin assigns
    each point's row by NEAREST beam elevation against the frozen ``elev_of_row`` LUT. Azimuth
    →column and nearest-on-collision (descending-range scatter) are IDENTICAL to ``project_sweep``
    so the candidate lands on the EXACT same grid as the reference (the locked "same range-view
    pipeline both sides"). Same output dict as ``project_sweep``.

    Args:
        points: ``(N, >=3)`` xyz (+ optional intensity at col 3); already filtered.
        elev_of_row: ``(H_native,)`` ascending row elevations (rad), from ``get_ring_lut()``.
        r: per-point ``‖xyz‖``; pass ``filter_points(..., return_range=True)``'s second
            output to reuse it instead of recomputing.
    """
    points = np.asarray(points)
    assert len(elev_of_row) == cfg.H_native, (
        f"elev_of_row has {len(elev_of_row)} rows, expected H_native={cfg.H_native}")
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    inten = points[:, 3] if points.shape[1] > 3 else np.zeros(points.shape[0], dtype=np.float64)
    if r is None:
        r = np.sqrt(x * x + y * y + z * z)
    assert r.shape == x.shape, f"r has {r.shape} entries, expected {x.shape}"
    az = np.arctan2(y, x)
    el = np.arctan2(z, np.hypot(x, y))
    col = col_of_azimuth(az, cfg)
    row = nearest_row_by_elevation(el, elev_of_row)

    order = np.argsort(-r)                                  # nearest point wins per cell
    row_s, col_s, r_s, i_s = row[order], col[order], r[order], inten[order]
    range_native = np.full((cfg.H_native, cfg.W), np.inf, dtype=np.float32)
    intensity_native = np.zeros((cfg.H_native, cfg.W), dtype=np.float32)
    mask_native = np.zeros((cfg.H_native, cfg.W), dtype=np.float32)
    range_native[row_s, col_s] = r_s.astype(np.float32)
    intensity_native[row_s, col_s] = i_s.astype(np.float32)
    mask_native[row_s, col_s] = 1.0
    return {"range": range_native, "intensity": intensity_native, "mask": mask_native}


def points_to_range_tensor(points: np.ndarray, elev_of_row: np.ndarray,
                           cfg: RangeImageConfig, upsample: bool = True) -> torch.Tensor:
    """Ring-less twin of ``sweep_to_range_tensor`` for GENERATED point clouds: filter →
    project-by-elevation → build. Returns ``(3, H_up, W)`` fp32 (native with ``upsample=False``)."""
    pts, r = filter_points(points, cfg, return_range=True)
    proj = project_points_by_elevation(pts, elev_of_row, cfg, r=r)
    return build_range_image_tensor(proj, cfg, upsample=upsample)


# --------------------------------------------------------------- inverse ---

def range_image_to_points(range_img: np.ndarray, mask_img: np.ndarray,
                          elev_of_row: np.ndarray, cfg: RangeImageConfig) -> np.ndarray:
    """Round-trip: upsampled range/mask channels -> ``(M, 3)`` points (sensor frame).

    Subsamples the ``H_up`` rows back to native (stride ``H_up // H_native``;
    exact inverse of the nearest upsample), de-normalises the range, and
    reconstructs ``xyz`` from ``(r, beam elevation, bin-centre azimuth)``.

    Lossy in elevation (the per-point elevation within a beam is not stored), so
    the geometric error is bounded by the beam spacing — NOT zero. The range
    itself is recovered faithfully.
    """
    range_img = np.asarray(range_img)
    mask_img = np.asarray(mask_img)
    stride = cfg.H_up // cfg.H_native
    r_norm = range_img[::stride, :]                        # (32, W)
    m = mask_img[::stride, :]                              # (32, W)

    rows, cols = np.nonzero(m > 0)
    r = r_norm[rows, cols].astype(np.float64) * cfg.range_scale + cfg.range_center
    az = azimuth_of_col(cols, cfg)
    el = ring_elevation_of_row(rows, elev_of_row)

    cos_el = np.cos(el)
    x = r * cos_el * np.cos(az)
    y = r * cos_el * np.sin(az)
    z = r * np.sin(el)
    return np.stack([x, y, z], axis=1).astype(np.float32)


# ----------------------------------------------------------------- tests ---

def _synthetic_sweep(cfg: RangeImageConfig, n_az: int = 1024, seed: int = 0) -> np.ndarray:
    """A fake sweep on 32 iso-elevation beams with shuffled ring ids."""
    rng = np.random.default_rng(seed)
    elevs = np.deg2rad(np.linspace(-30.0, 10.0, cfg.H_native))   # ascending
    ring_for_slot = rng.permutation(cfg.H_native)               # ring id != elevation order
    az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    parts = []
    for slot, el in enumerate(elevs):
        ring_id = ring_for_slot[slot]
        rdist = rng.uniform(5.0, 70.0, n_az)
        x = rdist * np.cos(el) * np.cos(az)
        y = rdist * np.cos(el) * np.sin(az)
        z = rdist * np.sin(el)
        inten = rng.uniform(0.0, 255.0, n_az)
        ring_col = np.full(n_az, ring_id, dtype=np.float64)
        parts.append(np.stack([x, y, z, inten, ring_col], axis=1))
    return np.concatenate(parts, axis=0).astype(np.float32)


def _run_tests() -> None:
    cfg = RangeImageConfig()
    pts = _synthetic_sweep(cfg)

    # LUT: rows must be ordered by ascending elevation.
    row_of_ring, elev_of_row = compute_ring_elevation_lut(pts, n_rings=cfg.H_native)
    assert np.all(np.diff(elev_of_row) >= 0), "elev_of_row not ascending"
    assert sorted(row_of_ring.tolist()) == list(range(cfg.H_native)), "row_of_ring not a permutation"
    print(f"ring LUT             : OK (elev {math.degrees(elev_of_row[0]):.1f}°..{math.degrees(elev_of_row[-1]):.1f}°)")

    # filter drops a too-close point.
    pts_aug = np.concatenate([pts, np.array([[0.1, 0.0, 0.0, 10.0, 0.0]], np.float32)], axis=0)
    kept = filter_points(pts_aug, cfg)
    assert kept.shape[0] == pts.shape[0], f"filter kept {kept.shape[0]} vs {pts.shape[0]}"

    # ...and each other class the docstring promises, INDEPENDENTLY of min_range. The exact-zero
    # drop used to be piggy-backed on min_range=1.0, so it silently disappeared at min_range=0.
    junk = np.array([[0.0, 0.0, 0.0, 10.0, 0.0],                 # exact-zero xyz (self-hit)
                     [np.nan, 1.0, 0.0, 10.0, 0.0],              # NaN
                     [np.inf, 1.0, 0.0, 10.0, 0.0],              # inf
                     [1.0, 0.0, 0.0, np.nan, 0.0]], np.float32)  # NaN in a non-xyz column
    for mr in (1.0, 0.0):
        c = RangeImageConfig(min_range=mr)
        n_base = filter_points(pts, c).shape[0]
        n_junk = filter_points(np.concatenate([pts, junk], axis=0), c).shape[0]
        assert n_junk == n_base, f"min_range={mr}: kept {n_junk - n_base} junk row(s)"
    assert filter_points(pts, RangeImageConfig(min_range=0.0)).shape[0] == pts.shape[0], \
        "min_range=0 dropped a legitimate point"
    print("filter_points        : OK (drops <min_range, exact-zero xyz, NaN/inf — zeros go at "
          "min_range=0 too)")

    proj = project_sweep(filter_points(pts, cfg), row_of_ring, cfg)
    t = build_range_image_tensor(proj, cfg)

    assert t.shape == (3, cfg.H_up, cfg.W), f"bad shape {tuple(t.shape)}"
    assert torch.isfinite(t).all(), "non-finite values in tensor"
    rch, ich, mch = t[0], t[1], t[2]
    assert set(torch.unique(mch).tolist()) <= {cfg.mask_lo, cfg.mask_hi}, "mask not in {-1,+1}"
    rmax_norm = (cfg.range_clip_max - cfg.range_center) / cfg.range_scale
    assert float(rch.max()) <= rmax_norm + 1e-4, f"range exceeds clip: {float(rch.max())}"
    assert float(rch.min()) >= cfg.sentinel - 1e-4, f"range below sentinel: {float(rch.min())}"
    print(f"tensor shape/range   : OK {tuple(t.shape)} (range∈[{float(rch.min()):.2f},{float(rch.max()):.2f}], mask∈{{-1,1}})")

    # Native (compact, persisted) form + upsample must be bit-identical to the direct build.
    t_native = build_range_image_tensor(proj, cfg, upsample=False)
    assert t_native.shape == (3, cfg.H_native, cfg.W), f"native shape {tuple(t_native.shape)}"
    assert torch.equal(upsample_range_image(t_native, cfg), t), "native+upsample != direct build"
    print(f"native+upsample      : OK ({tuple(t_native.shape)} -> {tuple(t.shape)}, bit-identical, 8× smaller)")

    # Round-trip: de-normalised range at valid cells == stored native range (MAE≈0).
    valid_native = proj["mask"] > 0
    r_norm_native = rch.numpy()[::(cfg.H_up // cfg.H_native), :]
    r_recovered = r_norm_native * cfg.range_scale + cfg.range_center
    mae = float(np.abs(r_recovered[valid_native] - proj["range"][valid_native]).mean())
    assert mae < 1e-3, f"range round-trip MAE too high: {mae}"
    print(f"range round-trip MAE : OK ({mae:.2e} m)")

    # Inverse produces one point per valid cell.
    recon = range_image_to_points(rch.numpy(), mch.numpy(), elev_of_row, cfg)
    assert recon.shape[0] == int(valid_native.sum()), (
        f"recon count {recon.shape[0]} vs valid {int(valid_native.sum())}"
    )
    assert np.isfinite(recon).all(), "non-finite reconstructed points"
    print(f"inverse points       : OK ({recon.shape[0]} pts)")

    # Ring-less projection (generated point clouds): lands on the SAME grid as the
    # ring-based one when beams sit at the LUT elevations (xyz only, no ring column).
    t_ring = sweep_to_range_tensor(filter_points(pts, cfg), row_of_ring, cfg)
    t_elev = points_to_range_tensor(pts[:, :3], elev_of_row, cfg)
    assert torch.equal(t_elev[2], t_ring[2]), "elev-projection mask != ring mask"
    rmae = float((t_elev[0] - t_ring[0]).abs().mean())
    assert rmae < 1e-4, f"elev-projection range MAE too high: {rmae}"
    print(f"elev projection      : OK (ring-less == ring; range MAE {rmae:.2e})")

    # ---- front-camera FOV band -------------------------------------------------
    keep_nat = front_camera_fov_mask(cfg)
    r0, r1 = FRONT_FOV_ROWS
    c0, c1 = FRONT_FOV_COLS
    assert keep_nat.shape == (cfg.H_native, cfg.W), keep_nat.shape
    assert keep_nat.sum() == (r1 - r0 + 1) * (c1 - c0 + 1), "band cell count mismatch"
    assert keep_nat[r0:r1 + 1, c0:c1 + 1].all() and not keep_nat[:r0].any(), "band not rectangular"
    # the kept columns must sit around ego-forward, i.e. SENSOR azimuth ≈ 90° (col W/4)
    az_kept = np.degrees(azimuth_of_col(np.arange(c0, c1 + 1), cfg))
    # ~1.2° off ego-forward (89.95°) is expected: CAM_FRONT's principal point cx≈826 ≠ 800
    # shifts the frustum by atan((826−800)/1266) ≈ 1.2°, so the band is NOT symmetric.
    assert abs(az_kept.mean() - 90.0) < 2.0, f"band not centred on ego-forward: {az_kept.mean():.2f}°"
    span = az_kept.max() - az_kept.min()
    assert 60.0 <= span <= 70.0, f"band span {span:.2f}° is not the ~64.6° CAM_FRONT HFOV"
    # masking before or after the ×8 upsample must agree
    keep_up = front_camera_fov_mask(cfg, height=cfg.H_up)
    assert np.array_equal(keep_up, np.repeat(keep_nat, cfg.H_up // cfg.H_native, axis=0)), \
        "upsampled band != repeated native band"

    tm_native = mask_range_image_to_fov(t_native, cfg)
    assert tm_native.shape == t_native.shape and tm_native.dtype == t_native.dtype
    keep_t = torch.from_numpy(keep_nat)
    # inside the band: untouched. outside: exactly an empty cell.
    assert torch.equal(tm_native[:, keep_t], t_native[:, keep_t]), "in-band cells were modified"
    drop_t = ~keep_t
    assert torch.equal(tm_native[0][drop_t], torch.full((int(drop_t.sum()),), cfg.sentinel)), "range not blanked"
    assert torch.equal(tm_native[1][drop_t], torch.full((int(drop_t.sum()),), cfg.sentinel)), "intensity not blanked"
    assert torch.equal(tm_native[2][drop_t], torch.full((int(drop_t.sum()),), cfg.mask_lo)), "validity not blanked"
    assert torch.equal(mask_range_image_to_fov(tm_native, cfg), tm_native), "masking is not idempotent"
    # mask -> upsample == upsample -> mask (so the precompute may do either)
    assert torch.equal(upsample_range_image(tm_native, cfg),
                       mask_range_image_to_fov(upsample_range_image(t_native, cfg), cfg)), \
        "mask/upsample do not commute"
    # batched (T,3,H,W) form
    seq = torch.stack([t_native, t_native], dim=0)
    assert torch.equal(mask_range_image_to_fov(seq, cfg)[1], tm_native), "batched masking mismatch"
    frac = float((tm_native[2] > 0).sum()) / max(float((t_native[2] > 0).sum()), 1.0)
    print(f"front-FOV band       : OK (rows {r0}..{r1} × cols {c0}..{c1}, az {az_kept.mean():.1f}°±"
          f"{span/2:.1f}°, keeps {100*frac:.1f}% of the returns)")
    print("\nall checks passed.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-lut", action="store_true",
                   help="Compute and freeze the ring->elevation LUT from --bins.")
    p.add_argument("--bins", nargs="*", type=str, default=None,
                   help="LiDAR .pcd.bin paths to build the LUT from / inspect.")
    p.add_argument("--lut_path", type=Path, default=RING_LUT_PATH)
    args = p.parse_args()
    cfg = RangeImageConfig()

    if args.build_lut:
        assert args.bins, "pass --bins <a.pcd.bin> ... with --build-lut"
        sweeps = [load_sweep(b) for b in args.bins]
        row_of_ring, elev_of_row = compute_ring_elevation_lut(sweeps, n_rings=cfg.H_native)
        save_ring_lut(row_of_ring, elev_of_row, args.lut_path)
        print(f"saved ring LUT -> {args.lut_path}")
        print(f"  row_of_ring = {row_of_ring.tolist()}")
        print(f"  elev_of_row(deg) = {[round(math.degrees(e), 2) for e in elev_of_row]}")
        return

    if args.bins:
        # Inspect one real sweep through the pipeline.
        sweeps = [load_sweep(b) for b in args.bins]
        row_of_ring, elev_of_row = compute_ring_elevation_lut(sweeps, n_rings=cfg.H_native)
        t = sweep_to_range_tensor(sweeps[0], row_of_ring, cfg)
        fill = float((t[2] > 0).float().mean())
        print(f"{args.bins[0]}: tensor {tuple(t.shape)}, fill={fill:.1%}, "
              f"range∈[{float(t[0].min()):.2f},{float(t[0].max()):.2f}]")
        return

    _run_tests()


if __name__ == "__main__":
    main()
