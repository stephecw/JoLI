"""Qualitative-inspection rendering core for generated joint RGB+LiDAR clips.

The dual-branch model (``generate_val_dual.py``) emits, per clip:
  - ``{stem}_generated.mp4``  : RGB video (57 frames @ 12 fps).
  - ``{stem}_lidar.pt``       : ``{"range_image": (T,3,256,1024) fp32, ...}`` already
    VAE-decoded; chan0=range, chan1=intensity, chan2=validity **logit** (threshold ``>0``).

This module turns those into eyeball-friendly views (assembled into mp4 by the CLI):
  - View 1  RGB over colour-mapped range, native 32-beam grid (+ GT range panel when available)
  - View 2  ego-centred BEV scatter coloured by height (spatial structure / temporal pop-in)
  - View 3  3D point cloud (Rerun) is handled in the CLI (lazy ``import rerun``).

Pure numpy/matplotlib/cv2/torch — no diffusers (the ``.pt`` is already decoded). Runs in
the v3dpa venv. mp4 is written with imageio + imageio-ffmpeg as **h264/yuv420p** (the only
combo that plays in the VS Code / Chromium preview; ``mp4v`` does not).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from src.range_image import (
    RangeImageConfig, col_of_azimuth, range_image_to_points, upsample_range_image,
)

# matplotlib is imported LAZILY (only the plotting views need it). This lets the lightweight
# `write_mp4` (imageio only) be imported in the LTX trainer venv, which has NO matplotlib (it's a
# v3dpa-only dep) — used by adapt_*_outputs.py / crop_gt_fov.py / build_fps_reference.py. Importing
# matplotlib at module top broke those after `uv sync` removes it (see errors.md).
_MPL = None


def _load_mpl():
    """Return (pyplot, cm, Normalize), set the Agg backend once. Lazy + cached."""
    global _MPL
    if _MPL is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import cm
        from matplotlib.colors import Normalize
        _MPL = (plt, cm, Normalize)
    return _MPL

# nuScenes LIDAR_TOP is mounted yawed ≈ −90° vs the ego frame (sensor +x points to vehicle-RIGHT;
# measured ego-az(sensor +x) = −89.96° ± 0.07° over all 1348 val clips). Range images are built in
# the SENSOR frame (`atan2(y, x)`), so vehicle-FORWARD is NOT column 0 but ≈ column W/4. This is the
# sensor-frame azimuth (deg) of vehicle-forward, used to re-centre the panoramic display.
_LIDAR_FORWARD_AZ_DEG = 90.0

# Channel layout of the decoded range image.
_C_RANGE, _C_INTENSITY, _C_VALIDITY = 0, 1, 2


@dataclass
class GeneratedClip:
    """A loaded generated clip: RGB frames + the decoded range-image tensor."""
    stem: str
    rgb: np.ndarray            # (T, H, W, 3) uint8, RGB
    range_image: torch.Tensor  # (T, 3, 256, 1024) fp32, normalized [-1,1] (chan2 = logit)
    fps: float


@dataclass
class VizConfig:
    """Rendering knobs. Colour scales are FIXED across frames so temporal artifacts are
    judged by geometry, not by per-frame autoscaling."""
    bev_lim_m: float = 80.0     # BEV half-extent (x,y) in metres; 80 == range_clip_max
    point_size: float = 0.6     # BEV scatter marker size
    cmap: str = "turbo"         # height colormap (BEV + 3D)
    z_lo: float = -3.0          # fixed height colour floor (m, sensor frame)
    z_hi: float = 5.0           # fixed height colour ceiling
    range_cmap: str = "turbo"   # View-1 range panel colormap
    range_vmax_m: float = 80.0  # fixed range colour ceiling (m) == range_clip_max
    range_display_ratio: float = 10.0  # View-1 range panel display width:height (it's a
                                       # 32×1024 strip; ~10:1 reads like a range image, not
                                       # a box stretched to fill — true 32:1 would be a line)
    dpi: int = 100


# --------------------------------------------------------------- loading ---

def load_generated_clip(gen_dir: Path, stem: str) -> GeneratedClip:
    """Read ``{stem}_generated.mp4`` (cv2, BGR->RGB) + ``{stem}_lidar.pt`` (torch).

    RGB and range tensors are trimmed to ``T = min(n_rgb, n_range)`` (defensive; they
    should both be 57). ``fps`` comes from the mp4 (fallback 12.0).
    """
    import cv2

    gen_dir = Path(gen_dir)
    pt_path = gen_dir / f"{stem}_lidar.pt"
    mp4_path = gen_dir / f"{stem}_generated.mp4"
    if not pt_path.exists():
        raise FileNotFoundError(pt_path)

    d = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    rng = d["range_image"]
    assert rng.ndim == 4 and rng.shape[1] == 3 and rng.shape[2] == 256, (
        f"unexpected range_image shape {tuple(rng.shape)} (want (T,3,256,1024))"
    )

    # The RGB mp4 is OPTIONAL: the LiDAR-only sources (e.g. the VAE-decoded range
    # images from eval_lidar_range_decoded.py) have no paired RGB. When it is absent
    # we return an empty rgb array; the bev/rerun views are LiDAR-only and unaffected,
    # and the sidebyside view is skipped upstream (it needs RGB).
    fps = 0.0
    frames = []
    if mp4_path.exists():
        cap = cv2.VideoCapture(str(mp4_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    rgb = np.stack(frames, axis=0) if frames else np.zeros((0, 0, 0, 3), np.uint8)

    t = min(rgb.shape[0], rng.shape[0]) if rgb.shape[0] else rng.shape[0]
    return GeneratedClip(
        stem=stem,
        rgb=rgb[:t],
        range_image=rng[:t].float(),
        fps=float(fps) if fps and fps > 1e-3 else 12.0,
    )


def load_gt_range_image(gt_dir: Path, stem: str, cfg: RangeImageConfig) -> torch.Tensor | None:
    """Load the GT range image (`{stem}.pt`, native ``(T,3,32,1024)`` fp16) and **upsample
    32->256** (nearest) so it goes through ``range_image_to_points`` identically to the
    generated (256-row) tensor. Returns ``None`` if the file is absent."""
    p = Path(gt_dir) / f"{stem}.pt"
    if not p.exists():
        return None
    ri = torch.load(str(p), map_location="cpu", weights_only=True)["range_image"].float()
    if ri.shape[-2] != cfg.H_up:
        ri = upsample_range_image(ri, cfg)  # (T,3,32,W) -> (T,3,256,W)
    return ri


# --------------------------------------------------- range -> points/colour ---

def frame_points(range_image: torch.Tensor, fi: int,
                 elev_of_row: np.ndarray, cfg: RangeImageConfig) -> np.ndarray:
    """One frame of the range image -> ``(M,3)`` xyz (LiDAR sensor frame).

    Uses chan0 (range) and chan2 (validity LOGIT). ``range_image_to_points`` thresholds
    the mask at ``m>0`` which is exactly the prob>0.5 cut for a logit (sigmoid monotone).
    Returns ``(0,3)`` when the frame is all-invalid.
    """
    return range_image_to_points(
        range_image[fi, _C_RANGE].numpy(),
        range_image[fi, _C_VALIDITY].numpy(),
        elev_of_row, cfg,
    )


def height_colors(pts: np.ndarray, vc: VizConfig) -> np.ndarray:
    """``z`` -> RGBA in [0,1] via ``vc.cmap``, clamped to ``[z_lo, z_hi]``. Empty-safe."""
    if pts.shape[0] == 0:
        return np.zeros((0, 4), np.float32)
    _, cm, Normalize = _load_mpl()
    norm = Normalize(vmin=vc.z_lo, vmax=vc.z_hi, clip=True)
    return cm.get_cmap(vc.cmap)(norm(pts[:, 2])).astype(np.float32)


# --------------------------------------------------------------- figure I/O ---

def _fig_to_rgb(fig) -> np.ndarray:
    """Agg figure -> ``(H,W,3)`` uint8 RGB, with EVEN H,W (h264/yuv420p needs even dims)."""
    plt, _, _ = _load_mpl()
    fig.canvas.draw()  # mandatory: the Agg buffer is empty/stale before this
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    h, w = rgb.shape[:2]
    return rgb[: h - (h % 2), : w - (w % 2)]


def _denorm_range_m(range_norm: np.ndarray, validity_logit: np.ndarray,
                    cfg: RangeImageConfig) -> np.ndarray:
    """Normalised range channel -> metres, NaN where invalid (clean display)."""
    r = range_norm.astype(np.float32) * cfg.range_scale + cfg.range_center
    return np.where(validity_logit > 0, r, np.nan)


def _to_native_rows(arr: np.ndarray, cfg: RangeImageConfig) -> np.ndarray:
    """Stride the ``H_up`` rows back to the native ``H_native`` beam grid (the exact
    same ``[::stride]`` ``range_image_to_points`` uses). The decoded range image is a
    256-row tensor but only ``H_native`` (32) rows are *real* beams — the VAE smears
    the in-between rows, which looks blurry/ugly when shown at full height. Displaying
    the native rows (then stretched by ``aspect='auto'``) gives the clean beam grid
    that actually drives the geometry."""
    stride = cfg.H_up // cfg.H_native
    return arr[::stride, :] if arr.shape[0] == cfg.H_up else arr


# --------------------------------------------------------- View 1: side-by-side ---

def to_ego_frame(pts: np.ndarray, forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG) -> np.ndarray:
    """Sensor-frame ``(M,3)`` xyz -> EGO-frame xyz (x = vehicle-forward, y = left).

    ``range_image_to_points`` reconstructs points in the **LiDAR SENSOR frame**, whose yaw
    vs the ego differs per dataset: nuScenes LIDAR_TOP is mounted yawed ≈ −90° (ego-forward
    at sensor azimuth +90°), while the NCore/PhysicalAI Hesai is ego-aligned (measured
    |ego-az(sensor +x)| ≤ 2° over 300 NCore + 300 PhysicalAI clips' ``T_ego_lidar``).
    Plotting both raw would show them **90° apart**. Rotation only — norms and z untouched."""
    if not pts.shape[0]:
        return pts
    a = -np.deg2rad(forward_az_deg)
    c, s = np.cos(a), np.sin(a)
    out = pts.copy()
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1]
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1]
    return out


def _front_center_cols(arr: np.ndarray, cfg: RangeImageConfig | None = None,
                       forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG) -> np.ndarray:
    """Re-order the azimuth columns into the panoramic EGO layout: **vehicle-forward** at the
    CENTRE, the **back** (±180°) split to the two outer edges, **+y (left) left of centre** — so
    the strip aligns with the forward RGB camera. Accounts for the LIDAR_TOP mounting yaw: the
    range image is in the SENSOR frame, where forward sits at ≈ column W/4 (not column 0). For
    each display column ``d`` we want ego-azimuth ``(W/2−d)/W·2π`` (forward=0 centred), convert to
    the sensor azimuth (``+ forward_az``) and gather that stored column. Display-only permutation
    — geometry/metrics untouched."""
    cfg = cfg or RangeImageConfig()
    w = arr.shape[-1]
    ego_az = (w / 2 - np.arange(w)) / w * (2 * np.pi)
    idx = col_of_azimuth(ego_az + np.deg2rad(forward_az_deg), cfg)
    return arr[..., idx]


def _range_panel_m(range_image: torch.Tensor, fi: int, cfg: RangeImageConfig,
                   forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG) -> np.ndarray:
    """One frame's range channel -> metres on the native 32-beam grid (NaN where invalid),
    azimuth-recentred so forward is in the middle (see ``_front_center_cols``).

    Strided back to ``H_native`` (the VAE-smeared in-between rows of the 256-row decode are
    not real beams) so the panel shows exactly the beams that drive the BEV/3D geometry and
    reads cleanly instead of blurry."""
    rm = _denorm_range_m(_to_native_rows(range_image[fi, _C_RANGE].numpy(), cfg),
                         _to_native_rows(range_image[fi, _C_VALIDITY].numpy(), cfg), cfg)
    return _front_center_cols(rm, cfg, forward_az_deg)


def render_sidebyside_frame(rgb_frame: np.ndarray | None, range_image: torch.Tensor, fi: int,
                            stem: str, total: int, cfg: RangeImageConfig, vc: VizConfig,
                            gt_range_image: torch.Tensor | None = None,
                            gen_label: str = "generated",
                            gt_cfg: RangeImageConfig | None = None,
                            forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG,
                            gt_forward_az_deg: float | None = None) -> np.ndarray:
    """RGB frame stacked over the decoded LiDAR range channel in metres (NaN where invalid),
    fixed colour scale 0..``range_vmax_m`` m, native 32-beam grid. When ``gt_range_image`` is
    given, the **GT range** is shown as a panel below the generated one (same scale) so the
    clean reference sits next to the generation. When ``rgb_frame`` is ``None`` the RGB panel
    is dropped — a range-only video (e.g. for VAE-decoded LiDAR sources with no paired RGB).

    ``gt_cfg`` is the GT's OWN beam convention, which need not be the generated one: a
    PhysicalAI/NCore-trained run has 128 native beams while the nuScenes GT has 32. Defaults to
    ``cfg`` so every same-convention caller is unchanged."""
    plt, cm, _ = _load_mpl()
    cmap = cm.get_cmap(vc.range_cmap).copy()
    cmap.set_bad(color="black")
    has_gt = gt_range_image is not None and fi < gt_range_image.shape[0]

    range_panels = [(_range_panel_m(range_image, fi, cfg, forward_az_deg),
                     f"LiDAR range — {gen_label} (m)")]
    if has_gt:
        # The GT's own mounting yaw: nuScenes GT is always 90 deg, whatever the run's.
        range_panels.append((_range_panel_m(gt_range_image, fi, gt_cfg or cfg,
                                            gt_forward_az_deg if gt_forward_az_deg is not None
                                            else _LIDAR_FORWARD_AZ_DEG),
                             "LiDAR range — GT (m)"))

    # Size each row to its content's true aspect so the range stays a wide thin STRIP
    # (~range_display_ratio:1) instead of being stretched to fill a square-ish box. The
    # RGB row keeps its own landscape aspect; constrained layout then packs with no gaps.
    # PER PANEL: the generated and GT strips can have DIFFERENT row counts (128-beam run vs
    # 32-beam GT). `aspect` is a data-unit ratio, so one shared value would render the shorter
    # strip at rows_gt/rows_gen of the intended height inside its (correctly sized) slot.
    strip_aspects = [(p.shape[1] / p.shape[0]) / vc.range_display_ratio for p, _ in range_panels]
    ratios = ([1.0 / (rgb_frame.shape[1] / rgb_frame.shape[0])] if rgb_frame is not None else [])
    ratios += [1.0 / vc.range_display_ratio] * len(range_panels)
    fig_w = 11.0
    fig, axes = plt.subplots(len(ratios), 1, figsize=(fig_w, fig_w * sum(ratios) + 1.2),
                             dpi=vc.dpi, gridspec_kw={"height_ratios": ratios},
                             squeeze=False, layout="constrained")
    axes = axes[:, 0]
    if rgb_frame is not None:
        axes[0].imshow(rgb_frame)
        axes[0].set_title(f"{stem}  RGB  frame {fi + 1}/{total}", fontsize=9)
        axes[0].set_xticks([]); axes[0].set_yticks([])
        range_axes = axes[1:]
    else:
        range_axes = axes
        fig.suptitle(f"{stem}  frame {fi + 1}/{total}", fontsize=10)

    # origin="lower": rows are sorted by ASCENDING beam elevation (row 0 = lowest, pointing
    # down at the near ground), so "lower" puts the down-pointing beams at the BOTTOM and the
    # up/horizon beams at the top — the intuitive range-image orientation (RangeLDM convention).
    # Otherwise the near-ground beams (uniform short range -> all blue) sit at the top.
    im = None
    range_axes = list(range_axes)
    for ax, (range_m, title), strip_aspect in zip(range_axes, range_panels, strip_aspects):
        im = ax.imshow(range_m, aspect=strip_aspect, origin="lower", cmap=cmap,
                       interpolation="nearest", vmin=0.0, vmax=vc.range_vmax_m)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=range_axes, fraction=0.02, pad=0.01)
    return _fig_to_rgb(fig)


# ----------------------------------------------------------- View 2: ego BEV ---

def _draw_bev_ax(ax, pts: np.ndarray, title: str, vc: VizConfig):
    """One BEV panel: top-down scatter coloured by height z, ego at (0,0), fixed extent +
    z scale. Empty cloud -> axes + ego only. Returns the scatter handle (or None).

    **Vehicle-forward points UP** (driving-BEV convention): ego x (forward) goes on the
    VERTICAL axis and ego y (left) on the horizontal one, inverted so +y (the vehicle's
    left) is drawn on the left of the panel. Tick values stay the true ego metres; the red
    ``^`` ego marker now points where the car actually faces. Display-only transposition."""
    lim = vc.bev_lim_m
    sc = None
    if pts.shape[0]:
        sc = ax.scatter(pts[:, 1], pts[:, 0], c=pts[:, 2], cmap=vc.cmap,
                        vmin=vc.z_lo, vmax=vc.z_hi, s=vc.point_size, linewidths=0)
    ax.plot(0, 0, marker="^", color="red", markersize=9)
    ax.set_xlim(lim, -lim); ax.set_ylim(-lim, lim)   # x inverted: +y (left) on the left
    ax.set_aspect("equal")
    ax.set_xlabel("y — left (m)"); ax.set_ylabel("x — forward (m)")
    ax.set_title(f"{title}  ({pts.shape[0]} pts)", fontsize=10)
    ax.grid(True, alpha=0.2)
    return sc


def render_bev_frame(panels: list[tuple[np.ndarray, str]], stem: str, fi: int, total: int,
                     vc: VizConfig) -> np.ndarray:
    """Render 1 or 2 ego-BEV panels side by side. ``panels`` = list of ``(pts, label)``
    e.g. ``[(gen, "generated"), (gt, "GT")]``. Shared height colourbar, fixed scales so
    the two sides are directly comparable."""
    plt, _, _ = _load_mpl()
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(7.0 * n, 7.2), dpi=vc.dpi, squeeze=False,
                             layout="constrained")
    last_sc = None
    for ax, (pts, label) in zip(axes[0], panels):
        sc = _draw_bev_ax(ax, pts, label, vc)
        last_sc = sc if sc is not None else last_sc
    if last_sc is not None:
        fig.colorbar(last_sc, ax=list(axes[0]), fraction=0.025, pad=0.02,
                     label="height z (m)")
    fig.suptitle(f"{stem}  BEV  frame {fi + 1}/{total}", fontsize=11)
    return _fig_to_rgb(fig)


# --------------------------------------------------------------- mp4 writer ---

def write_mp4(frames: Iterable[np.ndarray], out_path: Path, fps: float) -> None:
    """Single shared assembler. Writes RGB uint8 frames as **h264/yuv420p** via imageio +
    imageio-ffmpeg (plays in the VS Code preview). Frames must be uniform, even-sized."""
    import imageio.v2 as imageio

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_path), fps=fps, codec="libx264", macro_block_size=None,
        pixelformat="yuv420p",  # h264+yuv420p == plays in the VS Code / Chromium preview
    )
    size = None
    try:
        for fr in frames:
            assert fr.dtype == np.uint8 and fr.ndim == 3 and fr.shape[2] == 3, (
                f"frame must be (H,W,3) uint8, got {fr.shape} {fr.dtype}")
            assert fr.shape[0] % 2 == 0 and fr.shape[1] % 2 == 0, (
                f"h264/yuv420p needs even dims, got {fr.shape[:2]}")
            if size is None:
                size = fr.shape[:2]
            assert fr.shape[:2] == size, f"frame size changed {size} -> {fr.shape[:2]}"
            writer.append_data(fr)
    finally:
        writer.close()


# ---------------------------------------------------- per-clip orchestration ---

def run_sidebyside(clip: GeneratedClip, cfg: RangeImageConfig, vc: VizConfig,
                   out_dir: Path, fps: float,
                   gt_range_image: torch.Tensor | None = None,
                   gt_cfg: RangeImageConfig | None = None,
                   forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG) -> Path:
    """View 1 -> ``{stem}_sidebyside.mp4``. When ``gt_range_image`` is given, the clean GT
    range is stacked below the generated one (same scale). ``gt_cfg`` = the GT's own beam
    convention (defaults to ``cfg``); see ``render_sidebyside_frame``."""
    total = clip.range_image.shape[0]

    def _frames():
        for fi in range(total):
            rgb_fi = clip.rgb[fi] if fi < clip.rgb.shape[0] else clip.rgb[-1]
            yield render_sidebyside_frame(rgb_fi, clip.range_image, fi,
                                          clip.stem, total, cfg, vc, gt_range_image,
                                          gt_cfg=gt_cfg, forward_az_deg=forward_az_deg)

    out = Path(out_dir) / f"{clip.stem}_sidebyside.mp4"
    write_mp4(_frames(), out, fps)
    return out


def run_range(clip: GeneratedClip, cfg: RangeImageConfig, vc: VizConfig,
              out_dir: Path, fps: float, gt_range_image: torch.Tensor | None = None,
              gen_label: str = "generated",
              gt_cfg: RangeImageConfig | None = None,
              forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG) -> Path:
    """Range-strip video (NO RGB) -> ``{stem}_range.mp4``: the decoded/generated range over the
    GT range, both native 32-beam strips. For LiDAR-only sources (e.g. the VAE encode→decode
    outputs in ``eval_lidar_vae``) that have no paired RGB stream."""
    total = clip.range_image.shape[0]

    def _frames():
        for fi in range(total):
            yield render_sidebyside_frame(None, clip.range_image, fi, clip.stem, total,
                                          cfg, vc, gt_range_image, gen_label=gen_label,
                                          gt_cfg=gt_cfg, forward_az_deg=forward_az_deg)

    out = Path(out_dir) / f"{clip.stem}_range.mp4"
    write_mp4(_frames(), out, fps)
    return out


def run_bev(clip: GeneratedClip, elev_of_row: np.ndarray, cfg: RangeImageConfig,
            vc: VizConfig, out_dir: Path, fps: float,
            gt_range_image: torch.Tensor | None = None,
            gt_elev_of_row: np.ndarray | None = None,
            gt_cfg: RangeImageConfig | None = None,
            forward_az_deg: float = _LIDAR_FORWARD_AZ_DEG,
            gt_forward_az_deg: float | None = None,
            ego_frame: bool = True) -> Path:
    """View 2 -> ``{stem}_bev.mp4``. When ``gt_range_image`` is given, renders a
    **generated | GT** side-by-side BEV.

    ``gt_elev_of_row`` / ``gt_cfg`` are the GT's OWN beam convention (stride + elevation LUT),
    which differs from the generated one for a PhysicalAI/NCore-trained run (128 beams,
    [-25, +14.4] deg) vs the nuScenes GT (32 beams, [-28.7, +6.5]). Feeding the generated
    convention to the GT panel would reproject the GT with the wrong elevations. Both default
    to the generated ones, so same-convention callers are unchanged.

    ``ego_frame`` (default) rotates each panel out of its LiDAR SENSOR frame into the EGO
    frame with ITS OWN ``forward_az_deg`` — so the "x — forward" axis label is true and a
    nuScenes panel (mounting yaw 90 deg) and a PhysicalAI/NCore one (0 deg) are not drawn
    90 deg apart. ``ego_frame=False`` restores the raw sensor-frame plot."""
    total = clip.range_image.shape[0]
    gt_fwd = gt_forward_az_deg if gt_forward_az_deg is not None else _LIDAR_FORWARD_AZ_DEG

    def _ego(pts, fwd):
        return to_ego_frame(pts, fwd) if ego_frame else pts

    def _frames():
        for fi in range(total):
            panels = [(_ego(frame_points(clip.range_image, fi, elev_of_row, cfg),
                            forward_az_deg), "generated")]
            if gt_range_image is not None and fi < gt_range_image.shape[0]:
                panels.append((_ego(frame_points(gt_range_image, fi,
                                                 gt_elev_of_row if gt_elev_of_row is not None
                                                 else elev_of_row, gt_cfg or cfg), gt_fwd), "GT"))
            yield render_bev_frame(panels, clip.stem, fi, total, vc)

    out = Path(out_dir) / f"{clip.stem}_bev.mp4"
    write_mp4(_frames(), out, fps)
    return out
