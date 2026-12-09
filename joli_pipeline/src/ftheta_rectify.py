"""Shared FTheta->ideal-pinhole rectification (NVIDIA camera-model SDK).

Single source of truth for the wide-FTheta -> nuScenes-matched ideal-pinhole
rectifier, so BOTH dataset readers reuse the exact same math:
  - ``src/ncore_io.py`` (NCore V4, FTheta params from the zarr SDK loader), and
  - ``src/physicalai_io.py`` (PhysicalAI-AV full, FTheta params parsed from the
    ``calibration/camera_intrinsics.offline`` parquet ``model_parameters`` JSON).

Both produce an ideal pinhole whose intrinsics match nuScenes CAM_FRONT
(1600x900, HFOV ~= 64.6 deg, fx == fy ~= 1266) so the emitted clips are drop-in
identical to the nuScenes ones downstream (raxel / ray-geom read only the pinhole K).

Imports the NCore SDK camera-model classes (``ncore.data`` / ``ncore.sensors``) —
runnable only in a venv with ``pip install nvidia-ncore`` (we use ONLY its camera
model + rectificator, NOT its zarr clip I/O).
"""

from __future__ import annotations

import math

import numpy as np

# NCore SDK camera-model classes (pure math, independent of the zarr clip I/O).
from ncore.data import (
    FThetaCameraModelParameters,
    IdealPinholeCameraModelParameters,
    ReferencePolynomial,
    ShutterType,
)
from ncore.sensors import CameraModel, Rectificator

# nuScenes CAM_FRONT reference (so rectified clips land in the same image distribution).
NUSCENES_W = 1600
NUSCENES_H = 900
NUSCENES_HFOV_DEG = 64.6  # 2*atan(800/1266)


def K_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def ftheta_params_from_json(d: dict) -> FThetaCameraModelParameters:
    """Build an SDK ``FThetaCameraModelParameters`` from the PhysicalAI-AV
    ``camera_intrinsics.offline`` ``model_parameters`` JSON dict.

    The JSON (model_type == "ftheta") carries exactly the SDK fields plus an extra
    ``shutter_delay_us`` (dropped). ``reference_poly`` is the string
    "PIXELDIST_TO_ANGLE" (backward / unprojection) or "ANGLE_TO_PIXELDIST" (forward).
    Validated on a real clip: yields fx == fy == 1265.47 at the nuScenes target.
    """
    ref = ReferencePolynomial.BACKWARD if d["reference_poly"] == "PIXELDIST_TO_ANGLE" \
        else ReferencePolynomial.FORWARD
    return FThetaCameraModelParameters(
        resolution=np.asarray(d["resolution"], dtype=np.uint64),
        shutter_type=ShutterType[d["shutter_type"]],
        external_distortion_parameters=None,  # JSON has it null for the front-wide
        principal_point=np.asarray(d["principal_point"], dtype=np.float32),
        reference_poly=ref,
        pixeldist_to_angle_poly=np.asarray(d["pixeldist_to_angle_poly"], dtype=np.float32),
        angle_to_pixeldist_poly=np.asarray(d["angle_to_pixeldist_poly"], dtype=np.float32),
        max_angle=float(d["max_angle"]),
        linear_cde=np.asarray(d["linear_cde"], dtype=np.float32),
    )


def build_rectifier_from_params(
    src_params,
    frame0_shape,
    out_w: int = NUSCENES_W,
    out_h: int = NUSCENES_H,
    hfov_deg: float = NUSCENES_HFOV_DEG,
    device: str = "cpu",
) -> tuple[Rectificator, np.ndarray, tuple[int, int]]:
    """Rectificator mapping the (FTheta) source camera onto an ideal pinhole with
    nuScenes-matched intrinsics. Returns ``(rect, K, (out_h, out_w))``.

    ``src_params`` is an SDK camera-model-parameters object (either from the NCore
    zarr loader or built via :func:`ftheta_params_from_json`). ``frame0_shape`` is the
    decoded source frame ``(H, W, ...)`` used to disambiguate the resolution order.

    fx == fy == out_w / (2 tan(hfov/2)); principal point at the image centre.
    """
    fx = out_w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    fy = fx
    cx, cy = out_w / 2.0, out_h / 2.0
    K = K_matrix(fx, fy, cx, cy)

    resolution = _pack_resolution_like(src_params, out_w, out_h, frame0_shape)
    tgt_params = IdealPinholeCameraModelParameters(
        resolution=resolution,
        shutter_type=src_params.shutter_type,
        external_distortion_parameters=src_params.external_distortion_parameters,
        principal_point=np.array([cx, cy], dtype=np.float32),
        focal_length=np.array([fx, fy], dtype=np.float32),
    )
    src_model = CameraModel.from_parameters(src_params, device=device)
    tgt_model = CameraModel.from_parameters(tgt_params, device=device)
    rect = Rectificator(src_model, tgt_model)
    return rect, K, (out_h, out_w)


def apply_rectifier(rect: Rectificator, img: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Rectify one HxWx3 uint8 RGB frame to ``out_hw`` HxWx3 uint8 RGB."""
    out = rect.apply(img, mode="bilinear", padding_mode="zeros")
    return _to_hwc_uint8(out, out_hw)


# ----- helpers (moved verbatim from ncore_io.py; shared by both readers) -----

def _pack_resolution_like(src_params, out_w: int, out_h: int, img_shape) -> np.ndarray:
    """Build the target resolution array in the SAME (w,h) vs (h,w) order the source
    params use, inferred by matching the source ``resolution`` to the actual image shape.
    """
    img_h, img_w = int(img_shape[0]), int(img_shape[1])
    src_res = np.asarray(src_params.resolution).reshape(-1).astype(np.int64)
    # NCore requires the resolution array to be uint64 (asserted in its __post_init__).
    # Source res is [W, H] if its first entry matches image width, else [H, W].
    if src_res.size >= 2 and src_res[0] == img_h and src_res[1] == img_w:
        return np.array([out_h, out_w], dtype=np.uint64)
    # Fallback / common case: [W, H] (NCore convention).
    return np.array([out_w, out_h], dtype=np.uint64)


def _to_hwc_uint8(out, out_hw: tuple[int, int]) -> np.ndarray:
    """Coerce a Rectificator.apply() result (torch.Tensor or ndarray, CHW or HWC,
    float [0,1] or uint8) to HxWx3 uint8.
    """
    H, W = out_hw
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    out = np.asarray(out)
    out = np.squeeze(out)
    if out.ndim == 3 and out.shape[0] in (1, 3) and out.shape[-1] not in (1, 3):
        out = np.transpose(out, (1, 2, 0))  # CHW -> HWC
    if out.dtype != np.uint8:
        mx = float(out.max()) if out.size else 1.0
        scale = 255.0 if mx <= 1.0 + 1e-3 else 1.0
        out = np.clip(out * scale, 0, 255).astype(np.uint8)
    if out.ndim == 2:
        out = np.repeat(out[:, :, None], 3, axis=2)
    assert out.shape[:2] == (H, W), f"rectified shape {out.shape} != expected {(H, W, 3)}"
    return np.ascontiguousarray(out[:, :, :3])
