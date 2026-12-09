"""Shared frame-grid transforms applied **identically** to the generated side and the GT
reference side of a distributional-metric comparison.

When we add a baseline whose output grid differs from our GT (here: NVIDIA Cosmos-Predict2.5
generates **1280x704 @ 16 fps** vs our 16:9 / 12 fps clips, and its license-mandated guardrail
**face-blurs** every generation), the FVD/FID/cd-FVD/FDD ÷floor only cancels a bias if the
real side, the floor side, and the generated side share the **same FOV crop and the same
face-blur**. So both ``adapt_cosmos_outputs.py`` (generated side) and ``build_fps_reference.py``
(val reference + train-vs-val floor) import these helpers and pass the **same** ``--crop`` /
``--face-blur`` arguments — guaranteeing the transform is byte-for-byte the same function on
every side of the comparison.

Resize/crop is done with **PIL** (clean everywhere). The face-blur uses **cv2** Haar cascades
(lazy-imported, only when ``--face-blur`` is used) — these steps run in the **v3dpa venv**, whose
cv2 works (the trainer venv has three conflicting opencv packages and a broken ``cv2``; see
errors.md). No network, no model download — the Haar cascade ships with opencv. The face detector
is intentionally **injectable** so the comparison is reproducible and self-testable; accuracy
matters less than *consistency* across sides (a face blurred on the gen must be blurred the same
way on the ref).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------- crop -------

def parse_crop(spec: Optional[str]) -> Optional[Tuple[str, int, int]]:
    """Parse a ``--crop`` spec into ``(mode, W, H)`` or ``None`` for no-op.

    Accepted:
      * ``none`` / ``""`` / ``None``           -> None (passthrough)
      * ``resize:WxH``                          -> ("resize", W, H): plain resize (ignores aspect)
      * ``aspect_resize:WxH``                   -> ("aspect_resize", W, H): center-crop to the W:H
                                                   aspect first (FOV match), then resize to WxH.
    """
    if spec is None:
        return None
    s = spec.strip().lower()
    if s in ("", "none"):
        return None
    if ":" not in s:
        raise ValueError(f"bad crop spec {spec!r} (want mode:WxH or 'none')")
    mode, dims = s.split(":", 1)
    if mode not in ("resize", "aspect_resize"):
        raise ValueError(f"unknown crop mode {mode!r}")
    w, h = dims.split("x")
    w, h = int(w), int(h)
    assert w % 2 == 0 and h % 2 == 0, f"crop target must be even, got {(w, h)}"
    return (mode, w, h)


def _center_crop_to_aspect(frame: np.ndarray, ar: float) -> np.ndarray:
    """Center-crop a single (H,W,3) frame to aspect ratio ``ar = W/H`` (keeps as much as possible)."""
    h, w = frame.shape[:2]
    cur = w / h
    if cur > ar:  # too wide -> crop width
        new_w = int(round(h * ar))
        x0 = (w - new_w) // 2
        return frame[:, x0:x0 + new_w]
    elif cur < ar:  # too tall -> crop height
        new_h = int(round(w / ar))
        y0 = (h - new_h) // 2
        return frame[y0:y0 + new_h, :]
    return frame


def apply_crop(frames: np.ndarray, crop: Optional[Tuple[str, int, int]]) -> np.ndarray:
    """Apply a parsed crop spec to (T,H,W,3) uint8 frames. ``None`` -> unchanged (same object).

    Uses PIL (not cv2) so it works in the trainer venv too; LANCZOS resample for clean downscale."""
    if crop is None:
        return frames
    from PIL import Image

    resample = Image.Resampling.LANCZOS
    mode, w, h = crop
    out = []
    for fr in frames:
        if mode == "aspect_resize":
            fr = _center_crop_to_aspect(fr, w / h)
        out.append(np.asarray(Image.fromarray(fr).resize((w, h), resample)))
    return np.ascontiguousarray(np.stack(out))


# -------------------------------------------------------------- face blur -----

_CASCADES = None
DET_MAX_SIDE = 384  # detect on a downscaled gray image (Haar at full 1024px is ~100x slower)


def _default_face_detector() -> Callable[[np.ndarray], List[Tuple[int, int, int, int]]]:
    """Lazy-load opencv Haar cascades (frontal + profile) into a detector closure.

    Returns boxes ``[(x,y,w,h), ...]`` in FULL-resolution coords for an RGB (H,W,3) uint8 frame.
    Detection runs on a gray image downscaled to ``DET_MAX_SIDE`` (boxes scaled back) — Haar's
    image-pyramid scan is ~quadratic in resolution, so this is ~15-100x faster with no meaningful
    loss for the few/small faces a driving scene has. Crude but deterministic and dependency-free;
    the point is an *identical* blur procedure on gen and reference, not SOTA detection."""
    global _CASCADES
    import cv2

    if _CASCADES is None:
        base = cv2.data.haarcascades  # type: ignore[attr-defined]
        _CASCADES = [
            cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml"),
            cv2.CascadeClassifier(base + "haarcascade_profileface.xml"),
        ]

    def detect(frame_rgb: np.ndarray) -> List[Tuple[int, int, int, int]]:
        h, w = frame_rgb.shape[:2]
        scale = min(1.0, DET_MAX_SIDE / max(h, w))
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))),
                              interpolation=cv2.INTER_AREA)
        inv = 1.0 / scale
        boxes: List[Tuple[int, int, int, int]] = []
        for cas in _CASCADES:
            if cas.empty():
                continue
            for (x, y, bw, bh) in cas.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4,
                                                       minSize=(16, 16)):
                boxes.append((int(x * inv), int(y * inv), int(bw * inv), int(bh * inv)))
        return boxes

    return detect


def _blur_box(frame: np.ndarray, box: Tuple[int, int, int, int], ksize: int, pad: float) -> None:
    """In-place Gaussian blur of one (x,y,w,h) box (with relative padding) in an (H,W,3) frame."""
    import cv2

    H, W = frame.shape[:2]
    x, y, w, h = box
    px, py = int(w * pad), int(h * pad)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    if x1 <= x0 or y1 <= y0:
        return
    k = ksize | 1  # odd
    frame[y0:y1, x0:x1] = cv2.GaussianBlur(frame[y0:y1, x0:x1], (k, k), 0)


def face_blur(frames: np.ndarray, ksize: int = 31, pad: float = 0.15,
              detector: Optional[Callable[[np.ndarray], List[Tuple[int, int, int, int]]]] = None,
              ) -> np.ndarray:
    """Gaussian-blur detected face boxes in every (T,H,W,3) uint8 frame. Returns a new array.

    ``detector`` defaults to the Haar detector; inject a stub for tests/reproducibility. The
    SAME (ksize, pad, detector) MUST be used on gen and reference for the blur to cancel."""
    det = detector or _default_face_detector()
    out = np.ascontiguousarray(frames.copy())
    for t in range(out.shape[0]):
        for box in det(out[t]):
            _blur_box(out[t], box, ksize, pad)
    return out


# ----------------------------------------------------------------- tests ------

def _self_test():
    # --- crop parsing ---
    assert parse_crop(None) is None and parse_crop("none") is None and parse_crop("") is None
    assert parse_crop("resize:1024x576") == ("resize", 1024, 576)
    assert parse_crop("aspect_resize:1024x576") == ("aspect_resize", 1024, 576)
    for bad in ("1024x576", "foo:1024x576", "resize:1023x576"):
        try:
            parse_crop(bad); assert False, f"should reject {bad}"
        except (ValueError, AssertionError):
            pass

    # --- aspect center-crop math: 1280x704 (1.818) -> 16:9 crops width to 1252, keeps height ---
    fr = np.zeros((704, 1280, 3), np.uint8)
    cropped = _center_crop_to_aspect(fr, 16 / 9)
    assert cropped.shape[0] == 704 and cropped.shape[1] == int(round(704 * 16 / 9)) == 1252, cropped.shape

    # --- apply_crop end to end (PIL; works everywhere) ---
    frames = (np.random.RandomState(0).rand(4, 704, 1280, 3) * 255).astype(np.uint8)
    out = apply_crop(frames, parse_crop("aspect_resize:1024x576"))
    assert out.shape == (4, 576, 1024, 3) and out.dtype == np.uint8, out.shape
    assert apply_crop(frames, None) is frames  # None is a true no-op
    assert apply_crop(frames, parse_crop("resize:640x384")).shape == (4, 384, 640, 3)

    # --- face_blur with an injected stub detector (needs a WORKING cv2 -> v3dpa venv) ---
    try:
        import cv2
        if not hasattr(cv2, "GaussianBlur"):
            raise ImportError("broken cv2 (conflicting opencv packages)")
        canvas = np.full((2, 64, 64, 3), 127, np.uint8)
        canvas[:, 20:40, 20:40] = np.random.RandomState(1).randint(0, 256, (2, 20, 20, 3), dtype=np.uint8)
        stub = lambda f: [(20, 20, 20, 20)]
        blurred = face_blur(canvas, ksize=15, pad=0.0, detector=stub)
        assert blurred.shape == canvas.shape and blurred.dtype == np.uint8
        assert np.array_equal(blurred[:, 0:10, 0:10], canvas[:, 0:10, 0:10])  # far from box: untouched
        assert blurred[0, 20:40, 20:40].var() < canvas[0, 20:40, 20:40].var()  # box: blurred
        assert np.array_equal(face_blur(canvas, detector=lambda f: []), canvas)  # no boxes: identical
        print("video_grid self-test: OK (PIL crop parse/aspect/resize, face_blur stub blur+preserve)")
    except ImportError:
        print("video_grid self-test: OK (PIL crop; cv2 unavailable -> face_blur check skipped; run in v3dpa)")


if __name__ == "__main__":
    _self_test()
