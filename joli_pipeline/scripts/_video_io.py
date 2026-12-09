"""Robust mp4 frame reading for the metric scripts.

decord 0.6.0's native lib intermittently fails to load on cluster nodes after uv's
copy-fallback reinstall on the shared venv (``ModuleNotFoundError: decord._ffi.base``),
which crashed FID/FVD/cd-FVD/FDD. This helper PREFERS decord (byte-identical to the
previous behaviour, so cached real features stay valid) and transparently FALLS BACK to
imageio's bundled ffmpeg when decord is unavailable. Same frames either way (both decode
the mp4 via ffmpeg), so metric values are unchanged.
"""

import numpy as np

try:
    from decord import VideoReader, cpu  # noqa: F401
    _DECORD = True
except Exception:  # noqa: BLE001  (broken native lib, not just absent)
    _DECORD = False


def _imageio_reader(path):
    import imageio.v2 as imageio
    return imageio.get_reader(str(path), format="ffmpeg")


def read_all_frames(path) -> np.ndarray:
    """(N, H, W, 3) uint8 — all frames."""
    if _DECORD:
        vr = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        return vr.get_batch(list(range(len(vr)))).asnumpy()
    rd = _imageio_reader(path)
    try:
        return np.stack([f for f in rd])
    finally:
        rd.close()


def read_frames_at(path, idx) -> np.ndarray:
    """(T, H, W, 3) uint8 — the given frame indices."""
    idx = list(idx)
    if _DECORD:
        vr = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        return vr.get_batch(idx).asnumpy()
    return read_all_frames(path)[idx]


def count_frames(path) -> int:
    """Number of video frames."""
    if _DECORD:
        return len(VideoReader(str(path), ctx=cpu(0), num_threads=1))
    rd = _imageio_reader(path)
    try:
        return int(rd.count_frames())
    finally:
        rd.close()
