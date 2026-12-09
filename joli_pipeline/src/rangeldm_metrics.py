"""Direct bridge to the **vendored RangeLDM** metric code (``RangeLDM/metrics``).

Rather than transcribe RangeLDM's JSD/MMD, we import and call their ACTUAL functions —
``point_cloud_to_histogram`` (BEV histogram), ``compute_mmd`` + ``gaussian`` (the Gaussian
MMD with the **spectral / matrix-2 norm** kernel), and ``jsd_2d`` — so our numbers are, by
construction, exactly RangeLDM's (no second implementation to drift).

Their modules import ``pyemd`` / ``sklearn`` / ``matplotlib`` at module top (used only by
``emd()`` / ``mmd_rbf()``, which we never call) and use the ``np.float`` alias removed in
numpy>=1.24. So we install lightweight stub modules + the ``np.float = float`` shim, then
import the real code. Loading is lazy (first call) so importing this module stays cheap.

Point the bridge at a different checkout with ``RANGELDM_METRICS_DIR`` if needed; the
default is the repo's own ``RangeLDM/metrics`` (two levels up from ``joli_pipeline/src``).
"""

import os
import sys
import types
from pathlib import Path

import numpy as np

# repo_root/RangeLDM/metrics  (this file is repo_root/joli_pipeline/src/rangeldm_metrics.py)
_DEFAULT_RANGELDM = Path(__file__).resolve().parents[2] / "RangeLDM" / "metrics"

_loaded: dict = {}


def _ensure_importable() -> Path:
    """Install the stubs/shim and put RangeLDM's ``metrics`` package on ``sys.path``."""
    root = Path(os.environ.get("RANGELDM_METRICS_DIR", _DEFAULT_RANGELDM))
    if not (root / "metrics" / "histogram" / "histogram.py").exists():
        raise FileNotFoundError(
            f"RangeLDM metric code not found under {root}. Set RANGELDM_METRICS_DIR to a "
            "checkout of https://github.com/WoodwindHu/RangeLDM (the 'metrics/' dir).")

    if not hasattr(np, "float"):            # numpy>=1.24 removed the alias RangeLDM uses
        np.float = float                    # type: ignore[attr-defined]

    # Stubs for module-top imports we do NOT exercise (emd/mmd_rbf only): keep them inert.
    for name in ("pyemd", "sklearn", "sklearn.metrics", "matplotlib", "matplotlib.pyplot"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["sklearn"].metrics = sys.modules["sklearn.metrics"]        # type: ignore[attr-defined]
    sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]    # type: ignore[attr-defined]

    p = str(root)
    if p not in sys.path:
        sys.path.insert(0, p)
    return root


def _load() -> dict:
    """Import (once) RangeLDM's real functions and cache them."""
    if _loaded:
        return _loaded
    _ensure_importable()
    from metrics.histogram.histogram import point_cloud_to_histogram  # noqa: E402
    from metrics.histogram.dist_helper import compute_mmd, gaussian    # noqa: E402
    from metrics.histogram.jsd import jsd_2d                           # noqa: E402
    _loaded.update(point_cloud_to_histogram=point_cloud_to_histogram,
                   compute_mmd=compute_mmd, gaussian=gaussian, jsd_2d=jsd_2d)
    return _loaded


# ------------------------------------------------------------ thin wrappers ---

def point_cloud_to_histogram(field_size: float, bins: int, pc: np.ndarray) -> np.ndarray:
    """RangeLDM's BEV histogram (returns just the counts array, i.e. their ``[0]``)."""
    return _load()["point_cloud_to_histogram"](field_size, bins, pc)[0]


def compute_mmd(ref_hists, gen_hists, sigma: float = 0.5) -> float:
    """RangeLDM ``compute_mmd(ref, gen, gaussian, is_hist=True)`` (spectral-norm kernel).

    ``sigma`` is threaded to their ``gaussian`` kernel (default 0.5, RangeLDM's own).
    """
    L = _load()
    return float(L["compute_mmd"](list(ref_hists), list(gen_hists), L["gaussian"],
                                  is_hist=True, sigma=sigma))


def jsd_2d(p: np.ndarray, q: np.ndarray) -> float:
    """RangeLDM ``jsd_2d`` (``scipy`` Jensen-Shannon distance on the flattened PMFs)."""
    return float(_load()["jsd_2d"](np.asarray(p), np.asarray(q)))


if __name__ == "__main__":
    # Smoke test: import RangeLDM's code and run each wrapper once.
    rng = np.random.default_rng(0)
    pc = rng.uniform(-40, 40, size=(2000, 3)).astype(np.float32)
    h = point_cloud_to_histogram(160, 100, pc)
    A = [point_cloud_to_histogram(160, 100, rng.uniform(-40, 40, size=(2000, 3))) for _ in range(6)]
    B = [point_cloud_to_histogram(160, 100, rng.uniform(-40, 40, size=(2000, 3)) + [32, 0, 0])
         for _ in range(6)]
    pa = np.sum(np.stack(A), 0); pb = np.sum(np.stack(B), 0)
    print("histogram shape :", h.shape)
    print("compute_mmd     :", compute_mmd(A, B))
    print("jsd_2d          :", jsd_2d(pa / pa.sum(), pb / pb.sum()))
    print("bridge OK — calling RangeLDM's real code from", _ensure_importable())
