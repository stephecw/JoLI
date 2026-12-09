"""Single-shot polynomial-kernel MMD² for KID / KVD metrics.

Implements the Bińkowski et al. 2018 (ICLR) unbiased estimator of maximum
mean discrepancy squared with the cubic polynomial kernel

    k(x, y) = (x · yᵀ / d + 1)³

where d is the feature dimension. The score is returned multiplied by 1000:
this scaling is conventional from the reference TF1 implementation
(mbinkowski/MMD-GAN compute_scores.py) and matches stylegan-v's compute_kid,
keeping reported values in a readable ~1e-1..1e1 range instead of the raw
1e-4..1e-2 magnitude of the kernel estimator. Drop the factor of 1000
externally if comparing against another reference that omits it.

This is the "single-shot full-pool" variant: MMD² is computed once over
all features in each pool, not averaged over random m-sized subsets as in
the Bińkowski subset estimator. The returned value is therefore
deterministic and has no RNG.

The Gram matrices are accumulated chunk-by-chunk so RAM peaks at
~3 · chunk² · 8 bytes (≈100 MB for chunk=2048) instead of the full
~3 · max(n, m)² · 8 bytes a naive implementation would allocate. The two
SYMMETRIC terms k(x,x) and k(y,y) only sweep the j >= i blocks (the
strictly-upper ones counted twice, since k(u,v) = k(v,u)), halving the
GEMMs/FLOPs of the two dominant terms; same numerical result up to
float64 rounding (~1e-6 relative), the summation order differs.

Backend: float64 throughout, on CPU (numpy) or GPU (torch), auto-selected
based on pool size. On frame-level pools (n ~ 25 k) the GPU path is ~10–100×
faster than numpy CPU; on clip-level pools (n ~ 100) the GPU launch overhead
dominates so numpy CPU wins. Both paths agree to ~1e-12 relative since they
do the exact same chunked Gram accumulation in float64.
"""

import numpy as np
import torch


# Below this max(n, m), the GPU H2D transfer + kernel-launch overhead exceeds
# the matmul speedup. Frame-level KID-Inception / KID-DINOv2 pools sit well
# above this (n ~ 25 k); clip-level KVD-I3D / KVD-VideoMAE pools sit well
# below (n ~ 100), so the two regimes pick different backends automatically.
_GPU_THRESHOLD = 2000


def poly_mmd2(x: np.ndarray, y: np.ndarray, chunk: int = 2048,
              device: str | None = None) -> float:
    """Polynomial-kernel MMD² between two feature pools, ×1000.

    Args:
        x: real features of shape (n, d), n >= 2.
        y: fake features of shape (m, d), m >= 2.
        chunk: row-block size for the Gram-matrix accumulation. Peak RAM
            scales as ~chunk² (one block at a time). Default 2048 → ~33 MB
            per block, which is well under any reasonable host's limit even
            for n = m on the order of 1e5. Lower it if RAM is constrained;
            the result is independent of chunk up to float64 rounding.
        device: backend selection.
            - None (default): GPU (torch float64) if cuda is available and
              max(n, m) >= 2000; CPU (numpy float64) otherwise. Frame-level
              pools auto-route to GPU, clip-level pools stay on CPU.
            - 'cpu': force the numpy float64 path.
            - 'cuda' / 'cuda:0' / ...: force the torch float64 path on that device.
            Both paths agree to ~1e-12 relative since both are float64 with
            the same chunked Gram accumulation.

    Returns:
        MMD²(x, y) × 1000 as a python float. Can be slightly negative for
        very small or near-identical pools (the unbiased estimator is not
        guaranteed non-negative).
    """
    assert x.ndim == 2 and y.ndim == 2, (
        f"poly_mmd2: expected 2D arrays, got x.shape={x.shape}, y.shape={y.shape}"
    )
    assert x.shape[1] == y.shape[1], (
        f"poly_mmd2: feature-dim mismatch: x.shape[1]={x.shape[1]} vs y.shape[1]={y.shape[1]}"
    )
    assert x.shape[0] >= 2 and y.shape[0] >= 2, (
        f"poly_mmd2: need >= 2 samples per side, got n={x.shape[0]}, m={y.shape[0]}"
    )

    n, m = x.shape[0], y.shape[0]
    d = x.shape[1]

    if device is None:
        device = (
            "cuda"
            if (torch.cuda.is_available() and max(n, m) >= _GPU_THRESHOLD)
            else "cpu"
        )

    if device == "cpu":
        sum_xx, tr_xx, sum_yy, tr_yy, sum_xy = _grams_numpy(x, y, d, chunk)
    else:
        sum_xx, tr_xx, sum_yy, tr_yy, sum_xy = _grams_torch(x, y, d, chunk, device)

    mmd2 = (
        (sum_xx - tr_xx) / (n * (n - 1))
        + (sum_yy - tr_yy) / (m * (m - 1))
        - 2.0 * sum_xy / (n * m)
    )

    return float(mmd2) * 1000.0


def _grams_numpy(
    x: np.ndarray, y: np.ndarray, d: int, chunk: int,
) -> tuple[float, float, float, float, float]:
    """Chunked Gram sums on CPU numpy float64. Returns (Σk_xx, tr k_xx,
    Σk_yy, tr k_yy, Σk_xy)."""
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)

    def gram_sum_sym(a: np.ndarray) -> tuple[float, float]:
        """Σ over ALL (i, j) of k(a_i, a_j), plus tr k — HALF the blocks.

        k is symmetric (k(u, v) = k(v, u)), so block (i, j) and block (j, i) have
        the same sum: only j >= i is evaluated and the strictly-upper blocks are
        counted twice. Same kernel values, ~half the GEMMs/FLOPs; the sum differs
        from the full sweep only by float64 rounding (different summation order).
        """
        total = 0.0
        diag = 0.0
        n_a = a.shape[0]
        for i in range(0, n_a, chunk):
            ai = a[i:i + chunk]
            for j in range(i, n_a, chunk):
                aj = a[j:j + chunk]
                k = (ai @ aj.T / d + 1.0) ** 3
                if i == j:
                    # Diagonal block: counted once, and it is the only place the
                    # full-matrix diagonal lives.
                    total += k.sum()
                    diag += np.trace(k)
                else:
                    total += 2.0 * k.sum()
        return total, diag

    def gram_sum_cross(a: np.ndarray, b: np.ndarray) -> float:
        total = 0.0
        for i in range(0, a.shape[0], chunk):
            ai = a[i:i + chunk]
            for j in range(0, b.shape[0], chunk):
                bj = b[j:j + chunk]
                total += ((ai @ bj.T / d + 1.0) ** 3).sum()
        return total

    sum_xx, tr_xx = gram_sum_sym(x)
    sum_yy, tr_yy = gram_sum_sym(y)
    sum_xy = gram_sum_cross(x, y)
    return sum_xx, tr_xx, sum_yy, tr_yy, sum_xy


def _grams_torch(
    x: np.ndarray, y: np.ndarray, d: int, chunk: int, device: str,
) -> tuple[float, float, float, float, float]:
    """Chunked Gram sums on torch float64. Same algorithm as the numpy path,
    same chunk semantics — only the BLAS implementation changes. Each block's
    sum/trace is reduced to a scalar on-device before .item() pulls it back
    to host, so peak host RAM is O(1) and peak device RAM is O(chunk²)."""
    X = torch.as_tensor(x, dtype=torch.float64, device=device)
    Y = torch.as_tensor(y, dtype=torch.float64, device=device)

    def gram_sum_sym(a: torch.Tensor) -> tuple[float, float]:
        """Symmetric Gram sum + trace over HALF the blocks (see the numpy twin)."""
        total = torch.zeros((), dtype=torch.float64, device=device)
        diag = torch.zeros((), dtype=torch.float64, device=device)
        n_a = a.shape[0]
        for i in range(0, n_a, chunk):
            ai = a[i:i + chunk]
            for j in range(i, n_a, chunk):
                aj = a[j:j + chunk]
                k = (ai @ aj.T / d + 1.0) ** 3
                if i == j:
                    total = total + k.sum()
                    diag = diag + torch.diagonal(k).sum()
                else:
                    total = total + 2.0 * k.sum()
        return float(total.item()), float(diag.item())

    def gram_sum_cross(a: torch.Tensor, b: torch.Tensor) -> float:
        total = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, a.shape[0], chunk):
            ai = a[i:i + chunk]
            for j in range(0, b.shape[0], chunk):
                bj = b[j:j + chunk]
                total = total + ((ai @ bj.T / d + 1.0) ** 3).sum()
        return float(total.item())

    sum_xx, tr_xx = gram_sum_sym(X)
    sum_yy, tr_yy = gram_sum_sym(Y)
    sum_xy = gram_sum_cross(X, Y)
    return sum_xx, tr_xx, sum_yy, tr_yy, sum_xy
