"""Monge Inception Distance (MIND) — sliced 2-Wasserstein² for the MIND metric.

Implements Glaszer et al. 2026 (arXiv:2605.06797) MIND score:

    MIND(X, Y) = α · E_u~U(S^{d-1})[ W²₂(uᵀX, uᵀY) ]

with α = 3·d (paper scaling, calibrates MIND on the same numeric range as FID
for a *given* backbone — values are NOT directly comparable across backbones
since α scales with d). The expectation is Monte-Carlo estimated with M random
unit directions, and the 1-D W²₂ between two equal-size pools reduces to the
mean squared difference of their sorted projections.

This is the GPU-accelerated, vectorized variant of the paper's Figure 4(b)
PyTorch snippet: instead of a Python loop over M projections, we project all
M directions in one matmul `X @ Uᵀ` (shape (n, M)) and call `torch.sort(dim=0)`
once on each pool. Same floating-point math, ~M× fewer kernel launches.

For unequal pool sizes the larger side is subsampled (deterministic, same
RNG generator as the projections) to n_common = min(n_x, n_y) so the
sort-and-subtract estimator stays well-defined. Drop is fine in practice
because MIND is sample-efficient (cf. paper §4: 5 k samples ≈ FID-50 k).
"""

from typing import Union

import numpy as np
import torch


def mind(
    x: Union[np.ndarray, torch.Tensor],
    y: Union[np.ndarray, torch.Tensor],
    *,
    num_projections: int = 1000,
    seed: int = 42,
    device: str | None = None,
) -> float:
    """Monge Inception Distance between two feature pools.

    Args:
        x: real features of shape (n, d), n >= 2. np.ndarray or torch.Tensor.
        y: fake features of shape (m, d), m >= 2. np.ndarray or torch.Tensor.
        num_projections: M, number of random unit directions on S^(d-1).
            Default 1000 matches the paper. M=100 already gives near-identical
            performance per the paper's ablation (Section 4.3); larger M only
            reduces estimator variance.
        seed: RNG seed. Used for BOTH the random projections AND the optional
            subsampling when n != m. Two calls with the same (x, y, M, seed)
            return byte-identical floats.
        device: 'cuda' / 'cpu' / None. None autoselects cuda if available.

    Returns:
        MIND(x, y) as a python float. Symmetric in (x, y) to floating-point
        precision (sort + mean-of-squares is symmetric; the seed is reused).
        Equal-pool case `mind(x, x)` returns 0 exactly (modulo float roundoff
        in the matmul) since sort(uᵀx) == sort(uᵀx) for every direction u.
    """
    assert x.ndim == 2 and y.ndim == 2, (
        f"mind: expected 2D arrays, got x.shape={tuple(x.shape)}, y.shape={tuple(y.shape)}"
    )
    assert x.shape[1] == y.shape[1], (
        f"mind: feature-dim mismatch: x.shape[1]={x.shape[1]} vs y.shape[1]={y.shape[1]}"
    )
    assert x.shape[0] >= 2 and y.shape[0] >= 2, (
        f"mind: need >= 2 samples per side, got n={x.shape[0]}, m={y.shape[0]}"
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Same Generator drives both projections and subsampling: a single seed
    # makes the entire function deterministic.
    gen = torch.Generator(device=device).manual_seed(int(seed))

    X = torch.as_tensor(x, dtype=torch.float32, device=device)
    Y = torch.as_tensor(y, dtype=torch.float32, device=device)
    n, d = int(X.shape[0]), int(X.shape[1])
    m = int(Y.shape[0])

    # Subsample the larger pool to n_common. The paper assumes equal-size
    # pools; we drop excess samples rather than interpolate quantiles (simpler,
    # exact match to the paper estimator, and MIND is sample-efficient).
    n_common = min(n, m)
    if n > n_common:
        idx = torch.randperm(n, generator=gen, device=device)[:n_common]
        X = X[idx]
    if m > n_common:
        idx = torch.randperm(m, generator=gen, device=device)[:n_common]
        Y = Y[idx]

    # M projections sampled isotropically then normalized to S^(d-1) —
    # equivalent to uniform on the unit sphere.
    U = torch.randn(num_projections, d, generator=gen, device=device)
    U = U / U.norm(dim=1, keepdim=True)

    # Vectorize the paper's per-projection loop: project all M directions in
    # one matmul, then sort each (length-n_common) column independently.
    PX = (X @ U.T).sort(dim=0).values  # (n_common, M)
    PY = (Y @ U.T).sort(dim=0).values  # (n_common, M)

    # .mean() divides by n_common * M, equivalent to the paper's
    # `total / (len(X) * n_projections)` after summing |·|².
    alpha = 3.0 * d
    return float(alpha * ((PX - PY) ** 2).mean().item())
