"""Loss for the dedicated LiDAR range-image VAE fine-tune.

The decoder ``conv_out`` is linear (3 channels). Targets follow ``range_image.py``:
  - ch0 ``range``     in [-1, 1] (sentinel -1 on empty cells),
  - ch1 ``intensity`` in [-1, 1] (sentinel -1 on empty cells),
  - ch2 ``validity``  in {-1, +1}.

Total loss:
    L = lambda_range * L1_range  + lambda_intensity * L1_intensity
        + lambda_validity * BCE(validity)  + kl_weight * KL

  - L1_range / L1_intensity : L1, **masked by GT validity** (range/intensity are
    meaningless where there is no return), normalised by the number of valid cells.
    Set ``mask_l1=False`` for the dense ablation.
  - BCE(validity) : ``binary_cross_entropy_with_logits`` on the raw validity logit,
    **dense** over all cells, target ``(v + 1) / 2`` in {0, 1}, ``pos_weight``.
    ``pos_weight = n_empty / n_full ≈ 0.38`` (measured): range images are mostly
    full (fill ≈ 0.72), so the lazy failure is "full everywhere" and ``pos_weight < 1``
    down-weights the positive (full) class. No focal loss (imbalance too modest).
  - KL : computed **transparently** from the posterior moments rather than via
    diffusers' ``DiagonalGaussianDistribution.kl()``. Two reasons: (1) the LTX VAE
    uses a single SHARED logvar channel (``latent_log_var`` "uniform"), so ``.kl()``
    is well-defined but reduces in practice to L2 on the means μ plus the (shared)
    variance term; (2) diffusers' ``.kl()`` hardcodes ``sum(dim=[1,2,3])`` which on a
    5D ``(B,C,T,H,W)`` video latent silently skips the W axis. Per-element
    ``0.5·(μ² + var − 1 − logvar).mean()`` is dimension-agnostic and degrades to
    ``0.5·μ².mean()`` (+const) if the variance term is ever constant. LTX trains the
    VAE with uniform-variance latent reg, NOT a standard KL, so there is no canonical
    weight — keep ``kl_weight`` tiny (default 1e-6) to avoid over-regularising the
    pretrained latent.

CPU self-test: ``python -m train_lidar_vae.losses``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

_RANGE, _INTENSITY, _VALIDITY = 0, 1, 2


@dataclass
class LidarVaeLossWeights:
    lambda_range: float = 1.0
    lambda_intensity: float = 1.0
    lambda_validity: float = 1.0
    kl_weight: float = 1e-6
    pos_weight: float = 0.38
    mask_l1: bool = True


def _masked_l1(pred: Tensor, target: Tensor, valid: Tensor, mask_l1: bool) -> Tensor:
    """L1 over (optionally) GT-valid cells, normalised by the kept-cell count."""
    err = (pred - target).abs()
    if not mask_l1:
        return err.mean()
    w = valid.to(err.dtype)
    return (err * w).sum() / w.sum().clamp(min=1.0)


def kl_from_posterior(posterior, logvar_min: float = -30.0, logvar_max: float = 20.0) -> Tensor:
    """Transparent, dimension-agnostic KL from posterior moments (see module doc).

    ``logvar`` is clamped to ``[logvar_min, logvar_max]`` (the standard VAE range) and
    ``var`` recomputed from the CLAMPED logvar — so the KL is self-contained and a transient
    encoder blow-up can't drive ``var = exp(logvar)`` (hence the KL + its gradient) to
    infinity; the clamp also zeroes the KL gradient once logvar saturates. (diffusers'
    ``DiagonalGaussianDistribution`` already applies the same clamp; we re-apply it so we
    don't depend on that and ``var`` matches the clamp exactly.)
    """
    mean = posterior.mean
    logvar = posterior.logvar.clamp(logvar_min, logvar_max)
    var = logvar.exp()
    return 0.5 * (mean.pow(2) + var - 1.0 - logvar).mean()


def lidar_vae_loss(
    recon: Tensor,
    target: Tensor,
    posterior=None,
    weights: LidarVaeLossWeights | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute the LiDAR VAE loss.

    Args:
        recon:  ``(B, 3, T, H, W)`` raw decoder output (range/intensity linear,
                validity = logit).
        target: ``(B, 3, T, H, W)`` GT range image (ch2 in {-1, +1}).
        posterior: the encoder's ``latent_dist`` (for KL); if None or kl_weight==0,
                the KL term is 0.
        weights: loss weights (defaults: all λ=1, kl_weight=1e-6, pos_weight=0.38).

    Returns:
        ``(total, components)`` where ``components`` are detached scalars for logging.
    """
    w = weights or LidarVaeLossWeights()
    assert recon.shape == target.shape and recon.shape[1] == 3, (
        f"recon/target must be (B,3,T,H,W); got {tuple(recon.shape)} / {tuple(target.shape)}"
    )

    valid = target[:, _VALIDITY] > 0  # (B, T, H, W) bool — GT mask

    l1_range = _masked_l1(recon[:, _RANGE], target[:, _RANGE], valid, w.mask_l1)
    l1_intensity = _masked_l1(recon[:, _INTENSITY], target[:, _INTENSITY], valid, w.mask_l1)

    tgt_validity = (target[:, _VALIDITY] + 1.0) * 0.5  # {-1,+1} -> {0,1}
    pos_weight = torch.as_tensor(w.pos_weight, device=recon.device, dtype=recon.dtype)
    bce_validity = F.binary_cross_entropy_with_logits(
        recon[:, _VALIDITY], tgt_validity.to(recon.dtype), pos_weight=pos_weight,
    )

    if posterior is not None and w.kl_weight > 0:
        kl = kl_from_posterior(posterior)
    else:
        kl = recon.new_zeros(())

    total = (
        w.lambda_range * l1_range
        + w.lambda_intensity * l1_intensity
        + w.lambda_validity * bce_validity
        + w.kl_weight * kl
    )
    components = {
        "l1_range": l1_range.detach(),
        "l1_intensity": l1_intensity.detach(),
        "bce_validity": bce_validity.detach(),
        "kl": kl.detach(),
        "total": total.detach(),
    }
    return total, components


# --------------------------------------------------------------------- tests ---

class _StubPosterior:
    """Mimics diffusers' DiagonalGaussianDistribution moments (uniform logvar)."""

    def __init__(self, mean: Tensor, logvar: Tensor):
        self.mean = mean
        self.logvar = logvar
        self.var = torch.exp(logvar)


def _run_tests() -> None:
    torch.manual_seed(0)
    B, T, H, W = 2, 3, 8, 16

    # --- a GT range image: ~72% full, range/int in [-1,1], mask in {-1,+1} -------
    target = torch.empty(B, 3, T, H, W).uniform_(-1, 1)
    valid = torch.rand(B, T, H, W) < 0.72
    target[:, _VALIDITY] = torch.where(valid, 1.0, -1.0)
    # sentinel on empties for range/intensity (as the real pipeline does)
    for ch in (_RANGE, _INTENSITY):
        target[:, ch] = torch.where(valid, target[:, ch], torch.full_like(target[:, ch], -1.0))

    w = LidarVaeLossWeights()

    # 1) near-perfect reconstruction -> all terms small.
    recon = target.clone()
    recon[:, _VALIDITY] = torch.where(valid, 12.0, -12.0)  # confident logits
    total, comp = lidar_vae_loss(recon, target, posterior=None, weights=w)
    assert comp["l1_range"] < 1e-6 and comp["l1_intensity"] < 1e-6, comp
    assert comp["bce_validity"] < 1e-3, comp["bce_validity"]
    assert comp["kl"] == 0.0, "kl should be 0 without a posterior"
    print(f"perfect recon: l1={comp['l1_range']:.2e}/{comp['l1_intensity']:.2e} "
          f"bce={comp['bce_validity']:.2e} total={float(total):.2e} : OK")

    # 2) masking actually excludes empty cells: corrupting range only on EMPTY cells
    #    must not change the masked L1_range (but does change the dense one).
    recon2 = target.clone()
    recon2[:, _VALIDITY] = torch.where(valid, 12.0, -12.0)
    recon2[:, _RANGE] = torch.where(valid, target[:, _RANGE], torch.full_like(target[:, _RANGE], 0.9))
    _, c_masked = lidar_vae_loss(recon2, target, weights=w)
    _, c_dense = lidar_vae_loss(recon2, target, weights=LidarVaeLossWeights(mask_l1=False))
    assert c_masked["l1_range"] < 1e-6, f"masked L1 leaked empty cells: {c_masked['l1_range']}"
    assert c_dense["l1_range"] > 1e-2, "dense L1 should see the corrupted empty cells"
    print(f"masking: masked L1_range={c_masked['l1_range']:.2e} (≈0) vs "
          f"dense={c_dense['l1_range']:.3f} : OK")

    # 3) pos_weight scales the positive (full) class: BCE error placed on FULL cells
    #    grows with pos_weight; on EMPTY cells it does not.
    recon_bad_full = target.clone()
    recon_bad_full[:, _VALIDITY] = torch.where(valid, -2.0, -12.0)   # wrong on full cells
    _, c_pw_lo = lidar_vae_loss(recon_bad_full, target, weights=LidarVaeLossWeights(pos_weight=0.38))
    _, c_pw_hi = lidar_vae_loss(recon_bad_full, target, weights=LidarVaeLossWeights(pos_weight=1.0))
    assert c_pw_hi["bce_validity"] > c_pw_lo["bce_validity"], "pos_weight should up-weight full-class errors"
    print(f"pos_weight: BCE(full errors) {c_pw_lo['bce_validity']:.3f} @0.38 < "
          f"{c_pw_hi['bce_validity']:.3f} @1.0 : OK")

    # 4) transparent KL: finite, differentiable, and matches the degenerate proxy
    #    0.5·μ² when logvar==0 (var==1 -> var-1-logvar==0).
    mean = torch.randn(B, 4, T, H, W, requires_grad=True)
    logvar0 = torch.zeros_like(mean)
    post0 = _StubPosterior(mean, logvar0)
    kl0 = kl_from_posterior(post0)
    proxy = 0.5 * mean.pow(2).mean()
    assert torch.allclose(kl0, proxy, atol=1e-6), f"kl {float(kl0)} != 0.5μ² {float(proxy)} at logvar=0"
    # shared (uniform-across-channels) logvar, like the real LTX encoder:
    shared_lv = torch.randn(B, 1, T, H, W).repeat(1, 4, 1, 1, 1).requires_grad_(True)
    kl_s = kl_from_posterior(_StubPosterior(mean, shared_lv))
    kl_s.backward()
    assert torch.isfinite(kl_s) and bool(torch.isfinite(mean.grad).all()), "KL not finite/differentiable"
    print(f"transparent KL: =0.5μ² at logvar=0 ({float(kl0):.3f}); shared-logvar finite "
          f"({float(kl_s):.3f}) + differentiable : OK")

    print("\nall checks passed.")


if __name__ == "__main__":
    _run_tests()
