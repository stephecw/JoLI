"""Dedicated LiDAR range-image VAE decode (validity stays a raw logit).

The LiDAR range image has three channels with DIFFERENT semantics once we move
to a dedicated LiDAR VAE whose ``conv_out`` is linear (no tanh):

  - ch0 ``range``     : continuous, normalised target in [-1, 1].
  - ch1 ``intensity`` : continuous, normalised target in [-1, 1].
  - ch2 ``validity``  : a **raw logit** (BCEWithLogits target), decoded by
                        thresholding ``logit > 0`` (== prob > 0.5).

The generic ``ltxv_trainer.ltxv_utils.decode_video`` maps the decoder output to
``[0, 1]`` (an ``*0.5 + 0.5`` at the very end) and treats all channels the same.
The old LiDAR path then inverted that with a single ``video * 2 - 1`` over ALL
three channels. That was fine while validity was a bounded ``{-1, +1}`` mask, but
**breaks silently as soon as validity is a free logit**: the planned ``clamp(-1, 1)``
on range/intensity (which replaces the tanh) would crush the validity logit, and a
non-unit ``lidar_scale`` would rescale it. This module splits the channels:

  - range/intensity : invert -> ``clamp(-1, 1)`` -> ``* lidar_scale``.
  - validity        : invert -> **left untouched** (raw logit), thresholded later
                      by ``range_image.range_image_to_points`` (``m > 0``).

Single-sourced so the generation script and the eval gate can't drift. The
``decode_video`` import is lazy so this module stays importable in any env (it is
in ``src/`` next to the env-agnostic ``range_image.py``); only ``decode_lidar_range``
needs diffusers + the trainer package.
"""

from __future__ import annotations

import torch
from torch import Tensor

# Channel indices in the (range, intensity, validity) range image.
_RANGE, _INTENSITY, _VALIDITY = 0, 1, 2


def split_decoded_channels(
    video01: Tensor,
    lidar_scale: float = 1.0,
    binarize_validity: bool = False,
    threshold: float = 0.0,
    mask_hi: float = 1.0,
    mask_lo: float = -1.0,
) -> Tensor:
    """Per-channel post-process of a ``decode_video`` output for LiDAR.

    Args:
        video01: ``decode_video`` output, shape ``(1, 3, T, H, W)`` (or
            ``(3, T, H, W)``), in the ``[0, 1]`` convention (it applied a final
            ``*0.5 + 0.5``).
        lidar_scale: applied to range/intensity ONLY (never the validity channel),
            matching the encode-time ``/lidar_scale`` (default 1.0 = no-op).
        binarize_validity: if True, threshold the validity logit to ``{mask_lo, mask_hi}``
            (= {-1, +1}, the GT mask convention) — used at **generation** so the saved
            range image's mask channel is a clean ±1. If False (default), validity is the
            **raw logit** (threshold stays tunable — used by the eval gate). Either way
            the ``> 0`` selection (``range_image_to_points``) is unchanged. **range/intensity
            are NOT touched** — they stay the raw decoded values (the noise on cells the
            model deems empty is KEPT in the tensor; masking it is the VIZ's job).
        threshold: validity cutoff (``> threshold`` = valid).
        mask_hi / mask_lo: the two mask values when binarising.

    Returns:
        ``(T, 3, H, W)`` fp32: range/intensity inverted to [-1, 1] **and clamped**
        (replaces the tanh role, softer); validity = raw logit, or ±1 if binarised.
    """
    v = video01.float()
    if v.dim() == 5:
        assert v.shape[0] == 1, f"expected batch 1, got {tuple(v.shape)}"
        v = v[0]
    assert v.dim() == 4 and v.shape[0] == 3, f"expected (3,T,H,W), got {tuple(v.shape)}"

    raw = v * 2.0 - 1.0  # invert decode_video's *0.5+0.5 -> raw conv_out (3,T,H,W)
    return _postprocess_convout(raw, lidar_scale, binarize_validity, threshold, mask_hi, mask_lo)


def _postprocess_convout(
    raw: Tensor,
    lidar_scale: float = 1.0,
    binarize_validity: bool = False,
    threshold: float = 0.0,
    mask_hi: float = 1.0,
    mask_lo: float = -1.0,
) -> Tensor:
    """Per-channel LiDAR post-process of a RAW decoder ``conv_out`` ``(3, T, H, W)``.

    Shared by ``split_decoded_channels`` (which first inverts ``decode_video``'s
    ``*0.5+0.5`` to recover the raw conv_out) and ``encode_decode_lidar_range`` (which
    gets the raw conv_out directly from ``vae.decode``). range/intensity ->
    ``clamp(-1,1) * lidar_scale``; validity -> raw logit (or ±1 if ``binarize_validity``).
    Returns ``(T, 3, H, W)``.
    """
    assert raw.dim() == 4 and raw.shape[0] == 3, f"expected (3,T,H,W), got {tuple(raw.shape)}"
    out = raw.clone()
    out[_RANGE] = raw[_RANGE].clamp(-1.0, 1.0) * lidar_scale
    out[_INTENSITY] = raw[_INTENSITY].clamp(-1.0, 1.0) * lidar_scale
    if binarize_validity:
        out[_VALIDITY] = (raw[_VALIDITY] > threshold).to(out.dtype) * (mask_hi - mask_lo) + mask_lo
    # else: out[_VALIDITY] stays the raw logit
    return out.permute(1, 0, 2, 3).contiguous()  # (T, 3, H, W)


@torch.inference_mode()
def encode_decode_lidar_range(
    vae,
    range_image: Tensor,
    lidar_scale: float = 1.0,
    device: torch.device | None = None,
    binarize_validity: bool = False,
    autocast_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """TRUE encode->decode round-trip of a PIXEL range image with **this** VAE.

    Mirrors the training-time validation (``train_lidar_vae.eval_utils._decode_recon``):
    ``z = vae.encode(x).latent_dist.mean`` -> ``vae.decode(z, t=0)`` -> raw ``conv_out``,
    then the LiDAR per-channel post-process. **This is the correct way to gate a fine-tuned
    LiDAR VAE.** Decoding the precomputed ``lidar_range_latents`` instead is a latent-space
    MISMATCH: those latents were produced by the FROZEN RGB VAE encoder ``E0``, but a jointly
    fine-tuned decoder ``D1`` expects its own encoder ``E1``'s latents — ``D1(E0(x)) != x`` —
    so it badly understates the VAE (looks far worse than the W&B val, which round-trips E1->D1).

    Args:
        range_image: pixel range image ``(3, T, H, W)`` (range/intensity in [-1,1],
            validity ±1) — the same layout the trainer's dataset/val yields.
        lidar_scale: divides the input before encode and multiplies range/intensity after
            decode (default 1.0 = no-op), matching the precompute/decode convention.
    Returns ``(T, 3, H, W)`` (validity = raw logit, or ±1 if ``binarize_validity``).
    """
    x = range_image
    assert x.dim() == 4 and x.shape[0] == 3, (
        f"expected pixel range image (3,T,H,W), got {tuple(x.shape)}"
    )
    dev = device or getattr(vae, "device", torch.device("cpu"))
    x = x.to(device=dev, dtype=vae.dtype)
    if lidar_scale != 1.0:
        # Scale range/intensity ONLY (the continuous channels); NEVER the validity logit
        # (dividing it would corrupt the mask, and the post-process never restores it).
        x = x.clone()
        x[_RANGE] = x[_RANGE] / lidar_scale
        x[_INTENSITY] = x[_INTENSITY] / lidar_scale
    x = x.unsqueeze(0)  # (1, 3, T, H, W)
    use_ac = getattr(dev, "type", "cpu") == "cuda"
    with torch.autocast(dev.type, dtype=autocast_dtype, enabled=use_ac):
        z = vae.encode(x).latent_dist.mean
        timestep = torch.zeros(z.shape[0], device=dev, dtype=z.dtype)
        recon = vae.decode(z, timestep, return_dict=False)[0]  # (1, 3, T, H, W) raw conv_out
    raw = recon[0].float().cpu()  # (3, T, H, W)
    return _postprocess_convout(raw, lidar_scale=lidar_scale, binarize_validity=binarize_validity)


def decode_lidar_range(  # noqa: PLR0913
    vae,
    latents: Tensor,
    num_frames: int,
    height: int,
    width: int,
    lidar_scale: float = 1.0,
    device: torch.device | None = None,
    binarize_validity: bool = False,
) -> Tensor:
    """Decode packed LiDAR latents into a ``(T, 3, H, W)`` range image.

    Uses the same ``decode_video`` (latent unpack + de-normalise + VAE decode) as
    the RGB path so the latent convention is single-sourced, then applies the
    LiDAR-specific per-channel handling via ``split_decoded_channels``. Set
    ``binarize_validity=True`` at GENERATION (mask channel → clean ±1, range/intensity
    kept raw); leave False for the eval gate (raw logit). See ``split_decoded_channels``.
    """
    from ltxv_trainer.ltxv_utils import decode_video  # lazy: keeps src/ env-agnostic

    video = decode_video(
        vae=vae, latents=latents, num_frames=int(num_frames),
        height=int(height), width=int(width), device=device,
        patch_size=1, patch_size_t=1,
    )  # (1, 3, T, H, W) in [0, 1]
    return split_decoded_channels(video, lidar_scale=lidar_scale, binarize_validity=binarize_validity)


# --------------------------------------------------------------------- tests ---

def _run_tests() -> None:
    torch.manual_seed(0)
    T, H, W = 2, 4, 5
    # Craft a raw conv_out: range out of bounds (should clamp), intensity in range,
    # validity a LARGE logit (must survive untouched).
    raw = torch.zeros(1, 3, T, H, W)
    raw[0, _RANGE] = 1.7        # > 1  -> clamp to 1
    raw[0, _INTENSITY] = -0.3   # in range -> unchanged
    raw[0, _VALIDITY] = 6.5     # big positive logit -> must stay 6.5 (NOT clamped)
    video01 = raw * 0.5 + 0.5   # what decode_video would emit

    out = split_decoded_channels(video01, lidar_scale=1.0)
    assert out.shape == (T, 3, H, W), f"bad shape {tuple(out.shape)}"
    assert torch.allclose(out[:, _RANGE], torch.ones(T, H, W)), "range not clamped to 1"
    assert torch.allclose(out[:, _INTENSITY], torch.full((T, H, W), -0.3), atol=1e-5), "intensity changed"
    assert torch.allclose(out[:, _VALIDITY], torch.full((T, H, W), 6.5), atol=1e-4), "validity logit corrupted!"
    print("split: clamp(range/int) + raw validity logit : OK")

    # Negative logit -> empty after >0 threshold; and lidar_scale hits range/int only.
    raw2 = torch.zeros(1, 3, T, H, W)
    raw2[0, _RANGE] = 0.4
    raw2[0, _VALIDITY] = -4.0
    out2 = split_decoded_channels(raw2 * 0.5 + 0.5, lidar_scale=2.0)
    assert torch.allclose(out2[:, _RANGE], torch.full((T, H, W), 0.8), atol=1e-5), "lidar_scale not applied to range"
    assert torch.allclose(out2[:, _VALIDITY], torch.full((T, H, W), -4.0), atol=1e-4), "lidar_scale leaked into validity"
    assert bool((out2[:, _VALIDITY] > 0).sum() == 0), "negative logit should threshold to empty"
    print("split: lidar_scale on range/int only, logit>0 threshold : OK")

    # binarize_validity: validity -> ±1 by sign; range/intensity stay RAW (clamped, NOT sentineled);
    # selection set (>0) unchanged vs the raw-logit output.
    raw3 = torch.zeros(1, 3, T, H, W)
    raw3[0, _RANGE] = 0.4
    raw3[0, _INTENSITY] = 0.2
    raw3[0, _VALIDITY, 0] = 3.0     # frame 0 valid
    raw3[0, _VALIDITY, 1] = -2.0    # frame 1 invalid
    v3 = raw3 * 0.5 + 0.5
    plain = split_decoded_channels(v3)                                  # raw logit
    binv = split_decoded_channels(v3, binarize_validity=True)           # ±1 mask
    assert torch.equal(binv[0, _VALIDITY], torch.ones(H, W)), "valid cell -> +1"
    assert torch.equal(binv[1, _VALIDITY], -torch.ones(H, W)), "invalid cell -> -1"
    assert set(torch.unique(binv[:, _VALIDITY]).tolist()) <= {-1.0, 1.0}, "validity not in {-1,+1}"
    # range/intensity must stay raw (NOT sentineled) on both valid AND invalid frames:
    assert torch.allclose(binv[:, _RANGE], torch.full((T, H, W), 0.4), atol=1e-5), "range must stay raw"
    assert torch.allclose(binv[:, _INTENSITY], torch.full((T, H, W), 0.2), atol=1e-5), "intensity must stay raw"
    assert torch.equal(binv[:, _VALIDITY] > 0, plain[:, _VALIDITY] > 0), "selection set changed"
    print("split: binarize_validity -> ±1, range/int stay RAW, selection intact : OK")
    print("\nall checks passed.")


if __name__ == "__main__":
    _run_tests()
