"""Circular (360°) convolution on the azimuth/width axis for the LiDAR VAE (v2).

A LiDAR range image is **periodic in azimuth**: column 0 (0°) and column W-1 (≈360°)
are physically adjacent. The stock LTX VAE convolutions zero-pad the width axis, which
injects a fake discontinuity at that seam (RangeLDM uses circular conv across azimuth for
exactly this reason). This module patches a loaded ``AutoencoderKLLTXVideo`` in place so
every spatial conv pads the **width** axis circularly while leaving **height** (elevation /
beams — NOT periodic) zero-padded and **time** untouched (already causal-replicate).

Mechanism — the VAE uses one conv class ``LTXVideoCausalConv3d`` (diffusers 0.33.1) whose
``forward`` does the temporal padding manually then delegates H+W padding to an inner
``nn.Conv3d(padding=(0, h, w), padding_mode="zeros")``. We CANNOT just flip ``padding_mode``
to ``"circular"`` — that would wrap BOTH H and W. So per conv we: drop the inner conv's W
padding (``padding -> (0, h, 0)``), remember the original W pad, and rebind ``forward`` to a
variant that circular-pads W before the conv. Tensor layout is ``(B, C, T, H, W)``.

This is a **code-level** behaviour, NOT stored in the weights: ``save_pretrained`` saves
only weights, so the patch must be re-applied every time a v2 checkpoint is loaded (training,
val, AND downstream decode). The training run drops a ``circular_width.json`` marker next to
each saved VAE; ``maybe_patch_vae_circular_from_marker`` re-applies the patch from that marker
at every decode/eval load site so a v2 VAE always decodes with the convs it was trained with.

CPU self-test (needs the trainer venv for diffusers): ``python -m src.ltx_circular_conv``.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

# Default to the rank-agnostic concat (NOT F.pad): on a 5D (B,C,T,H,W) tensor, circular
# F.pad with a length-2 spec raises `NotImplementedError: Only 2D..5D padding with
# non-constant padding are supported` — circular needs the pad rank to match the input
# (a 5D circular pad must be a length-6 spec). Concat sidesteps the caveat entirely, works
# on any rank/torch version, and is bit-identical. Set True to use F.pad's (correct) length-6
# form instead (the self-test proves the two agree).
_USE_FPAD_CIRCULAR = False


def _pad_width_circular(x: Tensor, wp: int) -> Tensor:
    """Circular-pad the LAST dim (width / azimuth) by ``wp`` on both sides; other dims untouched."""
    if wp <= 0:
        return x
    if _USE_FPAD_CIRCULAR:
        # 5D circular F.pad needs a length-6 spec (W, H, T); pad ONLY W (H/T get 0).
        # A length-2 spec raises NotImplementedError on 5D — see the module note above.
        return F.pad(x, (wp, wp, 0, 0, 0, 0), mode="circular")
    # Rank-agnostic, unambiguous equivalent (works on any rank, any torch version).
    return torch.cat([x[..., -wp:], x, x[..., :wp]], dim=-1)


def _circular_forward(self, hidden_states: Tensor) -> Tensor:
    """Drop-in for ``LTXVideoCausalConv3d.forward`` with circular WIDTH padding.

    Identical temporal padding to the original (causal: replicate the first frame
    ``T_k-1`` times; non-causal: replicate first/last ``(T_k-1)//2`` each), then circular-pad
    W by ``self._circular_width_pad`` before the inner conv (whose W padding we removed at
    patch time). H stays zero-padded inside the conv.
    """
    time_kernel_size = self.kernel_size[0]
    if self.is_causal:
        pad_left = hidden_states[:, :, :1, :, :].repeat((1, 1, time_kernel_size - 1, 1, 1))
        hidden_states = torch.cat([pad_left, hidden_states], dim=2)
    else:
        pad_left = hidden_states[:, :, :1, :, :].repeat((1, 1, (time_kernel_size - 1) // 2, 1, 1))
        pad_right = hidden_states[:, :, -1:, :, :].repeat((1, 1, (time_kernel_size - 1) // 2, 1, 1))
        hidden_states = torch.cat([pad_left, hidden_states, pad_right], dim=2)
    hidden_states = _pad_width_circular(hidden_states, self._circular_width_pad)
    return self.conv(hidden_states)


def patch_vae_circular_width(vae) -> int:
    """Patch every spatial ``LTXVideoCausalConv3d`` in ``vae`` to circular WIDTH padding, in place.

    Returns the number of convs patched. Skips 1×1×1 pointwise convs (``conv_shortcut``,
    original W pad 0 — no width extent). Idempotent: a conv already carrying
    ``_circular_width_pad`` is left as-is. Reads the conv's ORIGINAL W padding (``p[2]``)
    rather than recomputing ``kernel//2`` — equivalent for odd same-padding, robust to any
    W dilation/asymmetry. Apply on the fp32 model BEFORE torch.compile / accelerator.prepare
    so Dynamo/DDP/grad-ckpt see the patched forward.
    """
    from diffusers.models.autoencoders.autoencoder_kl_ltx import LTXVideoCausalConv3d  # noqa: PLC0415

    n = 0
    for m in vae.modules():
        if not isinstance(m, LTXVideoCausalConv3d):
            continue
        if getattr(m, "_circular_width_pad", None) is not None:
            continue  # already patched — idempotent
        p = tuple(m.conv.padding)  # (t_pad=0, height_pad, width_pad)
        if p[2] <= 0:
            continue  # 1×1×1 pointwise (shortcut) — no width to wrap
        m._circular_width_pad = int(p[2])           # remember the original W pad
        m.conv.padding = (p[0], p[1], 0)            # keep H zero-pad, remove conv's W pad
        m.forward = types.MethodType(_circular_forward, m)
        n += 1
    return n


def maybe_patch_vae_circular_from_marker(vae, vae_dir) -> bool:
    """If ``<vae_dir>/circular_width.json`` exists, apply the circular-width patch. Returns whether it did.

    The single helper every decode/eval load site calls right after
    ``AutoencoderKLLTXVideo.from_pretrained(vae_dir)`` so a v2 checkpoint decodes with the
    convs it was trained with. Non-v2 VAE dirs (no marker) are left untouched.
    """
    if vae_dir is None:
        return False
    marker = Path(vae_dir) / "circular_width.json"
    if not marker.is_file():
        return False
    n = patch_vae_circular_width(vae)
    print(f"[circular] {marker} found → patched {n} convs to circular width padding")
    return True


# --------------------------------------------------------------------- tests ---

def _run_tests() -> None:
    from diffusers.models.autoencoders.autoencoder_kl_ltx import LTXVideoCausalConv3d

    torch.manual_seed(0)
    B, C, T, H, W = 2, 4, 3, 6, 8

    def make_conv(kernel, is_causal):
        return LTXVideoCausalConv3d(C, C, kernel_size=kernel, is_causal=is_causal).double().eval()

    # --- 1. correctness vs an explicit manual reference, on a real 5D tensor (pad W only) ---
    conv = make_conv(3, is_causal=False)
    x = torch.randn(B, C, T, H, W, dtype=torch.float64)
    ref_out = conv(x)  # stock: zeros on H AND W
    wp = conv.conv.padding[2]
    patch_vae_circular_width_on_module = patch_vae_circular_width  # alias for clarity

    # Patch a module directly by wrapping it in a tiny holder so patch_vae walks it.
    holder = torch.nn.Module()
    holder.c = conv
    npatched = patch_vae_circular_width_on_module(holder)
    assert npatched == 1, f"expected to patch 1 conv, patched {npatched}"
    assert conv._circular_width_pad == wp

    # Manual reference (unambiguous): replicate forward explicitly — temporal pad (non-causal,
    # T_k=3 → replicate first/last frame once), then circular-pad W via concat, then zero-pad H,
    # then the (now padding-less) conv. F.pad H-zeros uses a length-4 const spec (allowed on 5D).
    tk = conv.kernel_size[0]
    pl = x[:, :, :1, :, :].repeat((1, 1, (tk - 1) // 2, 1, 1))
    pr = x[:, :, -1:, :, :].repeat((1, 1, (tk - 1) // 2, 1, 1))
    x_ref = torch.cat([pl, x, pr], dim=2)                            # temporal (non-causal)
    x_ref = torch.cat([x_ref[..., -wp:], x_ref, x_ref[..., :wp]], dim=-1)  # W circular
    x_ref = F.pad(x_ref, (0, 0, wp, wp), mode="constant", value=0.0)  # H zeros
    # conv.conv now has padding (0, h, 0); we already padded T/H/W manually, so temporarily zero it.
    saved_pad = conv.conv.padding
    conv.conv.padding = (0, 0, 0)
    manual = conv.conv(x_ref)
    conv.conv.padding = saved_pad
    got = conv(x)  # default path = concat
    assert got.shape == ref_out.shape, f"shape changed: {tuple(got.shape)} vs {tuple(ref_out.shape)}"
    assert torch.allclose(got, manual, atol=1e-10), "patched conv (concat) != manual reference"

    # The (length-6) F.pad-circular path must agree with the concat default on a real 5D tensor.
    global _USE_FPAD_CIRCULAR
    _USE_FPAD_CIRCULAR = True
    got_fpad = conv(x)
    _USE_FPAD_CIRCULAR = False
    assert torch.allclose(got, got_fpad, atol=1e-10), "concat default != F.pad(length-6) circular"
    print(f"correctness (5D, pad W only): concat == manual == F.pad(len-6)  (wp={wp}) : OK")

    # --- 2. seam shift-equivariance: conv(roll(x)) == roll(conv(x)) along W (stride-1) ---
    for k in (1, 3, W // 2):
        lhs = conv(torch.roll(x, shifts=k, dims=-1))
        rhs = torch.roll(conv(x), shifts=k, dims=-1)
        assert torch.allclose(lhs, rhs, atol=1e-10), f"not shift-equivariant along W for k={k}"
    # ... and the STOCK (zeros) conv is NOT shift-equivariant near the seam (sanity on the test).
    stock = make_conv(3, is_causal=False)
    if not torch.allclose(stock(torch.roll(x, 1, -1)), torch.roll(stock(x), 1, -1), atol=1e-6):
        print("seam shift-equivariance: circular OK, stock-zeros correctly FAILS : OK")
    else:
        raise AssertionError("stock zero-pad conv was unexpectedly shift-equivariant — test is blind")

    # --- 3. 1×1×1 pointwise convs are left untouched; re-patch is a no-op ---
    holder2 = torch.nn.Module()
    holder2.pointwise = make_conv(1, is_causal=True)   # 1×1×1 -> W pad 0
    holder2.spatial = make_conv(3, is_causal=True)     # 3×3×3 -> W pad 1
    n1 = patch_vae_circular_width(holder2)
    assert n1 == 1, f"only the 3×3×3 should be patched, got {n1}"
    assert getattr(holder2.pointwise, "_circular_width_pad", None) is None, "1×1×1 wrongly patched"
    assert holder2.spatial._circular_width_pad == 1
    n2 = patch_vae_circular_width(holder2)  # idempotent
    assert n2 == 0, f"re-patch should be a no-op, patched {n2}"
    print("pointwise untouched + idempotent re-patch : OK")

    print("\nALL ltx_circular_conv self-tests passed.")


if __name__ == "__main__":
    _run_tests()
