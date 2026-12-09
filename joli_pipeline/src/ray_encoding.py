# MIT License
#
# Copyright (c) Authors of
# "Cameras as Relative Positional Encoding" https://arxiv.org/pdf/2507.10496
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""UCPE Relative Ray Encoding (RRE) for the dual-branch RGB+LiDAR inter-modal cross-attn.

Per-token *relative ray* positional encoding applied inside the inter-modal cross-attention
of the dual-branch model: a slice of each attention head's channels encodes the token's
viewing-ray geometry (origin ``o`` + unit direction ``d``) in a **shared per-clip ego-0
frame**, the remaining channels carry a **temporal RoPE** on the latent-frame index. Because
the geometric part is a GTA-style block-diagonal SE(3) transform, the attention logits depend
only on the *relative* ray pose between query and key — so an RGB pixel-ray and a LiDAR beam
pointing the same world direction attend strongly. This is what gives the two
non-corresponding token grids (RGB pixels vs LiDAR cells) a meaningful cross-modal
positional correspondence.

We take the **Relative Ray Encoding** of UCPE only (NO Absolute Orientation Encoding).

Attribution / licensing
------------------------
The GTA block-diagonal attention transforms below (``_invert_se3``, ``_apply_projmat``,
``_rope_precompute_coeffs``, ``_rope_apply``, ``_apply_block_diagonal`` and the
``P_T`` / ``P_inv`` / ``P`` query/key/output structure) are a **verbatim port** of the
MIT-licensed reference implementation of
    "Cameras as Relative Positional Encoding" (PRoPE), arXiv:2507.10496
as vendored in UCPE (``thirdparty/prope/torch.py``). MIT License, Copyright (c) the PRoPE
authors. The ray-to-world basis construction follows UCPE's ``world_to_ray_mats``
    "UCPE: ..." arXiv:2512.07237, https://github.com/chengzhag/UCPE (``src/camera_control.py``)
with one deliberate divergence: we build the ray basis from a **shared world-up reference**
(ego/world vertical) instead of the per-camera y-axis, so the basis is identical across the
RGB and LiDAR branches for the same world direction — required for clean cross-modal
correspondence in the shared ego frame.

Pure numpy/torch (no diffusers / no nuscenes-devkit) so it imports in either env and is CPU
unit-testable: ``python -m src.ray_encoding``.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .plucker import build_c2w, k3x3_to_fxfycxcy, scale_intrinsics

# nuScenes ego frame: x forward, y left, z up. World = ego pose at frame 0 (same axes).
WORLD_UP = (0.0, 0.0, 1.0)


# ============================================================================
# GTA / PRoPE block-diagonal attention transforms (MIT-licensed port, see header)
# ============================================================================

def _invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Invert a (..., 4, 4) SE(3) matrix."""
    assert T.shape[-2:] == (4, 4)
    Rinv = T[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _apply_projmat(feats: torch.Tensor, mats: torch.Tensor) -> torch.Tensor:
    """Apply a per-token (B, L, 4, 4) homogeneous transform to the geometry channels.

    ``feats`` is (B, n_heads, L, geom_dim); geom_dim is grouped into 4-vectors and each
    is left-multiplied by the token's matrix. Mirrors PRoPE ``_apply_tiled_projmat``
    (per-ray path).
    """
    B, Hn, L, gd = feats.shape
    assert gd % 4 == 0, f"geom_dim {gd} must be divisible by 4"
    f = feats.view(B, Hn, L, gd // 4, 4)
    # Compute in fp32 then cast back to the feats dtype: the SE(3) matrices are fp32 (built from
    # fp32 rays, with translations up to ~tens of m) while the attention features are bf16 at
    # inference (no autocast in the diffusers pipeline) -> a mixed-dtype einsum errors
    # ("expected BFloat16 but found Float"). Mirrors the rope half's `feats.float()*cos` handling.
    out = torch.einsum("blij,bhlpj->bhlpi", mats.float(), f.float())
    return out.reshape(B, Hn, L, gd).to(feats.dtype)


def _rope_precompute_coeffs(
    positions: torch.Tensor,  # (B, L) float
    num_freqs: int,
    freq_base: float = 100.0,
    freq_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cos/sin for per-token scalar positions. Returns (B, 1, L, num_freqs) each."""
    freqs = freq_scale * (
        freq_base ** (-torch.arange(num_freqs, device=positions.device, dtype=torch.float32) / num_freqs)
    )  # (num_freqs,)
    angles = positions[..., None].float() * freqs  # (B, L, num_freqs)
    angles = angles.unsqueeze(1)  # (B, 1, L, num_freqs)
    return torch.cos(angles), torch.sin(angles)


def _rope_apply(feats: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Apply RoPE to the temporal channels ('split' convention, as in PRoPE)."""
    half = feats.shape[-1] // 2
    cos = cos.to(feats.dtype)
    sin = sin.to(feats.dtype)
    x_in = feats[..., :half]
    y_in = feats[..., half:]
    if not inverse:
        return torch.cat([cos * x_in + sin * y_in, -sin * x_in + cos * y_in], dim=-1)
    return torch.cat([cos * x_in - sin * y_in, sin * x_in + cos * y_in], dim=-1)


# ============================================================================
# Ray basis (world -> ray local SE(3)), UCPE-style with shared world-up reference
# ============================================================================

def raymats_from_rays(
    rays_o: torch.Tensor,  # (..., 3) origin in world (ego-0) frame
    rays_d: torch.Tensor,  # (..., 3) direction in world frame (need not be unit)
    up_ref: tuple[float, float, float] = WORLD_UP,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-token world->ray SE(3) transform ``P``. Returns (..., 4, 4).

    Ray-local axes: ``z = d`` (dir), ``x = up_ref x d``, ``y = z x x`` (UCPE
    ``world_to_ray_mats`` with a shared world-up reference instead of the camera y-axis,
    so the basis is identical across modalities for the same world direction). Degenerate
    when ``d || up_ref`` (cross-product collapses) -> that token's matrix falls back to
    identity (no geometric encoding), matching UCPE's NaN handling.
    """
    z = F.normalize(rays_d, dim=-1, eps=eps)
    up = torch.tensor(up_ref, device=rays_d.device, dtype=rays_d.dtype).expand_as(z)
    x = torch.cross(up, z, dim=-1)
    x_norm = x.norm(dim=-1, keepdim=True)
    degenerate = (x_norm.squeeze(-1) < 1e-4)
    x = F.normalize(x, dim=-1, eps=eps)
    y = torch.cross(z, x, dim=-1)
    y = F.normalize(y, dim=-1, eps=eps)

    # local->world rotation has the local axes as columns; world->local is its transpose.
    R_l2w = torch.stack([x, y, z], dim=-1)              # (..., 3, 3)
    R_w2l = R_l2w.transpose(-1, -2)
    t_w2l = -torch.einsum("...ij,...j->...i", R_w2l, rays_o)

    P = torch.zeros(rays_o.shape[:-1] + (4, 4), device=rays_o.device, dtype=rays_o.dtype)
    P[..., :3, :3] = R_w2l
    P[..., :3, 3] = t_w2l
    P[..., 3, 3] = 1.0

    if degenerate.any():
        eye = torch.eye(4, device=P.device, dtype=P.dtype)
        P[degenerate] = eye
    return P


# ============================================================================
# Cross-step cache for the per-clip inter-modal PE tables
# ============================================================================

def tensor_content_key(t: torch.Tensor) -> tuple:
    """Identity of a tensor's *contents*, for use as a cache key.

    ⚠️ Only sound while the cache holds a **strong reference** to ``t`` (see
    :class:`GeomFnCache`). A live tensor owns its address, so the CUDA caching allocator
    cannot hand that address to anything else: an equal ``data_ptr`` (with the same
    layout/dtype/device) therefore implies the *same storage*, hence the same values.
    Without a strong reference this is a silent-corruption trap — a freed tensor's address
    is immediately recycled, so a stale key would match unrelated data.

    ``_version`` closes the remaining hole: an in-place write through any alias bumps it.
    """
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.storage_offset(),
            t.dtype, str(t.device), t._version)


class GeomFnCache:
    """Reuse the inter-modal PE apply-fns across denoising steps of the same clip.

    The RRE / ray-RoPE tables (per-token SE(3) matrices + their inverses, RoPE cos/sin,
    per-token latent-frame indices) are a function of the clip's *ray geometry* and the token
    grid — both constant across the ~50 denoising steps of a generation, yet rebuilt on every
    step (~190 aten ops + 2 H2D copies per forward). Cache them on the transformer, keyed on
    the grid/params plus :func:`tensor_content_key` of the ray tensors.

    Two properties make this safe:

    * we keep a strong reference to the keyed ray tensors, which pins their addresses and is
      what makes ``data_ptr`` a valid content key (see :func:`tensor_content_key`);
    * callers use it **only under ``no_grad``** (inference). Training rays change every step,
      so the cache would only ever miss there — gating it out keeps the training forward
      byte-identical and keeps cached closures out of any autograd graph.

    A miss rebuilds, so a wrong key can only cost time, never correctness.
    """

    def __init__(self) -> None:
        self._key = None
        self._refs = None
        self._value = None

    def get_or_build(self, key, refs, build):
        """Return the cached value for ``key``, else ``build()`` it. ``refs`` is the tuple of
        tensors ``key`` was derived from; they are held for as long as the entry lives."""
        if self._key is not None and self._key == key:
            return self._value
        # Invalidate BEFORE building: a raising build must not leave a stale entry that a
        # later call would hit.
        self._key = None
        self._value = None
        self._refs = refs
        value = build()
        self._value = value
        self._key = key
        return value


def cached_geom_fns(owner, attr: str, params: tuple, ray_tensors: tuple, build):
    """``build()`` the inter-modal PE apply-fns, reusing the previous result when the clip's
    rays and the grid/params are unchanged. Backs a :class:`GeomFnCache` stashed on ``owner``
    under ``attr`` (the transformer module, mirroring ``_lg_grid_cache``).

    **Inference only**: with grad enabled we build unconditionally, so the training forward is
    byte-identical to the uncached one (training rays change every step -> nothing to reuse).
    ``params`` must cover everything ``build`` closes over besides ``ray_tensors`` (token grid,
    batch, head/geom dims, theta/time scales).
    """
    if torch.is_grad_enabled():
        return build()
    cache = getattr(owner, attr, None)
    if cache is None:
        cache = GeomFnCache()
        setattr(owner, attr, cache)
    key = params + tuple(tensor_content_key(t) for t in ray_tensors)
    return cache.get_or_build(key, ray_tensors, build)


def _rre_dims(head_dim: int, geom_dim: int | None) -> tuple[int, int]:
    """Validate/resolve the (geom_dim, num_freqs) channel split of a head."""
    if geom_dim is None:
        geom_dim = head_dim // 2
    assert geom_dim % 4 == 0, f"geom_dim {geom_dim} must be divisible by 4"
    rope_dim = head_dim - geom_dim
    assert rope_dim % 2 == 0, f"rope_dim {rope_dim} must be even"
    return geom_dim, rope_dim // 2


class _RreTables:
    """The per-branch RRE tables: ray SE(3) matrix ``P`` (+ its transpose/inverse) and the
    temporal-RoPE cos/sin. Depends only on that branch's (rays, tpos) — so in a symmetric
    two-branch cross-attn each branch's tables serve BOTH directions (query side and kv side)
    and need be built only once. See :func:`make_rre_apply_fns_pair`."""

    def __init__(self, rays, tpos, num_freqs, freq_base, freq_scale, up_ref):
        self.P = raymats_from_rays(rays[..., :3], rays[..., 3:6], up_ref=up_ref)  # (B, L, 4, 4)
        self.P_T = self.P.transpose(-1, -2)
        self.P_inv = _invert_se3(self.P)
        self.cos, self.sin = _rope_precompute_coeffs(tpos, num_freqs, freq_base, freq_scale)


def _rre_dir_fns(tab_q: _RreTables, tab_kv: _RreTables, geom_dim: int):
    """(apply_q, apply_kv, apply_o) for ONE direction, from prebuilt per-branch tables."""
    P_q, P_q_T, cos_q, sin_q = tab_q.P, tab_q.P_T, tab_q.cos, tab_q.sin
    P_kv_inv, cos_kv, sin_kv = tab_kv.P_inv, tab_kv.cos, tab_kv.sin

    def apply_q(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P_q_T), _rope_apply(r, cos_q, sin_q, inverse=False)], dim=-1)

    def apply_kv(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P_kv_inv), _rope_apply(r, cos_kv, sin_kv, inverse=False)], dim=-1)

    def apply_o(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P_q), _rope_apply(r, cos_q, sin_q, inverse=True)], dim=-1)

    return apply_q, apply_kv, apply_o


def make_rre_apply_fns(
    rays_q: torch.Tensor,     # (B, Lq, 6) = [o(3), d(3)] in ego-0 frame
    tpos_q: torch.Tensor,     # (B, Lq) latent-frame index
    rays_kv: torch.Tensor,    # (B, Lkv, 6)
    tpos_kv: torch.Tensor,    # (B, Lkv)
    head_dim: int,
    geom_dim: int | None = None,
    freq_base: float = 100.0,
    freq_scale: float = 1.0,
    up_ref: tuple[float, float, float] = WORLD_UP,
):
    """Build the (apply_q, apply_kv, apply_o) RRE transforms for one cross-attn call.

    Geometry channels (``geom_dim``, default head_dim//2, must be divisible by 4) get the
    GTA block-diagonal SE(3) transform; the remaining channels carry a temporal RoPE on the
    latent-frame index. Query uses ``P_T``, key/value use ``P_inv`` (of the kv branch),
    output uses ``P`` (of the query branch) — the GTA structure incl. the output transform.

    For the usual *symmetric* pair of calls (A->B and B->A) prefer
    :func:`make_rre_apply_fns_pair`, which builds each branch's tables once instead of twice.
    """
    geom_dim, num_freqs = _rre_dims(head_dim, geom_dim)
    tab_q = _RreTables(rays_q, tpos_q, num_freqs, freq_base, freq_scale, up_ref)
    tab_kv = _RreTables(rays_kv, tpos_kv, num_freqs, freq_base, freq_scale, up_ref)
    return _rre_dir_fns(tab_q, tab_kv, geom_dim)


def make_rre_self_apply_fns(
    rays: torch.Tensor,       # (B, L, 6) = [o(3), d(3)] in ego-0 frame
    tpos: torch.Tensor,       # (B, L) latent-frame index
    head_dim: int,
    geom_dim: int | None = None,
    freq_base: float = 100.0,
    freq_scale: float = 1.0,
    up_ref: tuple[float, float, float] = WORLD_UP,
):
    """RRE transforms for a SELF-attention (query and key/value are the same token set).

    Returns the same ``(apply_q, apply_kv, apply_o)`` 3-tuple as :func:`make_rre_apply_fns` and is
    bit-identical to ``make_rre_apply_fns(rays, tpos, rays, tpos, ...)``, but builds the ``_RreTables``
    (raymats + SE(3) inverse + temporal RoPE) ONCE instead of twice — the two-argument form has no way
    to know the inputs alias.

    Used by the multi-camera inter-cam self-attention (``ltx_dual_branch_patch``), where the token set
    is the 6 cameras' tokens at one latent frame: the geometry channels carry the per-token ray SE(3)
    in the shared ego-0 frame (which is what distinguishes the views — LTX's native 3D RoPE cannot,
    two cameras' tokens at the same (f,h,w) get the identical native PE), and the temporal channels
    degenerate to the identity when all tokens share a latent frame (Δτ=0 -> the same rotation on Q
    and K cancels in the dot product, leaving plain content matching on those channels — they carry
    appearance matching, NOT nothing).
    """
    geom_dim, num_freqs = _rre_dims(head_dim, geom_dim)
    tab = _RreTables(rays, tpos, num_freqs, freq_base, freq_scale, up_ref)
    return _rre_dir_fns(tab, tab, geom_dim)


def make_rre_apply_fns_pair(
    rays_a: torch.Tensor,     # (B, La, 6) branch A rays
    tpos_a: torch.Tensor,     # (B, La)
    rays_b: torch.Tensor,     # (B, Lb, 6) branch B rays
    tpos_b: torch.Tensor,     # (B, Lb)
    head_dim: int,
    geom_dim: int | None = None,
    freq_base: float = 100.0,
    freq_scale: float = 1.0,
    up_ref: tuple[float, float, float] = WORLD_UP,
):
    """Both directions of a symmetric inter-modal cross-attn, building each branch's tables ONCE.

    Returns ``(fns_a2b, fns_b2a)``, each the (apply_q, apply_kv, apply_o) 3-tuple of
    :func:`make_rre_apply_fns`. Bit-identical to::

        fns_a2b = make_rre_apply_fns(rays_a, tpos_a, rays_b, tpos_b, ...)
        fns_b2a = make_rre_apply_fns(rays_b, tpos_b, rays_a, tpos_a, ...)

    but halves the setup cost: the two separate calls each rebuild ``P_a`` AND ``P_b``
    (raymats + SE(3) inverse) and both RoPE tables, i.e. every table is computed twice per
    forward. Pinned by the equivalence check in :func:`_run_tests`.
    """
    geom_dim, num_freqs = _rre_dims(head_dim, geom_dim)
    tab_a = _RreTables(rays_a, tpos_a, num_freqs, freq_base, freq_scale, up_ref)
    tab_b = _RreTables(rays_b, tpos_b, num_freqs, freq_base, freq_scale, up_ref)
    return _rre_dir_fns(tab_a, tab_b, geom_dim), _rre_dir_fns(tab_b, tab_a, geom_dim)


# ============================================================================
# Native LTX 3D RoPE in the inter-modal cross-attn (RRE ABLATION baseline)
# ============================================================================

def _apply_ltx_rope_bhld(feats: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply LTX's native 3D RoPE to a per-head ``(B, H, L, Dh)`` tensor.

    ``cos``/``sin`` are the ``(B, L, H*Dh)`` ``image_rotary_emb`` returned by
    ``LTXVideoRotaryPosEmbed`` — the *same* tensors LTX self-attention rotates Q/K with. LTX
    builds the rope over the FULL inner dim (``dim = heads*head_dim``) and applies it at
    ``(B, L, inner)`` *before* the head split; here the cross-attn has already split heads, so
    we reshape cos/sin to ``(B, L, H, Dh) -> (B, H, L, Dh)`` and apply the identical interleaved
    rotate-half on the last axis. Bit-identical to diffusers ``apply_rotary_emb`` followed by the
    head-unflatten (``head_dim`` is even, so the ``(2i, 2i+1)`` pairs never cross a head boundary)
    — pinned against the real diffusers function by the layout gate in
    ``ltx_dual_branch_patch.__main__``.
    """
    B, Hn, L, Dh = feats.shape
    cos = cos.view(B, L, Hn, Dh).permute(0, 2, 1, 3)               # (B, Hn, L, Dh), fp32
    sin = sin.view(B, L, Hn, Dh).permute(0, 2, 1, 3)
    x_real, x_imag = feats.unflatten(-1, (-1, 2)).unbind(-1)       # (B, Hn, L, Dh/2)
    x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)     # (B, Hn, L, Dh)
    return (feats.float() * cos + x_rot.float() * sin).to(feats.dtype)


def make_rope_apply_fns(rope_q, rope_kv):
    """Build the (apply_q, apply_k, apply_v, apply_o) NATIVE-LTX-3D-RoPE transforms for one
    inter-modal cross-attn call — the ablation baseline that replaces UCPE RRE.

    Standard rotary: rotate **Q and K only**; **V and the attention output are untouched** (no
    output transform). ``rope_q``/``rope_kv`` are the ``(cos, sin)`` ``image_rotary_emb`` tuples of
    the query branch and the kv branch respectively (each its own self-attention rope, on its own
    token grid) — so an RGB query token is rotated by the RGB grid rope and a LiDAR key token by the
    LiDAR grid rope, exactly as a naive 3D-RoPE cross-attention would. Returns a 4-tuple matching the
    ``InterModalCrossAttention.forward`` signature (RRE returns its single ``apply_kv`` as both K and
    V; this path separates them so V stays un-rotated).
    """
    cos_q, sin_q = rope_q
    cos_kv, sin_kv = rope_kv

    def apply_q(feats: torch.Tensor) -> torch.Tensor:
        return _apply_ltx_rope_bhld(feats, cos_q, sin_q)

    def apply_k(feats: torch.Tensor) -> torch.Tensor:
        return _apply_ltx_rope_bhld(feats, cos_kv, sin_kv)

    def apply_v(feats: torch.Tensor) -> torch.Tensor:
        return feats  # standard RoPE: values are NOT rotated

    def apply_o(feats: torch.Tensor) -> torch.Tensor:
        return feats  # standard RoPE: no output transform

    return apply_q, apply_k, apply_v, apply_o


# ============================================================================
# Plan A — ray-direction RoPE (m=4) in the inter-modal cross-attn
# ============================================================================
#
# A PURE rotary native to LTX whose per-token "position" is the token's ray DIRECTION plus its
# latent frame index, ``c_t = (d_x, d_y, d_z, tau) in R^4`` (m=4 axes, time is one axis of four).
# Rotate Q and K only; V and the attention output are untouched. Unlike RRE this drops the SE(3)
# frame and the value/output transform; unlike the native-3D-RoPE ablation the rotary "position"
# is the ray direction (not the LTX pixel grid). The induced cross-attn bias is a sum of m=4
# relative RoPEs over ``Delta c = c_s - c_t`` (three directional over ``d_s-d_t`` + one temporal
# over ``tau_s-tau_t``), so an RGB pixel-ray and a LiDAR beam pointing the same world direction at
# the same frame attend strongly. Mirrors LTX's interleaved per-axis rotary exactly (see
# transformer_ltx.LTXVideoRotaryPosEmbed.forward): pair k -> axis a=k%m, freq j=k//m, then
# repeat_interleave(2) for the (2i,2i+1) rotate-half pairs.


def _ray_rope_cos_sin(
    d: torch.Tensor,           # (B, L, 3) unit ray directions
    tau: torch.Tensor,         # (B, L) latent frame index
    head_dim: int,
    theta: float = 10000.0,
    time_scale: float = 1.0,
    theta_dir: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token (B, L, head_dim) cos/sin for the Plan-A 4-axis ray-RoPE ``c=(d_x,d_y,d_z,tau)``.

    Bank ``omega_j = base ** linspace(log(1,base), log(base,base), N) * pi/2`` (LTX's log-spaced
    bank), ``N = head_dim // (2*m)`` freqs/axis, ``m=4``. **Two banks — unit-scale on d, frame-count
    on tau:** the 3 direction axes use the raw unit component ``d_a`` (no rescale) at the ``theta_dir``
    bank; the time axis uses the ``theta`` bank with LTX's time scaling+affine
    (``tau_norm = tau*time_scale``, then ``2*tau_norm - 1``). ``time_scale`` =
    ``rope_interpolation_scale[0] * patch_size_t / base_num_frames`` (= ``0.4/fps`` at the LTX
    defaults). cos/sin are the SAME for every head (broadcast at apply time). Computed in fp32, like
    LTX's rope and the other helpers here. Layout (transpose+flatten+repeat_interleave) is
    bit-identical to LTX — pinned vs the real diffusers ``apply_rotary_emb`` by the layout gate in
    ``ltx_dual_branch_patch.__main__``.
    """
    B, L, _ = d.shape
    m = 4
    N = head_dim // (2 * m)
    assert N >= 1, f"head_dim {head_dim} too small for m={m} axes"

    def _bank(base: float) -> torch.Tensor:  # (N,) LTX log-spaced bank
        exps = torch.linspace(
            math.log(1.0, base), math.log(base, base), N, device=d.device, dtype=torch.float32
        )
        return (base ** exps) * (math.pi / 2.0)

    omega_dir = _bank(theta_dir)   # (N,)
    omega_t = _bank(theta)         # (N,)
    banks = torch.stack([omega_dir, omega_dir, omega_dir, omega_t], dim=0)  # (m=4, N): dirs 0..2, time 3

    d = d.float()
    tau_norm = tau.float() * time_scale
    c_time = (2.0 * tau_norm - 1.0)                       # (B, L) — LTX's grid affine on the time axis
    c = torch.cat([d, c_time[..., None]], dim=-1)         # (B, L, 4); directions raw, no rescale

    freqs = c.unsqueeze(-1) * banks                       # (B, L, 4, N)
    freqs = freqs.transpose(-1, -2).flatten(2)            # (B, L, 4N) -> pair k: axis k%4, freq k//4
    cos = freqs.cos().repeat_interleave(2, dim=-1)        # (B, L, 2*4N)
    sin = freqs.sin().repeat_interleave(2, dim=-1)

    pad = head_dim - 2 * m * N
    assert pad >= 0, f"bad pad {pad} for head_dim {head_dim}"
    if pad > 0:  # leftover channels unrotated (cos=1/sin=0), PREPENDED as in LTX (unreachable for 64)
        cos = torch.cat([cos.new_ones(B, L, pad), cos], dim=-1)
        sin = torch.cat([sin.new_zeros(B, L, pad), sin], dim=-1)
    return cos, sin


def _apply_ray_rope_bhld(feats: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the Plan-A ray-RoPE to a per-head ``(B, H, L, Dh)`` tensor; ``cos``/``sin`` are
    ``(B, L, Dh)``, SHARED across heads (broadcast via ``cos[:, None]``). Interleaved rotate-half,
    bit-identical to diffusers ``apply_rotary_emb`` / :func:`_apply_ltx_rope_bhld` on the last axis
    (``Dh`` even -> the ``(2i,2i+1)`` pairs never cross a head boundary)."""
    cos = cos[:, None]                                            # (B, 1, L, Dh) -> broadcast over heads
    sin = sin[:, None]
    x_real, x_imag = feats.unflatten(-1, (-1, 2)).unbind(-1)      # (B, H, L, Dh/2)
    x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)    # (B, H, L, Dh)
    return (feats.float() * cos + x_rot.float() * sin).to(feats.dtype)


def make_ray_rope_apply_fns(
    d_q: torch.Tensor,        # (B, Lq, 3) unit directions, query branch (= rays_q[..., 3:6])
    tau_q: torch.Tensor,      # (B, Lq) latent frame index, query branch
    d_kv: torch.Tensor,       # (B, Lkv, 3) unit directions, kv branch
    tau_kv: torch.Tensor,     # (B, Lkv) latent frame index, kv branch
    head_dim: int,
    theta: float = 10000.0,
    time_scale_q: float = 1.0,
    time_scale_kv: float = 1.0,
    theta_dir: float = 10000.0,
):
    """Build the (apply_q, apply_k, apply_v, apply_o) Plan-A ray-direction-RoPE transforms for one
    inter-modal cross-attn call — a third inter-modal positional encoding alongside UCPE RRE
    (:func:`make_rre_apply_fns`) and the native-3D-RoPE ablation (:func:`make_rope_apply_fns`).

    Pure rotary: rotate **Q and K only** (Q with the query branch's ``(d, tau)``, K with the kv
    branch's), **V and the attention output are IDENTITY** (no V rotation / no output transform).
    Returns a 4-tuple matching :class:`InterModalCrossAttention.forward` (same shape as
    :func:`make_rope_apply_fns`). ``theta_dir`` is the direction-axis bank base (defaults to the
    time ``theta`` = the same LTX bank; kept as a kwarg only so a lower value can be A/B'd later).

    For the usual *symmetric* pair of calls (A->B and B->A) prefer
    :func:`make_ray_rope_apply_fns_pair`, which builds each branch's cos/sin once instead of twice.
    """
    cs_q = _ray_rope_cos_sin(d_q, tau_q, head_dim, theta, time_scale_q, theta_dir)
    cs_kv = _ray_rope_cos_sin(d_kv, tau_kv, head_dim, theta, time_scale_kv, theta_dir)
    return _ray_rope_dir_fns(cs_q, cs_kv)


def _ray_rope_dir_fns(cs_q, cs_kv):
    """(apply_q, apply_k, apply_v, apply_o) for ONE direction, from prebuilt per-branch cos/sin."""
    cos_q, sin_q = cs_q
    cos_kv, sin_kv = cs_kv

    def apply_q(feats: torch.Tensor) -> torch.Tensor:
        return _apply_ray_rope_bhld(feats, cos_q, sin_q)

    def apply_k(feats: torch.Tensor) -> torch.Tensor:
        return _apply_ray_rope_bhld(feats, cos_kv, sin_kv)

    def apply_v(feats: torch.Tensor) -> torch.Tensor:
        return feats  # pure rotary: values are NOT rotated

    def apply_o(feats: torch.Tensor) -> torch.Tensor:
        return feats  # pure rotary: no output transform

    return apply_q, apply_k, apply_v, apply_o


def make_ray_rope_apply_fns_pair(
    d_a: torch.Tensor,        # (B, La, 3) unit directions, branch A
    tau_a: torch.Tensor,      # (B, La) latent frame index, branch A
    d_b: torch.Tensor,        # (B, Lb, 3) unit directions, branch B
    tau_b: torch.Tensor,      # (B, Lb)
    head_dim: int,
    theta: float = 10000.0,
    time_scale_a: float = 1.0,
    time_scale_b: float = 1.0,
    theta_dir: float = 10000.0,
):
    """Both directions of the Plan-A ray-RoPE, building each branch's cos/sin ONCE.

    Returns ``(fns_a2b, fns_b2a)``, each the 4-tuple of :func:`make_ray_rope_apply_fns`.
    Bit-identical to the two symmetric calls (each of which rebuilds BOTH branches' cos/sin);
    pinned by the equivalence check in :func:`_run_tests`.
    """
    cs_a = _ray_rope_cos_sin(d_a, tau_a, head_dim, theta, time_scale_a, theta_dir)
    cs_b = _ray_rope_cos_sin(d_b, tau_b, head_dim, theta, time_scale_b, theta_dir)
    return _ray_rope_dir_fns(cs_a, cs_b), _ray_rope_dir_fns(cs_b, cs_a)


# ============================================================================
# Hybrid RRE + native-LTX-3D-RoPE for an RGB SELF-attention UCPE branch
# ============================================================================

def _apply_ltx_rope_sliced(
    feats_rope: torch.Tensor,  # (B, Hc, L, rope_dim) — only the rope-half channels of a branch head
    cos: torch.Tensor,         # (B, L, Hn*head_dim) image_rotary_emb (full model heads Hn)
    sin: torch.Tensor,
    geom_dim: int,
    head_dim: int,
) -> torch.Tensor:
    """Apply LTX's native 3D RoPE to the ``[geom_dim:head_dim]`` channels of a low-dim branch head.

    Unlike :func:`_apply_ltx_rope_bhld` (which assumes ``feats`` and the rope share the same head
    count and full ``head_dim``), the UCPE branch has FEWER heads (``Hc = Hn // attn_compress``) and
    rotates only the rope half of each head's channels. We therefore reshape the full
    ``(B, L, Hn*head_dim)`` rope to ``(B, L, Hn, head_dim)``, take the first ``Hc`` heads and the
    ``[geom_dim:]`` channels (``geom_dim`` is even -> lands on an interleaved ``(2i,2i+1)`` pair
    boundary, so the rotate-half pairing of the slice matches the global one), then apply the
    identical interleaved rotate-half as the dual-branch helper. LTX builds the same rope for every
    head, so taking the first ``Hc`` is well-defined. Pinned vs the real diffusers ``apply_rotary_emb``
    by the layout gate in ``ltx_ucpe_patch.__main__``.
    """
    B, Hc, L, rope_dim = feats_rope.shape
    Hn = cos.shape[-1] // head_dim
    assert Hc <= Hn, f"branch heads {Hc} exceed model heads {Hn}"
    assert rope_dim == head_dim - geom_dim
    cos = cos.view(B, L, Hn, head_dim)[:, :, :Hc, geom_dim:].permute(0, 2, 1, 3)  # (B, Hc, L, rope_dim)
    sin = sin.view(B, L, Hn, head_dim)[:, :, :Hc, geom_dim:].permute(0, 2, 1, 3)
    x_real, x_imag = feats_rope.unflatten(-1, (-1, 2)).unbind(-1)                 # (B, Hc, L, rope_dim/2)
    x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(-2)                    # (B, Hc, L, rope_dim)
    return (feats_rope.float() * cos + x_rot.float() * sin).to(feats_rope.dtype)


def make_rre_ltxrope_apply_fns(
    rays: torch.Tensor,                  # (B, L, 6) = [o(3), d(3)] in ego-0 frame (self-attn: same for Q/K/V)
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor],  # (cos, sin), each (B, L, Hn*head_dim)
    heads_c: int,                        # branch head count (Hn // attn_compress)
    head_dim: int,
    geom_dim: int | None = None,
    up_ref: tuple[float, float, float] = WORLD_UP,
):
    """Build the (apply_q, apply_k, apply_v, apply_o) transforms for a UCPE RGB **self**-attention
    branch: half RRE geometry (GTA), half **native LTX 3D RoPE**.

    Divergence from :func:`make_rre_apply_fns` (the dual-branch cross-attn): the rope half here is
    LTX's own ``image_rotary_emb`` (faithful spatio-temporal position), NOT a temporal-only RoPE on
    the frame index. Consequence — 4 distinct transforms (``apply_k != apply_v``):

      * geometry half ``[0:geom_dim]``: full GTA — ``Pᵀ`` on Q, ``P⁻¹`` on K **and** V, ``P`` on the
        output (P built once from ``rays``; self-attn => same rays for Q/K/V).
      * rope half ``[geom_dim:head_dim]``: native LTX 3D RoPE on Q and K only; V and the output are
        left untouched on that half (textbook rotary needs no V-rotation / output transform).
    """
    if geom_dim is None:
        geom_dim = head_dim // 2
    assert geom_dim % 4 == 0, f"geom_dim {geom_dim} must be divisible by 4 (GTA groups geom channels into 4-vectors)"
    rope_dim = head_dim - geom_dim
    assert rope_dim % 2 == 0, f"rope_dim {rope_dim} must be even"
    cos, sin = image_rotary_emb

    P = raymats_from_rays(rays[..., :3], rays[..., 3:6], up_ref=up_ref)  # (B, L, 4, 4)
    P_T = P.transpose(-1, -2)
    P_inv = _invert_se3(P)

    def apply_q(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P_T), _apply_ltx_rope_sliced(r, cos, sin, geom_dim, head_dim)], dim=-1)

    def apply_k(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P_inv), _apply_ltx_rope_sliced(r, cos, sin, geom_dim, head_dim)], dim=-1)

    def apply_v(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P_inv), r], dim=-1)  # V: rope half untouched

    def apply_o(feats: torch.Tensor) -> torch.Tensor:
        g, r = feats[..., :geom_dim], feats[..., geom_dim:]
        return torch.cat([_apply_projmat(g, P), r], dim=-1)  # output: rope half untouched

    return apply_q, apply_k, apply_v, apply_o


# ============================================================================
# Shared latent-token -> (real-frame, pixel) convention (used by BOTH branches)
# ============================================================================

def latent_t_to_frame(t_lat: int, num_frames_real: int, num_frames_lat: int) -> int:
    """Map a latent-frame index to a representative real-frame index.

    LTX compresses time ``x8`` with a leading singleton: real-frame 0 is its own latent
    frame 0, and each subsequent latent frame ``k>=1`` aggregates the 8-frame block
    ``[1+(k-1)*8 .. 1+k*8-1]``; we take that block's temporal middle. **Both** ``rgb_token_rays``
    and ``lidar_token_rays`` use this so the two branches' latent frames coincide in time.
    """
    if t_lat == 0:
        return 0
    block = (num_frames_real - 1) // (num_frames_lat - 1) if num_frames_lat > 1 else 1
    start = 1 + (t_lat - 1) * block
    mid = start + (block - 1) // 2
    return min(mid, num_frames_real - 1)


def latent_frame_index(num_frames_lat: int, height_lat: int, width_lat: int) -> torch.Tensor:
    """(L,) latent-frame index per token, matching LTX's (t, h, w) flatten order."""
    t = torch.arange(num_frames_lat).view(num_frames_lat, 1, 1)
    t = t.expand(num_frames_lat, height_lat, width_lat).reshape(-1)
    return t.float()


# ============================================================================
# Per-token ray builders at the LATENT grid, in the per-clip ego-0 frame
# ============================================================================

def rgb_token_rays(
    entry_cam: dict,
    num_frames_lat: int,
    height_lat: int,
    width_lat: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-token camera rays for the RGB branch -> (L, 6) = [o, d] in ego-0 frame.

    Rays are built directly at the latent grid (intrinsics scaled to (H_lat, W_lat); the
    +0.5 pixel-centre lands at each latent cell's spatial middle), with the per-latent-frame
    camera pose chosen via :func:`latent_t_to_frame`. Token order = LTX (t, h, w) flatten.
    """
    K_native = torch.as_tensor(entry_cam["cam_intrinsics"], dtype=dtype)
    src_h, src_w = entry_cam["src_hw"]
    K_scaled = scale_intrinsics(K_native, (src_h, src_w), (height_lat, width_lat))
    fx, fy, cx, cy = k3x3_to_fxfycxcy(K_scaled).tolist()

    T_ego_cam = torch.as_tensor(entry_cam["T_ego_cam"], dtype=dtype)
    T_ego0_ego = torch.as_tensor(entry_cam["T_ego0_ego"], dtype=dtype)  # (T_real, 4, 4)
    num_frames_real = T_ego0_ego.shape[0]
    c2w_all = build_c2w(T_ego0_ego, T_ego_cam)  # (T_real, 4, 4)

    # latent-cell-centre pixel grid (h, w) flattened in row-major (h then w) order.
    j, i = torch.meshgrid(
        torch.arange(height_lat, dtype=dtype),
        torch.arange(width_lat, dtype=dtype),
        indexing="ij",
    )
    i = i.reshape(-1) + 0.5
    j = j.reshape(-1) + 0.5
    xs = (i - cx) / fx
    ys = (j - cy) / fy
    zs = torch.ones_like(xs)
    d_cam = torch.stack([xs, ys, zs], dim=-1)              # (H*W, 3)
    d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True)

    # All latent frames in ONE batched rotation (the per-frame loop was T matmul launches for
    # what is a single (T,3,3) x (H*W,3) contraction). Same values, same (t, h, w) token order.
    frames = torch.as_tensor(
        [latent_t_to_frame(t, num_frames_real, num_frames_lat) for t in range(num_frames_lat)],
        dtype=torch.long,
    )
    c2w_sel = c2w_all[frames]                              # (T_lat, 4, 4)
    d_world = torch.einsum("lij,nj->lni", c2w_sel[:, :3, :3], d_cam)   # (T_lat, H*W, 3)
    o_world = c2w_sel[:, :3, 3].unsqueeze(1).expand_as(d_world)
    rays = torch.cat([o_world, d_world], dim=-1).reshape(-1, 6)  # (T*H*W, 6), (t,h,w) order
    return rays.contiguous()


def lidar_token_rays(
    entry_lidar: dict,
    elev_of_row: np.ndarray,
    num_frames_lat: int,
    height_lat: int,
    width_lat: int,
    height_native: int = 32,
    height_up: int = 256,
    width_full: int = 1024,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-token LiDAR beam rays for the LiDAR branch -> (L, 6) = [o, d] in ego-0 frame.

    Beam directions are reconstructed in the sensor frame from the frozen ring-elevation
    LUT + bin-centre azimuth at each latent cell's spatial middle, then mapped to ego-0 via
    the per-clip ``T_ego_lidar`` and per-frame ``T_ego0_ego`` (both NEW fields in the lidar
    JSON), using the SAME :func:`latent_t_to_frame` as the RGB builder. Token order matches
    LTX (t, h, w) flatten.
    """
    from .range_image import RangeImageConfig, azimuth_of_col

    cfg = RangeImageConfig(H_native=height_native, H_up=height_up, W=width_full)
    elev_of_row = np.asarray(elev_of_row)

    # latent cell -> spatial-middle (up-row, col); up-row -> native beam via the x8 stride.
    up_stride = height_up // height_lat            # up-rows per latent row
    col_stride = width_full // width_lat           # azimuth cols per latent col
    native_stride = height_up // height_native     # 8

    rows_lat = torch.arange(height_lat)
    cols_lat = torch.arange(width_lat)
    up_row_mid = rows_lat * up_stride + up_stride // 2
    beam = (up_row_mid // native_stride).clamp(max=height_native - 1).numpy()
    col_mid = (cols_lat * col_stride + col_stride // 2).numpy()

    el = torch.as_tensor(elev_of_row[beam], dtype=dtype)              # (H_lat,)
    az = torch.as_tensor(azimuth_of_col(col_mid, cfg), dtype=dtype)   # (W_lat,)
    el_g, az_g = torch.meshgrid(el, az, indexing="ij")               # (H_lat, W_lat)
    cos_el = torch.cos(el_g)
    d_sensor = torch.stack(
        [cos_el * torch.cos(az_g), cos_el * torch.sin(az_g), torch.sin(el_g)], dim=-1
    ).reshape(-1, 3)                                                  # (H*W, 3), unit by construction

    T_ego_lidar = torch.as_tensor(entry_lidar["T_ego_lidar"], dtype=dtype)     # (4, 4)
    T_ego0_ego = torch.as_tensor(entry_lidar["T_ego0_ego"], dtype=dtype)       # (T_real, 4, 4)
    num_frames_real = T_ego0_ego.shape[0]
    R_el = T_ego_lidar[:3, :3]
    o_el = T_ego_lidar[:3, 3]
    d_ego = d_sensor @ R_el.T                                         # (H*W, 3) in ego frame

    # Batched over latent frames, like the RGB builder above (one contraction, not T launches).
    frames = torch.as_tensor(
        [latent_t_to_frame(t, num_frames_real, num_frames_lat) for t in range(num_frames_lat)],
        dtype=torch.long,
    )
    T0 = T_ego0_ego[frames]                                           # (T_lat, 4, 4) ego_0 <- ego(t)
    R0 = T0[:, :3, :3]
    d_world = torch.einsum("lij,nj->lni", R0, d_ego)                  # (T_lat, H*W, 3)
    o_world = (torch.einsum("lij,j->li", R0, o_el) + T0[:, :3, 3]).unsqueeze(1).expand_as(d_world)
    rays = torch.cat([o_world, d_world], dim=-1).reshape(-1, 6)       # (T*H*W, 6)
    return rays.contiguous()


# ============================================================================
# CPU self-tests
# ============================================================================

def _run_tests() -> None:
    torch.manual_seed(0)
    B, Hn, head_dim = 2, 4, 64
    Lq, Lkv = 30, 24

    # --- GTA invariant #1: when ALL tokens share ONE ray and ONE position, the relative
    # pose P_i P_j^-1 is identity for every (i,j), so RRE attention collapses to plain
    # attention. (Distinct rays deliberately do NOT reduce to plain — that relative-pose
    # dependence is the whole point of GTA.)
    one_ray = torch.randn(B, 1, 6); one_ray[..., 3:6] = F.normalize(one_ray[..., 3:6], dim=-1)
    rays = one_ray.expand(B, Lq, 6).contiguous()
    tpos = torch.full((B, Lq), 3.0)
    q = torch.randn(B, Hn, Lq, head_dim)
    k = torch.randn(B, Hn, Lq, head_dim)
    v = torch.randn(B, Hn, Lq, head_dim)
    aq, akv, ao = make_rre_apply_fns(rays, tpos, rays, tpos, head_dim)
    out_rre = ao(F.scaled_dot_product_attention(aq(q), akv(k), akv(v)))
    out_plain = F.scaled_dot_product_attention(q, k, v)
    d1 = (out_rre - out_plain).abs().max().item()
    assert d1 < 1e-4, f"shared-ray RRE != plain attention (max diff {d1:.2e})"
    print(f"shared-ray == plain     : OK (max diff {d1:.2e}) [validates projmat + RoPE + output transform compose to identity]")

    # --- GTA invariant #2: the FULL attention output (through SDPA AND the output transform)
    # is invariant under a global yaw(about world-up)+translation applied to ALL rays of both
    # branches. This is exactly the equivariance a FIXED world-up reference grants (driving:
    # yaw + translation, consistent gravity up) and it exercises apply_q / apply_kv / apply_o.
    rays_q = torch.randn(B, Lq, 6); rays_q[..., 3:6] = F.normalize(rays_q[..., 3:6], dim=-1)
    rays_k = torch.randn(B, Lkv, 6); rays_k[..., 3:6] = F.normalize(rays_k[..., 3:6], dim=-1)
    tq = torch.randint(0, 8, (B, Lq)).float()
    tk = torch.randint(0, 8, (B, Lkv)).float()
    qf = torch.randn(B, Hn, Lq, head_dim)
    kf = torch.randn(B, Hn, Lkv, head_dim)
    vf = torch.randn(B, Hn, Lkv, head_dim)

    def attend(rq, rk):
        a_q, a_kv, a_o = make_rre_apply_fns(rq, tq, rk, tk, head_dim)
        return a_o(F.scaled_dot_product_attention(a_q(qf), a_kv(kf), a_kv(vf)))

    out0 = attend(rays_q, rays_k)
    ang = 0.7
    Rg = torch.tensor([[math.cos(ang), -math.sin(ang), 0.0],
                       [math.sin(ang), math.cos(ang), 0.0],
                       [0.0, 0.0, 1.0]])  # yaw about world-up (z); preserves the up reference
    tg = torch.tensor([1.3, -2.1, 0.4])

    def transform(rays):
        o, d = rays[..., :3], rays[..., 3:6]
        return torch.cat([o @ Rg.T + tg, d @ Rg.T], dim=-1)

    out1 = attend(transform(rays_q), transform(rays_k))
    d2 = (out0 - out1).abs().max().item()
    assert d2 < 1e-3, f"GTA output not yaw+translation equivariant (max diff {d2:.2e})"
    print(f"global yaw+trans invar. : OK (max output diff {d2:.2e}) [validates the GTA output transform]")

    # --- GeomFnCache: a hit must reuse, a content change must NOT be served stale.
    # (the pair-builder == single-call equivalence is pinned separately, further down)
    cache = GeomFnCache()
    calls = []

    def build_for(rays):
        calls.append(rays)
        return make_rre_apply_fns(rays, tq, rays, tq, head_dim)

    def cached(rays):
        return cache.get_or_build((head_dim,) + tensor_content_key(rays), (rays,), lambda: build_for(rays))

    r0 = rays_q.clone()
    f_a, f_b = cached(r0), cached(r0)          # same tensor object -> hit
    assert len(calls) == 1, f"cache missed on an unchanged tensor ({len(calls)} builds)"
    assert f_a is f_b, "cache hit returned a different object"
    r1 = rays_q.clone() + 0.5                  # different contents -> must rebuild
    f_c = cached(r1)
    assert len(calls) == 2, "cache did not rebuild for different rays"
    d3 = (f_c[0](qf) - make_rre_apply_fns(r1, tq, r1, tq, head_dim)[0](qf)).abs().max().item()
    assert d3 == 0.0, f"cache served a stale table after the rays changed (max diff {d3:.2e})"
    r1.add_(0.25)                              # in-place write through the cached tensor -> _version
    f_d = cached(r1)
    assert len(calls) == 3, "cache ignored an in-place mutation of the keyed tensor"
    d4 = (f_d[0](qf) - make_rre_apply_fns(r1, tq, r1, tq, head_dim)[0](qf)).abs().max().item()
    assert d4 == 0.0, f"cache stale after an in-place ray mutation (max diff {d4:.2e})"
    print("GeomFnCache             : OK (hit reuses; new contents + in-place writes rebuild)")

    # --- pair builder == two symmetric single calls, BIT-identical. The pair builds each branch's
    # tables (raymats + SE(3) inverse + RoPE cos/sin) ONCE and wires them into both directions;
    # the two single calls each rebuild BOTH branches' tables (every table computed 2x/forward).
    # This is the gate for that optimisation -> torch.equal, not allclose.
    f_q2k, f_k2q = make_rre_apply_fns_pair(rays_q, tq, rays_k, tk, head_dim)
    for fns_pair, fns_single, feats in (
        (f_q2k, make_rre_apply_fns(rays_q, tq, rays_k, tk, head_dim), (qf, kf, qf)),
        (f_k2q, make_rre_apply_fns(rays_k, tk, rays_q, tq, head_dim), (kf, qf, kf)),
    ):
        for name, fp, fs, x in zip(("apply_q", "apply_kv", "apply_o"), fns_pair, fns_single, feats):
            assert torch.equal(fp(x), fs(x)), f"RRE pair builder != single call ({name})"
    _d_a = F.normalize(torch.randn(B, Lq, 3), dim=-1)
    _d_b = F.normalize(torch.randn(B, Lkv, 3), dim=-1)
    p_a2b, p_b2a = make_ray_rope_apply_fns_pair(
        _d_a, tq, _d_b, tk, head_dim, time_scale_a=0.3, time_scale_b=0.7)
    s_a2b = make_ray_rope_apply_fns(_d_a, tq, _d_b, tk, head_dim, time_scale_q=0.3, time_scale_kv=0.7)
    s_b2a = make_ray_rope_apply_fns(_d_b, tk, _d_a, tq, head_dim, time_scale_q=0.7, time_scale_kv=0.3)
    for fns_pair, fns_single, feats in ((p_a2b, s_a2b, (qf, kf, kf, qf)), (p_b2a, s_b2a, (kf, qf, qf, kf))):
        for name, fp, fs, x in zip(("apply_q", "apply_k", "apply_v", "apply_o"), fns_pair, fns_single, feats):
            assert torch.equal(fp(x), fs(x)), f"ray-RoPE pair builder != single call ({name})"
    print("pair builders == singles: OK (bit-identical, RRE + ray-RoPE; tables built once, not twice)")

    # --- self builder == the aliased two-argument call, BIT-identical (one _RreTables, not two).
    f_self = make_rre_self_apply_fns(rays_q, tq, head_dim)
    f_self_ref = make_rre_apply_fns(rays_q, tq, rays_q, tq, head_dim)
    for name, fp, fs in zip(("apply_q", "apply_kv", "apply_o"), f_self, f_self_ref):
        assert torch.equal(fp(qf), fs(qf)), f"RRE self builder != aliased single call ({name})"
    # At Δτ=0 (every token on the same latent frame — the inter-cam self-attn case) the temporal
    # channels apply the SAME rotation to Q and K, which cancels in the dot product: those channels
    # fall back to plain content matching. Pin that (it is the reason geom_dim stays at head_dim//2).
    t0 = torch.zeros(B, Lq)
    aq0, akv0, _ = make_rre_self_apply_fns(rays_q, t0, head_dim)
    gd0, _ = _rre_dims(head_dim, None)
    logits_rre = torch.einsum("bhid,bhjd->bhij", aq0(qf)[..., gd0:], akv0(kf_q := qf.clone())[..., gd0:])
    logits_raw = torch.einsum("bhid,bhjd->bhij", qf[..., gd0:], kf_q[..., gd0:])
    d_tau0 = (logits_rre - logits_raw).abs().max().item()
    assert d_tau0 < 1e-4, f"temporal RRE channels do not cancel at dtau=0 (max|d|={d_tau0:.2e})"
    print(f"RRE self builder        : OK (== aliased single; dtau=0 rope half == plain q.k, {d_tau0:.1e})")

    # --- degenerate basis (d || up) falls back to identity, no NaN.
    rays_deg = torch.zeros(1, 2, 6)
    rays_deg[..., 5] = 1.0  # d = +z = up
    P = raymats_from_rays(rays_deg[..., :3], rays_deg[..., 3:6])
    assert torch.isfinite(P).all(), "NaN in degenerate raymat"
    assert torch.allclose(P[0, 0], torch.eye(4), atol=1e-5), "degenerate raymat not identity"
    print("degenerate-basis guard  : OK (d||up -> identity, finite)")

    # --- shared latent_t_to_frame: same mapping used by both builders.
    maps = [latent_t_to_frame(t, 57, 8) for t in range(8)]
    assert maps[0] == 0, "latent 0 must map to real frame 0"
    assert all(0 <= m < 57 for m in maps) and maps == sorted(maps), f"bad frame map {maps}"
    print(f"latent_t_to_frame       : OK {maps}")

    # --- frame-mapping consistency between the two builders (same t->frame).
    entry_cam = _synthetic_cam_entry()
    entry_lidar = _synthetic_lidar_entry(entry_cam)
    elev = np.deg2rad(np.linspace(-30.0, 10.0, 32))
    rgb = rgb_token_rays(entry_cam, 8, 4, 6, dtype=torch.float64)
    lid = lidar_token_rays(entry_lidar, elev, 8, 4, 8, dtype=torch.float64)
    assert rgb.shape == (8 * 4 * 6, 6) and lid.shape == (8 * 4 * 8, 6)
    # per-latent-frame the RGB camera origin and LiDAR sensor origin must share the SAME
    # ego-0 pose timestamp => their per-frame origin DIFFERENCE equals T_ego0_ego(f) applied
    # to the constant mount offset; here we just assert both builders advance frames in lockstep
    # by checking the origin changes at the same latent-frame boundaries.
    rgb_o = rgb.reshape(8, 4 * 6, 6)[:, 0, :3]
    lid_o = lid.reshape(8, 4 * 8, 6)[:, 0, :3]
    rgb_moves = (rgb_o[1:] - rgb_o[:-1]).norm(dim=-1) > 1e-9
    lid_moves = (lid_o[1:] - lid_o[:-1]).norm(dim=-1) > 1e-9
    assert torch.equal(rgb_moves, lid_moves), "RGB/LiDAR latent-frame mappings disagree"
    print("two-builder frame sync  : OK (identical latent->real-frame schedule)")

    # RGB centre ray at frame 0 ~ +x_ego (forward), as in raxel.py.
    centre = rgb.reshape(8, 4, 6, 6)[0, 4 // 2, 6 // 2]
    d0 = centre[3:6] / centre[3:6].norm()
    cosang = float(torch.dot(d0, torch.tensor([1.0, 0.0, 0.0], dtype=d0.dtype)).clamp(-1, 1))
    assert math.acos(cosang) < 0.2, f"RGB centre ray not ~+x_ego ({math.degrees(math.acos(cosang)):.1f} deg)"
    print(f"RGB centre ray vs +x    : OK ({math.degrees(math.acos(cosang)):.2f} deg)")

    # LiDAR directions are unit norm.
    dn = lid[:, 3:6].norm(dim=-1)
    assert torch.allclose(dn, torch.ones_like(dn), atol=1e-5), "LiDAR dirs not unit"
    print("LiDAR dirs unit-norm    : OK")

    # --- native-RoPE cross-attn closures (RRE ablation). Diffusers-free, so it can only check the
    # CONTRACT (V/output identity; cos=1/sin=0 is a no-op), NOT the head-major layout — a synthetic
    # local reference would just re-assume the layout (tautological). The AUTHORITATIVE layout gate
    # (vs the real diffusers apply_rotary_emb) lives in ltx_dual_branch_patch.__main__.
    Hn2, Dh2, Lq2, Lkv2 = 3, 8, 7, 5
    cos_q = torch.randn(B, Lq2, Hn2 * Dh2); sin_q = torch.randn(B, Lq2, Hn2 * Dh2)
    cos_kv = torch.randn(B, Lkv2, Hn2 * Dh2); sin_kv = torch.randn(B, Lkv2, Hn2 * Dh2)
    aq, ak, av, ao = make_rope_apply_fns((cos_q, sin_q), (cos_kv, sin_kv))
    qf2 = torch.randn(B, Hn2, Lq2, Dh2)
    vf2 = torch.randn(B, Hn2, Lkv2, Dh2)
    assert torch.equal(av(vf2), vf2) and torch.equal(ao(qf2), qf2), "rope apply_v/apply_o must be identity"
    aq1, _, _, _ = make_rope_apply_fns(
        (torch.ones(B, Lq2, Hn2 * Dh2), torch.zeros(B, Lq2, Hn2 * Dh2)), (cos_kv, sin_kv))
    assert torch.allclose(aq1(qf2), qf2, atol=1e-6), "rope no-op (cos=1,sin=0) failed"
    print("native-RoPE closures    : OK (V/output identity; cos=1/sin=0 no-op)")

    # --- hybrid RRE + native-LTX-rope self-attn builder (the UCPE branch path). Diffusers-free,
    # so it checks the CONTRACT: (a) rope half of V/output is identity; (b) with a rope no-op
    # (cos=1/sin=0) AND a single shared ray, the full attention collapses to plain (geom half
    # equivariant identity + rope half no-op). The head-major LAYOUT gate vs the real diffusers
    # apply_rotary_emb lives in ltx_ucpe_patch.__main__.
    Hc, head_dim_h, Lh = 2, 8, 12
    Hn_full = 4  # model heads; branch heads Hc=2
    gd_h = head_dim_h // 2  # 4 (div by 4)
    rays_h = torch.randn(B, 1, 6); rays_h[..., 3:6] = F.normalize(rays_h[..., 3:6], dim=-1)
    rays_h = rays_h.expand(B, Lh, 6).contiguous()
    cos1 = torch.ones(B, Lh, Hn_full * head_dim_h); sin0 = torch.zeros(B, Lh, Hn_full * head_dim_h)
    aqh, akh, avh, aoh = make_rre_ltxrope_apply_fns(
        rays_h, (cos1, sin0), heads_c=Hc, head_dim=head_dim_h, geom_dim=gd_h)
    qh = torch.randn(B, Hc, Lh, head_dim_h)
    kh = torch.randn(B, Hc, Lh, head_dim_h)
    vh = torch.randn(B, Hc, Lh, head_dim_h)
    # (a) rope half untouched by V / output transforms
    assert torch.equal(avh(vh)[..., gd_h:], vh[..., gd_h:]), "hybrid apply_v must leave rope half untouched"
    assert torch.equal(aoh(qh)[..., gd_h:], qh[..., gd_h:]), "hybrid apply_o must leave rope half untouched"
    # (b) shared ray + rope no-op => plain attention
    out_h = aoh(F.scaled_dot_product_attention(aqh(qh), akh(kh), avh(vh)))
    out_h_plain = F.scaled_dot_product_attention(qh, kh, vh)
    dh = (out_h - out_h_plain).abs().max().item()
    assert dh < 1e-4, f"hybrid shared-ray + rope-noop != plain (max diff {dh:.2e})"
    print(f"hybrid RRE+LTXrope      : OK (shared-ray+rope-noop==plain {dh:.2e}; V/out rope-half identity)")

    # --- Plan-A ray-direction RoPE (m=4) closures. Diffusers-free, so it checks the CONTRACT:
    # (a) V/output identity; (b) head_dim=64 => N=8, no pad, cos/sin (B,L,64); (c) cos=1/sin=0 no-op;
    # (d) shared c (same dir + same frame for ALL tokens, BOTH grids) => Delta c=0 => plain attention;
    # (e) relative-only in tau (a global frame shift on BOTH grids leaves the Q.K^T logits invariant).
    # The AUTHORITATIVE layout (vs diffusers apply_rotary_emb) + angle-vs-LTX gates live in
    # ltx_dual_branch_patch.__main__.
    hd_r = 64
    ts = 0.4 / 12.0  # = rope_interpolation_scale[0]*patch_size_t/base_num_frames at fps=12
    d_q = F.normalize(torch.randn(B, Lq, 3), dim=-1)
    d_k = F.normalize(torch.randn(B, Lkv, 3), dim=-1)
    tq_r = torch.randint(0, 8, (B, Lq)).float()
    tk_r = torch.randint(0, 8, (B, Lkv)).float()
    qf_r = torch.randn(B, Hn, Lq, hd_r)
    kf_r = torch.randn(B, Hn, Lkv, hd_r)
    vf_r = torch.randn(B, Hn, Lkv, hd_r)

    # (a) V / output identity
    aq, ak, av, ao = make_ray_rope_apply_fns(d_q, tq_r, d_k, tk_r, hd_r, time_scale_q=ts, time_scale_kv=ts)
    assert torch.equal(av(vf_r), vf_r) and torch.equal(ao(qf_r), qf_r), "ray-rope apply_v/apply_o must be identity"

    # (b) shape / no pad at head_dim=64 (N=8, 2*4*8=64)
    cos_r, sin_r = _ray_rope_cos_sin(d_q, tq_r, hd_r, time_scale=ts)
    assert cos_r.shape == (B, Lq, hd_r) and sin_r.shape == (B, Lq, hd_r), f"ray-rope cos/sin shape {cos_r.shape}"

    # (c) cos=1/sin=0 no-op
    assert torch.allclose(
        _apply_ray_rope_bhld(qf_r, torch.ones(B, Lq, hd_r), torch.zeros(B, Lq, hd_r)), qf_r, atol=1e-6
    ), "ray-rope cos=1/sin=0 no-op failed"

    # (d) shared c (one dir, one frame, both grids) => plain attention
    one_d = F.normalize(torch.randn(B, 1, 3), dim=-1)
    ds = one_d.expand(B, Lq, 3).contiguous()
    tss = torch.full((B, Lq), 3.0)
    qf2 = torch.randn(B, Hn, Lq, hd_r)
    kf2 = torch.randn(B, Hn, Lq, hd_r)
    vf2 = torch.randn(B, Hn, Lq, hd_r)
    aq, ak, av, ao = make_ray_rope_apply_fns(ds, tss, ds, tss, hd_r, time_scale_q=ts, time_scale_kv=ts)
    out_ray = ao(F.scaled_dot_product_attention(aq(qf2), ak(kf2), av(vf2)))
    out_plain = F.scaled_dot_product_attention(qf2, kf2, vf2)
    dshared = (out_ray - out_plain).abs().max().item()
    assert dshared < 1e-4, f"shared-c ray-rope != plain attention (max diff {dshared:.2e})"

    # (e) relative-only in tau: a global frame shift on BOTH grids leaves the logits invariant.
    # Use a modest theta here so fp32 sin/cos stay precise (default theta=10000 maps the unit-range
    # coordinates to angles ~1.5e4 rad where fp32 granularity ~2e-3; the relative ALGEBRA is
    # theta-independent, so theta=100 makes a clean numerical check).
    def _logits(dq, tq2, dk, tk2):
        a_q, a_k, _, _ = make_ray_rope_apply_fns(
            dq, tq2, dk, tk2, hd_r, theta=100.0, theta_dir=100.0, time_scale_q=ts, time_scale_kv=ts)
        return a_q(qf_r) @ a_k(kf_r).transpose(-1, -2)
    l0 = _logits(d_q, tq_r, d_k, tk_r)
    l1 = _logits(d_q, tq_r + 5.0, d_k, tk_r + 5.0)
    drel = (l0 - l1).abs().max().item()
    assert drel < 1e-3, f"ray-rope not tau-relative (max logit diff {drel:.2e})"
    print(f"ray-direction RoPE (m=4): OK (shared-c==plain {dshared:.2e}; tau-relative {drel:.2e}; V/out identity)")

    print("\nall checks passed.")


def _synthetic_cam_entry() -> dict:
    import numpy as _np
    T = 57
    K = [[500.0, 0.0, 384.0], [0.0, 500.0, 224.0], [0.0, 0.0, 1.0]]
    T_ego_cam = _np.eye(4); T_ego_cam[:3, 3] = [1.7, 0.0, 1.5]  # forward+up mount
    # camera looks +x_ego: map cam z(forward)->ego x, cam x(right)->ego -y, cam y(down)->ego -z.
    T_ego_cam[:3, :3] = _np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    poses = []
    for t in range(T):
        P = _np.eye(4); P[0, 3] = 0.5 * t  # ego drives +x; ego_0<-ego(t) ... use forward motion
        poses.append(P.tolist())
    return {"cam_intrinsics": K, "src_hw": [448, 768], "T_ego_cam": T_ego_cam.tolist(),
            "T_ego0_ego": poses, "num_frames": T}


def _synthetic_lidar_entry(entry_cam: dict) -> dict:
    import numpy as _np
    T_ego_lidar = _np.eye(4); T_ego_lidar[:3, 3] = [0.9, 0.0, 1.8]  # lidar mount
    return {"T_ego_lidar": T_ego_lidar.tolist(), "T_ego0_ego": entry_cam["T_ego0_ego"],
            "num_frames": entry_cam["num_frames"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, default=None, help="optional cam JSON to sanity-check a real entry")
    p.add_argument("--entry", type=int, default=0)
    args = p.parse_args()
    if args.json is not None:
        with open(args.json) as f:
            entries = json.load(f)
        rays = rgb_token_rays(entries[args.entry], 8, 14, 24)
        print(f"rgb_token_rays real entry: {tuple(rays.shape)}, finite={bool(torch.isfinite(rays).all())}")
        return
    _run_tests()


if __name__ == "__main__":
    main()
