"""Dual-branch RGB + LiDAR joint-generation patch for the LTX diffusion transformer.

Rays-as-Pixels-style **two-branch** model: two independent LTX DiTs (one RGB branch, one
LiDAR range-image branch), each a frozen pretrained LTX-2B copy with its own LoRA adapter,
coupled block-by-block by a NEW inter-modal cross-attention. Per branch, each block runs:

    self-attn  ->  inter-modal cross-attn  ->  text cross-attn  ->  FFN

distinct from vanilla LTX only by the inserted inter-modal cross-attn (full matrices, output
projection zero-init -> warm-starts at independent-LTX behaviour). The two generated streams
are RGB video latents and LiDAR range-image latents (both via the same frozen LTX VAE). Text +
first-frame i2v condition both branches; **raxels (trajectory) condition the RGB branch only**,
reused via the existing ``ada``-mode injection (``ltx_raxel_patch``).

Positional encoding in the inter-modal cross-attn = **UCPE Relative Ray Encoding** (see
``ray_encoding.py``): a slice of each head's channels encodes the token's ray ``(o, d)`` in the
shared per-clip ego-0 frame (GTA block-diagonal SE(3), incl. the output transform), the rest
carry a temporal RoPE. The query branch's rays drive Q + the output transform; the kv branch's
rays drive K/V.

Implementation: the LiDAR branch is attached as ``transformer.lidar_branch`` (a deepcopy of the
loaded LTX), so a single ``add_adapter`` injects LoRA into BOTH branches' attention modules and
the inter-modal cross-attn is excluded by name (``.*inter_cross_attn.*``). The lidar branch's
base weights are never trained (== pretrained) so only LoRA + the inter-modal modules need
checkpointing (see ``save_dual_branch_modules``).

Warm-start invariant (step 0): with the inter-modal ``to_out`` zero-init and the raxel ``ada``
projection zero-init, the dual forward equals TWO independent vanilla-LTX forwards — RGB on the
RGB latents at s_rgb, LiDAR on the range-image latents at s_lidar.

Coexistence: monkey-patches ``transformer.forward`` (mutually exclusive with the other
forward-replacing patches); the iREPA hook stacks cleanly.
"""

from __future__ import annotations

import copy
import gc
import os
import math
import re
import types
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.normalization import RMSNorm
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers

from .camera_sectors import RING_CAMERAS, camera_sector_column_mask
from .ltx_raxel_patch import RaxelAdaProj, SharedRaxelSwiGLU
from .ray_encoding import (
    cached_geom_fns,
    latent_frame_index,
    make_ray_rope_apply_fns_pair,
    make_rope_apply_fns,
    make_rre_apply_fns_pair,
    make_rre_self_apply_fns,
)
class InterModalCrossAttention(nn.Module):
    """Cross-attention from one branch's tokens (Q) to the other branch's (K/V), with a per-token
    positional encoding injected via four caller-supplied transforms ``apply_q/apply_k/apply_v/
    apply_o`` (applied to Q, K, V, and the attention output respectively). The two supported
    encodings share this module and differ ONLY in the transforms passed at forward time:
      - **UCPE Relative Ray Encoding** (default): ``apply_q=Pᵀ``, ``apply_k=apply_v=P⁻¹``,
        ``apply_o=P`` (the GTA output transform is mandatory for equivariance).
      - **Native LTX 3D RoPE** (ablation): ``apply_q``/``apply_k`` rotate Q/K with each branch's
        self-attention rope, ``apply_v``/``apply_o`` are identity (standard rotary).

    Fresh RMSNorm on BOTH the q-side and kv-side inputs (LTX always norms attention inputs; a
    fresh attention with un-normed inputs destabilises once it trains). ``to_out`` is zero-init
    so the residual contributes nothing at step 0 (warm-start), for either encoding.

    Two optional, flag-gated additions (default off -> byte-identical to the original module, so
    existing checkpoints keep loading strictly):
      - ``qk_norm``: an RMSNorm on the projected Q/K across the FULL inner dim (= LTX's
        ``qk_norm="rms_norm_across_heads"``, ``RMSNorm(heads*head_dim)`` with affine init=1 =
        identity), applied before the head split. LTX norms Q/K everywhere else; this fresh
        attention did not, letting the logits drift unbounded in long training. Warm-start is
        preserved because ``to_out`` (or the gate below) still zeroes the residual at step 0.
      - ``gate``: a learnable scalar residual gate ``tanh(alpha)`` (ReZero/LayerScale), ``alpha``
        zero-init, so the block output is ``h + tanh(alpha)*ca(...)``. Gives an interpretable,
        continuous per-block coupling strength (the continuous version of ``drop_rgb_cross_attn``).
        ⚠️ When ``gate`` is on, ``to_out`` uses its STANDARD init, NOT zero-init: a zero gate
        multiplying a zero-init ``to_out`` makes BOTH gradients vanish (``dL/dalpha ∝ to_out(out)=0``
        and ``dL/dto_out ∝ tanh(alpha)=0``) -> the whole module is dead. The zero-init gate alone
        provides the warm-start (ReZero); ``to_out`` then trains once the gate opens. See errors.md.

    ``forward``'s optional ``blocks`` restricts connectivity WITHOUT changing the weights or the PE
    transforms, by computing only listed groups of (query, key) pairs (:func:`_blocked_sdpa`) — the
    ``lidar_cross_attn_front_local_time`` ring connectivity, where the front camera keeps full
    cross-attention but the other views only see the same latent frame
    (:func:`front_camera_local_time_blocks`). ``attn_mask`` expresses the same restriction as a boolean
    mask but computes every pair then discards the masked ones: kept as the reference of the CPU gates.
    Both ``None`` (default) = dense, byte-identical to a module built without this feature.
    """

    def __init__(self, dim: int, heads: int, head_dim: int, qk_norm: bool = False, gate: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.q_norm = RMSNorm(dim, eps=1e-6, elementwise_affine=False)
        self.kv_norm = RMSNorm(dim, eps=1e-6, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner, bias=True)
        self.to_k = nn.Linear(dim, inner, bias=True)
        self.to_v = nn.Linear(dim, inner, bias=True)
        self.to_out = nn.Linear(inner, dim, bias=True)
        # QK-norm across heads (LTX convention): RMSNorm over the whole inner dim, affine init=1.
        if qk_norm:
            self.norm_q = RMSNorm(inner, eps=1e-6)  # elementwise_affine=True -> identity at init
            self.norm_k = RMSNorm(inner, eps=1e-6)
        else:
            self.norm_q = self.norm_k = None
        # ReZero scalar gate. With the gate, to_out MUST keep standard init (else dead gradients).
        if gate:
            self.gate = nn.Parameter(torch.zeros(1))  # tanh(0)=0 -> warm-start; to_out default init
        else:
            self.gate = None
            nn.init.zeros_(self.to_out.weight)
            nn.init.zeros_(self.to_out.bias)

    def forward(self, q_in, kv_in, apply_q, apply_k, apply_v, apply_o, attn_mask=None, blocks=None,
                frames=None) -> torch.Tensor:
        B = q_in.size(0)
        q = self.q_norm(q_in)
        kv = self.kv_norm(kv_in)
        Q = self.to_q(q)
        K = self.to_k(kv)
        if self.norm_q is not None:  # QK-norm on the flat (B,L,inner) tensor, before the head split
            Q = self.norm_q(Q)
            K = self.norm_k(K)
        Q = Q.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)   # (B,H,Lq,Dh)
        K = K.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        V = self.to_v(kv).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        Q, K, V = apply_q(Q), apply_k(K), apply_v(V)
        if frames is not None:
            # Same-latent-frame connectivity, expressed as a LAYOUT instead of as index groups: both
            # streams are regrouped by latent frame (one contiguous copy each) and the whole thing is
            # ONE attention on 1/T of the keys, with only the within-frame mask left to pass.
            assert attn_mask is None and blocks is None, "pass frames alone"
            n_q, hw_q, n_k, hw_k, t_lat, fmask = frames
            out = F.scaled_dot_product_attention(
                _frame_major(Q, n_q, t_lat, hw_q), _frame_major(K, n_k, t_lat, hw_k),
                _frame_major(V, n_k, t_lat, hw_k), attn_mask=fmask)
            out = _frame_major_inv(out, n_q, t_lat, hw_q, B)
        elif blocks is None:
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)          # (B,H,Lq,Dh)
        else:
            assert attn_mask is None, "pass either attn_mask or blocks, not both"
            out = _blocked_sdpa(Q, K, V, blocks)
        out = apply_o(out).transpose(1, 2).reshape(B, -1, self.heads * self.head_dim)
        out = self.to_out(out)
        if self.gate is not None:
            out = torch.tanh(self.gate) * out
        return out


class InterCamSelfAttention(nn.Module):
    """Multi-camera attention with per-token Relative Ray Encoding (RRE).

    By default views attend at the same latent frame; the RGB temporal variant uses local
    (camera, time) blocks in the flat clip layout, preserving each token's own ray and time.

    Inserted in the RGB branch right after LTX's own (now intra-camera) self-attention, so a block
    runs::

        self-attn (intra-cam)  ->  inter-cam self-attn  ->  inter-modal cross-attn  ->  text CA -> FFN

    Two things make this module different from :class:`InterModalCrossAttention`:

    1. **It is warm-started from LTX's ``attn1``.** The submodule names are deliberately identical to
       diffusers' ``Attention`` (``to_q``/``to_k``/``to_v``/``to_out.0``/``norm_q``/``norm_k``) so that
       (a) ``load_state_dict(block.attn1.state_dict())`` is an exact copy and (b) PEFT's
       ``target_modules=["to_k","to_q","to_v","to_out.0"]`` LoRA-wraps it automatically at the run's
       rank (512) — the base stays frozen and is tied back onto ``attn1`` (see
       :func:`tie_inter_cam_frozen_base`), so only the LoRA deltas + the gate are trained/saved.
       ⚠️ The warm-start is **structural, not functional**: ``attn1`` was pretrained with LTX's native
       3D RoPE and a LayerNorm+AdaLN'd input; here it sees a post-self-attn state and RRE-rotated Q/K.
       It buys sane projections, not an identity — which is why the residual is gated (below).
    2. **The residual gate is a function of the timestep**, not a constant scalar. The block owns an
       ``inter_cam_gate = nn.Linear(temb_dim, 1)`` (zero-init weight AND bias) applied to the RGB
       ``temb`` -> ``h + tanh(gate(temb)) * inter_cam(h)``. By default ``tanh(0) = 0``, so the model is
       EXACTLY the pretrained LTX (warm-start), while the gradient stays alive
       (``dL/dW ∝ dL/dgate · temb ≠ 0``) — ``to_out`` deliberately keeps its LTX weights rather than
       being zero-init'd, which would give the zero×zero dead module of ``errors.md``. Rationale: the
       cross-view agreement is settled late in denoising and is meaningless at high noise, so a
       constant coupling wastes capacity — same "sharpen as the sample crystallises" logic as LG-RoPE
       version A, applied to the coupling instead of the geometry.

    The forward takes the ray transforms as four caller-supplied closures, exactly like
    :class:`InterModalCrossAttention` (RRE: ``apply_q=Pᵀ``, ``apply_k=apply_v=P⁻¹``, ``apply_o=P``).
    The gate is NOT applied here — it lives on the block, where ``temb`` is in scope.
    ``rgb_inter_cam_gate_init > 0`` instead initializes W=0, b=atanh(value), deliberately
    departing from the exact warm start. Loading learned gates always overrides the initialization.

    The same module also serves the 2nd branch when it carries a camera ring (the depth ring of
    ``..._joint_rgb_depth_ring6``), on that branch's blocks. There the views only see their ring
    NEIGHBOURS: ``attn_mask`` (boolean, True = may attend) restricts each camera of a latent-frame
    group to itself and the cameras at most ``inter_cam_neighbors`` steps away on the ring
    (see :func:`ring_neighbour_mask`). ``attn_mask=None`` = every view sees every view (RGB ring).
    """

    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        # Fresh, non-affine input norm: attn1 was pretrained behind norm1+AdaLN, and the post-self-attn
        # residual it reads here is off that distribution. Mirrors InterModalCrossAttention.q_norm.
        self.x_norm = RMSNorm(dim, eps=1e-6, elementwise_affine=False)
        # Names below MUST match diffusers Attention (warm-start copy + PEFT suffix matching).
        self.to_q = nn.Linear(dim, inner, bias=True)
        self.to_k = nn.Linear(dim, inner, bias=True)
        self.to_v = nn.Linear(dim, inner, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim, bias=True), nn.Dropout(0.0)])
        self.norm_q = RMSNorm(inner, eps=1e-6)   # LTX qk_norm="rms_norm_across_heads"
        self.norm_k = RMSNorm(inner, eps=1e-6)

    @torch.no_grad()
    def warm_start_from(self, attn: nn.Module) -> None:
        """Copy LTX's ``attn1`` weights in. Strict: any name/shape drift raises."""
        src = {k: v for k, v in attn.state_dict().items()}
        missing, unexpected = self.load_state_dict(src, strict=False)
        # x_norm is non-affine (no params) -> it must be the ONLY thing attn1 does not provide.
        assert not unexpected, f"InterCamSelfAttention warm-start: unexpected attn1 keys {unexpected}"
        assert not missing, f"InterCamSelfAttention warm-start: attn1 did not provide {missing}"

    def forward(self, x, apply_q, apply_k, apply_v, apply_o, attn_mask=None, blocks=None) -> torch.Tensor:
        B = x.size(0)
        h = self.x_norm(x)
        Q = self.norm_q(self.to_q(h))
        K = self.norm_k(self.to_k(h))
        Q = Q.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)   # (B,H,L,Dh)
        K = K.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        V = self.to_v(h).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        Q, K, V = apply_q(Q), apply_k(K), apply_v(V)
        if blocks is not None:
            assert attn_mask is None, "pass either attn_mask or blocks, not both"
            out = _blocked_sdpa(Q, K, V, blocks)
        else:
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
        out = apply_o(out).transpose(1, 2).reshape(B, -1, self.heads * self.head_dim)
        return self.to_out[1](self.to_out[0](out))


# --------------------------------------------------------------------------- forward helpers


def _self_attn(block, hidden, temb, rope, shared_raxel, shared_rabeam=None, return_normed=False, attn1_fn=None):
    """LTX block's self-attn half (norm1 + adaLN [+ raxel/rabeam ada] + attn1 + gate_msa residual).

    ``shared_raxel`` modulates RGB blocks (``proj_raxel_ada``); ``shared_rabeam`` modulates LiDAR
    blocks (``proj_rabeam_ada``) — symmetric, one ada projector per branch. Returns the post-self-attn
    hidden and the (scale_mlp, shift_mlp, gate_mlp) for the FFN half. With ``return_normed`` it ALSO
    returns the AdaLN-modulated normed attention input (the "UCPE read point", the same tensor
    ``ltx_ucpe_patch`` feeds its parallel branch) — the LG-RoPE per-layer residual heads read the
    LiDAR tokens there. Default off -> existing call sites are byte-identical. ``attn1_fn(attn1, x)``
    replaces the single ``attn1`` call (the variable-resolution ring runs it once per view size).
    """
    b = hidden.size(0)
    norm_h = block.norm1(hidden)
    n = block.scale_shift_table.shape[0]
    ada = block.scale_shift_table[None, None] + temb.reshape(b, temb.size(1), n, -1)
    if shared_raxel is not None and hasattr(block, "proj_raxel_ada"):
        ra = block.proj_raxel_ada(shared_raxel)
        ada = ada + ra.reshape(b, ra.size(1), n, -1)
    if shared_rabeam is not None and hasattr(block, "proj_rabeam_ada"):
        rb = block.proj_rabeam_ada(shared_rabeam)
        ada = ada + rb.reshape(b, rb.size(1), n, -1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada.unbind(dim=2)
    norm_h = norm_h * (1 + scale_msa) + shift_msa
    if attn1_fn is None:
        attn = block.attn1(hidden_states=norm_h, encoder_hidden_states=None, image_rotary_emb=rope)
    else:
        attn = attn1_fn(block.attn1, norm_h)
    hidden = hidden + attn * gate_msa
    if return_normed:
        return hidden, (scale_mlp, shift_mlp, gate_mlp), norm_h
    return hidden, (scale_mlp, shift_mlp, gate_mlp)


def _text_and_ffn(block, hidden, ehs, eam, scale_mlp, shift_mlp, gate_mlp):
    """LTX block's text-cross-attn + FFN half (attn2 residual, then norm2 + adaLN + ff + gate)."""
    attn = block.attn2(hidden, encoder_hidden_states=ehs, image_rotary_emb=None, attention_mask=eam)
    hidden = hidden + attn
    norm_h = block.norm2(hidden) * (1 + scale_mlp) + shift_mlp
    hidden = hidden + block.ff(norm_h) * gate_mlp
    return hidden


def _cams_to_frame_groups(x: torch.Tensor, n_cams: int, t_lat: int, hw: int) -> torch.Tensor:
    """``(B*n_cams, T*HW, C)`` (camera-major) -> ``(B*T, n_cams*HW, C)`` (latent-frame-major).

    Pure ``view``/``permute``/``reshape`` — no attention mask is ever built, so both the intra-camera
    pass and the inter-camera pass keep the flash SDPA path. The canonical RGB token order is
    ``(cam, t, h, w)``, matching how the multi-cam dataset stacks the per-camera latents.
    """
    bc, ll, c = x.shape
    b = bc // n_cams
    return x.view(b, n_cams, t_lat, hw, c).permute(0, 2, 1, 3, 4).reshape(b * t_lat, n_cams * hw, c)


def _frame_groups_to_cams(x: torch.Tensor, n_cams: int, t_lat: int, hw: int) -> torch.Tensor:
    """Inverse of :func:`_cams_to_frame_groups`."""
    bt, nhw, c = x.shape
    b = bt // t_lat
    return x.view(b, t_lat, n_cams, hw, c).permute(0, 2, 1, 3, 4).reshape(b * n_cams, t_lat * hw, c)


def ring_neighbour_mask(
    n_cams: int, hw: int, neighbors: Optional[int], device=None
) -> Optional[torch.Tensor]:
    """Boolean ``(n_cams*HW, n_cams*HW)`` mask of one latent-frame group of the inter-camera attention.

    True where the query's camera and the key's camera are at most ``neighbors`` steps apart on the
    ring, the ring being CYCLIC in the camera order (for nuScenes ``front, left, backleft, back,
    backright, right``: the last view is adjacent to the first). ``neighbors=1`` = each view sees
    itself and its two adjacent views. Returns ``None`` when the neighbourhood already covers every
    camera (``neighbors`` is None or ``2*neighbors+1 >= n_cams``): no mask at all, so SDPA keeps its
    flash path, and the RGB ring's all-views pass is untouched.
    """
    if neighbors is None or 2 * int(neighbors) + 1 >= n_cams:
        return None
    cam = torch.arange(n_cams, device=device)
    d = (cam[:, None] - cam[None, :]).abs()
    d = torch.minimum(d, n_cams - d)                        # cyclic ring distance
    allowed = d <= int(neighbors)                           # (n_cams, n_cams)
    return allowed.repeat_interleave(hw, dim=0).repeat_interleave(hw, dim=1)


def ring_token_layout(
    n_cams: int, t_lat: int, hw_front: int, hw_other: int, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(camera, latent frame)`` of every token of a 2nd-branch ring laid out FLAT in ``(cam, t, h, w)``
    order: camera 0 (the front) carries ``hw_front`` tokens per latent frame, every other view
    ``hw_other`` (``hw_other < hw_front`` for the reduced-resolution side views of
    ``lidar_other_views_downsample``; equal for the uniform ring). Both outputs are ``(L_total,)`` long.
    """
    t = torch.arange(t_lat, device=device)
    cams = [torch.zeros(t_lat * hw_front, dtype=torch.long, device=device)]
    frames = [t.repeat_interleave(hw_front)]
    for c in range(1, n_cams):
        cams.append(torch.full((t_lat * hw_other,), c, dtype=torch.long, device=device))
        frames.append(t.repeat_interleave(hw_other))
    return torch.cat(cams), torch.cat(frames)


def ring_temporal_neighbour_blocks(n_cams, t_lat, hw, neighbors, time_radius, device=None):
    """Local RGB attention in (camera, time, pixel) order, with clipped time boundaries.

    Each query frame reads itself and its ring neighbours at t-radius..t+radius.
    Bucket equal key lengths for maskless SDPA; no full clip-by-clip attention matrix.
    """
    assert n_cams > 1 and t_lat > 0 and hw > 0 and time_radius >= 0
    idx = torch.arange(n_cams * t_lat * hw, device=device).view(n_cams, t_lat, hw)
    buckets = {}
    for c in range(n_cams):
        cams = [k for k in range(n_cams)
                if neighbors is None or min(abs(c-k), n_cams-abs(c-k)) <= neighbors]
        for t in range(t_lat):
            keys = idx[cams, max(0, t-time_radius):min(t_lat, t+time_radius+1)].reshape(-1)
            buckets.setdefault(keys.numel(), []).append((idx[c, t], keys))
    groups = [(torch.stack([q for q, _ in pairs]), torch.stack([k for _, k in pairs]))
              for pairs in buckets.values()]
    return _groups_with_inv(groups)


def ring_frame_group_perm(
    n_cams: int, t_lat: int, hw_front: int, hw_other: int, device=None
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Permutation of a FLAT ring (see :func:`ring_token_layout`) that makes the tokens of one latent
    frame, across all views, contiguous: permuted order ``(t, cam, hw)``. Returns ``(perm, inv, G,
    cam_in_group)`` where ``x[:, perm].view(B*t_lat, G, D)`` are the latent-frame groups of the
    inter-camera attention, ``out.view(B, -1, D)[:, inv]`` undoes it, ``G = hw_front +
    (n_cams-1)*hw_other`` and ``cam_in_group`` ``(G,)`` is the camera of each group position. This is
    the variable-size-view counterpart of :func:`_cams_to_frame_groups` (which needs equal views).
    """
    l_front, l_other = t_lat * hw_front, t_lat * hw_other
    idx = []
    for t in range(t_lat):
        idx.append(t * hw_front + torch.arange(hw_front))
        for c in range(1, n_cams):
            idx.append(l_front + (c - 1) * l_other + t * hw_other + torch.arange(hw_other))
    perm = torch.cat(idx).to(device)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    cam_in_group = torch.cat([torch.zeros(hw_front, dtype=torch.long)]
                             + [torch.full((hw_other,), c, dtype=torch.long) for c in range(1, n_cams)]).to(device)
    return perm, inv, hw_front + (n_cams - 1) * hw_other, cam_in_group


def ring_neighbour_mask_tokens(
    cam_tok: torch.Tensor, n_cams: int, neighbors: Optional[int]
) -> Optional[torch.Tensor]:
    """:func:`ring_neighbour_mask` for a latent-frame group whose views have DIFFERENT token counts:
    the mask is built from the camera of each group token (``cam_tok``, e.g. ``cam_in_group`` of
    :func:`ring_frame_group_perm`). Same cyclic rule, same ``None`` when the neighbourhood covers all."""
    if neighbors is None or 2 * int(neighbors) + 1 >= n_cams:
        return None
    d = (cam_tok[:, None] - cam_tok[None, :]).abs()
    d = torch.minimum(d, n_cams - d)
    return d <= int(neighbors)


def front_camera_local_time_masks(
    frame_rgb: torch.Tensor, cam_dep: torch.Tensor, frame_dep: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean masks for the INTER-MODAL cross-attn under ``lidar_cross_attn_front_local_time``
    (user design, 2026-09-12): the front camera (index 0 of ``data.cameras``, the RGB branch's ONLY
    view) keeps FULL cross-attention with the depth ring's front view across the whole clip; the other
    depth views may only exchange information with the RGB AT THE SAME LATENT FRAME. Inputs are
    per-token: ``frame_rgb`` ``(L_rgb,)``, and ``cam_dep`` / ``frame_dep`` ``(L_dep,)`` from
    :func:`ring_token_layout` (so the side views may have a reduced resolution).

    The training forward does NOT use these masks: it runs :func:`front_camera_local_time_blocks`,
    which computes only the allowed pairs. The masks are the REFERENCE the CPU gates compare it to
    (and the ``_dual_front_local_impl = "mask"`` debug path). Returns ``(mask_rgb2lidar,
    mask_lidar2rgb)``, ``(L_rgb, L_dep)`` and its transpose.
    """
    is_front = (cam_dep == 0)[None, :]
    same_time = frame_rgb[:, None] == frame_dep[None, :]
    mask_rgb2lidar = is_front | same_time
    return mask_rgb2lidar, mask_rgb2lidar.transpose(0, 1).contiguous()


def front_camera_local_time_blocks(
    frame_rgb: torch.Tensor, cam_dep: torch.Tensor, frame_dep: torch.Tensor, t_lat: int
) -> tuple[tuple, tuple]:
    """The connectivity of :func:`front_camera_local_time_masks` as groups of (query, key) indices, so
    the cross-attn computes ONLY the allowed pairs (and keeps the flash kernel, which takes no mask):

    * RGB -> depth: one group per latent frame t: the RGB tokens of frame t read the whole front view
      plus the other views at frame t;
    * depth -> RGB: the front view reads all the RGB (one group), and for each latent frame t the
      other views' tokens at frame t read the RGB at frame t.

    Each direction is ``(groups, inv)`` with ``groups`` a list of ``(q_idx (G, Lq), kv_idx (G, Lk))``
    whose ``q_idx`` together partition the queries, and ``inv`` the permutation that puts the
    concatenated group outputs back in token order (see :func:`_blocked_sdpa`).
    """
    assert int(frame_rgb.max()) + 1 == t_lat and int(frame_dep.max()) + 1 == t_lat, (
        "front-local cross-attn assumes the RGB and the depth views share the latent frame count")
    rgb_by_t = [torch.nonzero(frame_rgb == t).squeeze(1) for t in range(t_lat)]
    front = torch.nonzero(cam_dep == 0).squeeze(1)
    other_by_t = [torch.nonzero((cam_dep != 0) & (frame_dep == t)).squeeze(1) for t in range(t_lat)]
    rgb_q = torch.stack(rgb_by_t)                                               # (T, H*W)
    groups_r2l = [(rgb_q, torch.stack([torch.cat([front, o]) for o in other_by_t]))]
    all_rgb = torch.arange(frame_rgb.numel(), device=frame_rgb.device)
    groups_l2r = [(front[None], all_rgb[None])]
    if other_by_t[0].numel():
        groups_l2r.append((torch.stack(other_by_t), rgb_q))

    def _with_inv(groups):
        order = torch.cat([q.reshape(-1) for q, _ in groups])
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        return groups, inv

    return _with_inv(groups_r2l), _with_inv(groups_l2r)


def _frame_major(x: torch.Tensor, n_views: int, t_lat: int, hw: int) -> torch.Tensor:
    """``(B, H, n_views*T*HW, D)`` in ``(view, t, hw)`` token order -> ``(B*T, H, n_views*HW, D)``.

    A pure ``view``/``permute``/``reshape`` (one contiguous copy), NOT an index gather: it regroups a
    stream by LATENT FRAME, putting every view's tokens of frame t side by side. That is what makes a
    same-latent-frame cross-attention a single small attention instead of one attention per group with
    its own copy of the keys — see :func:`camera_sector_frame_mask`.
    """
    b, h, l, d = x.shape
    assert l == n_views * t_lat * hw, f"{l} tokens != {n_views}*{t_lat}*{hw}"
    return x.view(b, h, n_views, t_lat, hw, d).permute(0, 3, 1, 2, 4, 5).reshape(b * t_lat, h, n_views * hw, d)


def _frame_major_inv(x: torch.Tensor, n_views: int, t_lat: int, hw: int, b: int) -> torch.Tensor:
    """Inverse of :func:`_frame_major`."""
    h, d = x.shape[1], x.shape[3]
    return x.view(b, t_lat, h, n_views, hw, d).permute(0, 2, 3, 1, 4, 5).reshape(b, h, n_views * t_lat * hw, d)


def camera_sector_frame_mask(cam_col: torch.Tensor, hw_cam: int, lidar_h: int, lidar_w: int) -> torch.Tensor:
    """``(n_cams*HW_cam, H_lid*W_lid)`` boolean mask INSIDE one latent frame: True where the RGB
    token's camera sees the LiDAR token's azimuth column.

    The "same latent frame" half of the restriction is carried by the frame-major layout itself
    (:func:`_frame_major`), so it needs no mask at all; only the camera-to-column table does, and on
    the nuScenes ring that mask is a tiny 2016 x 256 boolean shared by every frame and every sample.
    """
    n_cams, w = cam_col.shape
    assert w == lidar_w, f"sector table width {w} != LiDAR latent width {lidar_w}"
    col_of_key = torch.arange(lidar_h * lidar_w, device=cam_col.device) % lidar_w
    return cam_col.repeat_interleave(hw_cam, dim=0)[:, col_of_key]


def _groups_with_inv(groups):
    """Attach to a list of ``(q_idx, kv_idx)`` groups the permutation that puts the concatenated
    group outputs back in token order (see :func:`_blocked_sdpa`). The groups' queries must together
    cover every query exactly once."""
    order = torch.cat([q.reshape(-1) for q, _ in groups])
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    return groups, inv


def ring_neighbour_blocks(n_cams: int, hw: int, neighbors: Optional[int], device=None):
    """The connectivity of :func:`ring_neighbour_mask` as groups of (query, key) indices, so the
    inter-camera attention computes ONLY the allowed pairs and SDPA keeps its flash kernel.

    One group per camera: camera ``c``'s ``hw`` tokens of the latent-frame group attend to the
    ``(2*neighbors+1)*hw`` tokens of cameras ``c-neighbors .. c+neighbors`` (cyclically). With
    ``neighbors=1`` on the six-camera ring that is 6 queries blocks of 336 tokens reading 1008 tokens
    each, i.e. half the pairs of the all-views pass. Returns ``None`` when the neighbourhood already
    covers every camera — the caller then runs the plain dense attention.
    """
    if neighbors is None or 2 * int(neighbors) + 1 >= n_cams:
        return None
    k = int(neighbors)
    base = torch.arange(hw, device=device)
    q_idx = torch.stack([c * hw + base for c in range(n_cams)])                       # (n_cams, hw)
    kv_idx = torch.stack([
        torch.cat([((c + d) % n_cams) * hw + base for d in range(-k, k + 1)])
        for c in range(n_cams)
    ])                                                                    # (n_cams, (2k+1)*hw)
    return _groups_with_inv([(q_idx, kv_idx)])


def camera_sector_token_masks(
    cam_col: torch.Tensor, n_cams: int, t_lat: int, hw_cam: int, lidar_h: int, lidar_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean masks for the INTER-MODAL cross-attn of the angular-sector ring (user design,
    2026-09-18): an RGB token of camera ``c`` at latent frame ``t`` may only read the LiDAR tokens of
    the SAME latent frame whose azimuth column is inside ``c``'s field of view, and a LiDAR token may
    only read, at its own latent frame, the cameras whose field of view contains its column.

    ``cam_col`` is the ``(n_cams, lidar_w)`` table of :func:`camera_sectors.camera_sector_column_mask`.
    The training forward uses :func:`camera_sector_blocks` instead, which computes only the allowed
    pairs; these masks are the reference the CPU gates compare it against. Returns
    ``(mask_rgb2lidar, mask_lidar2rgb)``, shaped ``(n_cams*t_lat*hw_cam, t_lat*lidar_h*lidar_w)`` and
    its transpose.
    """
    device = cam_col.device
    cam_rgb = torch.arange(n_cams, device=device).repeat_interleave(t_lat * hw_cam)
    frame_rgb = torch.arange(t_lat, device=device).repeat_interleave(hw_cam).repeat(n_cams)
    frame_lid = torch.arange(t_lat, device=device).repeat_interleave(lidar_h * lidar_w)
    col_lid = torch.arange(lidar_w, device=device).repeat(t_lat * lidar_h)
    same_time = frame_rgb[:, None] == frame_lid[None, :]
    sees = cam_col[cam_rgb][:, col_lid]                  # (L_rgb, L_lidar): camera of q sees col of k
    mask = same_time & sees
    return mask, mask.transpose(0, 1).contiguous()


def camera_sector_blocks(
    cam_col: torch.Tensor, n_cams: int, t_lat: int, hw_cam: int, lidar_h: int, lidar_w: int
):
    """The connectivity of :func:`camera_sector_token_masks` as groups of (query, key) indices.

    * RGB -> LiDAR: one group per camera (its ``t_lat`` latent frames in the group dim); camera
      ``c``'s tokens at frame ``t`` read the ``lidar_h * n_cols(c)`` LiDAR tokens of frame ``t`` in
      its columns.
    * LiDAR -> RGB: the columns are bucketed by the SET of cameras that see them (12 distinct sets on
      the nuScenes ring: six single cameras and six overlaps), one group per set; its tokens at frame
      ``t`` read those cameras' RGB tokens at frame ``t``.

    Bucketing is what keeps this cheap: the number of SDPA calls is the number of buckets (6 + 12),
    not the number of tokens, and every call is a plain dense attention on a small pair of blocks.
    """
    device = cam_col.device
    l_cam = t_lat * hw_cam
    l_lid_frame = lidar_h * lidar_w
    t_ar = torch.arange(t_lat, device=device)
    rgb_frame_base = (t_ar * hw_cam)[:, None] + torch.arange(hw_cam, device=device)[None, :]  # (T, hw)
    lid_frame_base = (t_ar * l_lid_frame)[:, None]                                            # (T, 1)
    rows = torch.arange(lidar_h, device=device)

    def _lidar_cols(cols: torch.Tensor) -> torch.Tensor:
        """(T, lidar_h*len(cols)) token indices of those columns, all rows, one latent frame per row."""
        within = (rows[:, None] * lidar_w + cols[None, :]).reshape(-1)
        return lid_frame_base + within[None, :]

    groups_r2l = []
    for c in range(n_cams):
        cols = torch.nonzero(cam_col[c]).squeeze(1)
        groups_r2l.append((c * l_cam + rgb_frame_base, _lidar_cols(cols)))

    buckets: dict[tuple[int, ...], list[int]] = {}
    for w in range(lidar_w):
        key = tuple(torch.nonzero(cam_col[:, w]).squeeze(1).tolist())
        buckets.setdefault(key, []).append(w)
    groups_l2r = []
    for cams, cols in buckets.items():
        q = _lidar_cols(torch.tensor(cols, device=device))
        kv = torch.cat([c * l_cam + rgb_frame_base for c in cams], dim=1)
        groups_l2r.append((q, kv))
    return _groups_with_inv(groups_r2l), _groups_with_inv(groups_l2r)


def _cached_struct(owner, attr: str, key, build):
    """Cache a purely structural object (index groups, boolean masks) on the transformer, keyed by the
    token grid it was built for. These depend on shapes and the device only — never on the latents —
    so rebuilding them at every denoising step would be pure Python overhead."""
    got = getattr(owner, attr, None)
    if got is None or got[0] != key:
        got = (key, build())
        setattr(owner, attr, got)
    return got[1]


def _blocked_sdpa(Q, K, V, blocks) -> torch.Tensor:
    """SDPA restricted to groups of (query, key) indices (see :func:`front_camera_local_time_blocks`):
    each group gathers its queries and keys, runs a plain (maskless) SDPA with the groups in the batch
    dim, and the outputs are put back in token order. Only the listed pairs are computed. Exact: a
    masked-out key contributes exp(-inf) = 0 to the reference softmax, i.e. nothing."""
    groups, inv = blocks
    B, H, _, Dh = Q.shape
    outs = []
    for q_idx, kv_idx in groups:
        G, lq = q_idx.shape
        lk = kv_idx.shape[1]

        def _grp(x, idx, n):
            return x[:, :, idx.reshape(-1)].view(B, H, G, n, Dh).transpose(1, 2).reshape(B * G, H, n, Dh)

        o = F.scaled_dot_product_attention(_grp(Q, q_idx, lq), _grp(K, kv_idx, lk), _grp(V, kv_idx, lk))
        outs.append(o.view(B, G, H, lq, Dh).transpose(1, 2).reshape(B, H, G * lq, Dh))
    assert inv.numel() == Q.shape[2], f"blocks cover {inv.numel()} queries, expected {Q.shape[2]}"
    return torch.cat(outs, dim=2)[:, :, inv]


def _inter_cam(block, h, temb, fns, n_cams: int, t_lat: int, hw: int, attn_mask=None,
               blocks=None, time_radius=0) -> torch.Tensor:
    """Timestep-gated inter-camera self-attention residual, in the camera-major layout.

    With a positive time_radius, the attention uses a flat clip plus temporal neighbourhood
    blocks; fns must then describe that flat layout. Zero retains the original frame groups.

    ``h`` and ``temb`` are ``(B*n_cams, T*HW, ·)``; the attention itself runs on the latent-frame
    groups ``(B*T, n_cams*HW, D)``. The gate is evaluated in the camera-major layout (where ``temb``
    already lives), so no permutation of the gate is needed. ``attn_mask`` is the optional
    :func:`ring_neighbour_mask` of one group (the same for every group); ``blocks`` is the same
    restriction expressed as index groups (:func:`ring_neighbour_blocks`), which computes only the
    allowed pairs — that is what the forward uses, the mask being the gates' reference.
    """
    if time_radius:
        flat = h.reshape(h.size(0) // n_cams, n_cams * t_lat * hw, h.size(-1))
        out = block.inter_cam_attn(flat, *fns, blocks=blocks).reshape_as(h)
    else:
        out = block.inter_cam_attn(_cams_to_frame_groups(h, n_cams, t_lat, hw), *fns,
                                   attn_mask=attn_mask, blocks=blocks)
        out = _frame_groups_to_cams(out, n_cams, t_lat, hw)
    return torch.tanh(block.inter_cam_gate(temb)) * out


def _inter_cam_flat(block, h, temb, fns, perm, inv, t_lat: int, group: int, attn_mask=None) -> torch.Tensor:
    """:func:`_inter_cam` for a ring kept FLAT ``(B, L_total, D)`` because its views have different
    token counts (``lidar_other_views_downsample``): the latent-frame groups come from the index
    permutation of :func:`ring_frame_group_perm` instead of a reshape. ``temb`` is flat too."""
    b = h.size(0)
    out = block.inter_cam_attn(h[:, perm].reshape(b * t_lat, group, h.size(-1)), *fns, attn_mask=attn_mask)
    out = out.reshape(b, t_lat * group, -1)[:, inv]
    return torch.tanh(block.inter_cam_gate(temb)) * out


def _split_cams_tokenwise(t: torch.Tensor, n_cams: int, l_cam: int) -> torch.Tensor:
    """Fold the camera axis of a per-token tensor into the batch: ``(B, n_cams*L, C) -> (B*n_cams, L, C)``.

    A per-sample broadcast row (``(B, 1, C)``, what LTX produces for a scalar timestep) is repeated
    across cameras instead — all 6 views of a clip share the sample's timestep and caption.
    """
    if t.size(1) == 1:
        return t.repeat_interleave(n_cams, dim=0)
    assert t.size(1) == n_cams * l_cam, (
        f"multi-cam per-token tensor has {t.size(1)} tokens, expected n_cams*L_cam = {n_cams * l_cam}"
    )
    return t.reshape(t.size(0) * n_cams, l_cam, t.size(-1))


def _gated_inter(mod, h_q, h_kv, fns, keep, attn_mask=None, blocks=None, frames=None):
    """Inter-modal cross-attn residual, optionally zeroed per-sample.

    ``keep`` is a ``(B, 1, 1)`` bool tensor (True = this sample's query branch may read the other
    modality) or None (no gating -> byte-identical to calling ``mod`` directly). Zeroing the
    residual makes the cross-attn the IDENTITY for that sample, and — since ``d(0*f(x))/dx = 0`` —
    also cuts the gradient path back into the other branch's hidden states. ``attn_mask`` / ``blocks``
    (optional) restrict WHICH kv tokens each query token may attend to (see
    ``InterModalCrossAttention.forward``).
    """
    out = mod(h_q, h_kv, *fns, attn_mask=attn_mask, blocks=blocks, frames=frames)
    if keep is not None:
        out = out * keep.to(out.dtype)
    return out


def _patched_transformer_forward_dual(
    self,
    hidden_states_rgb: torch.Tensor,
    hidden_states_lidar: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor,
    timestep_rgb: torch.Tensor,
    timestep_lidar: torch.Tensor,
    rays_rgb: torch.Tensor,            # (B, L_rgb, 6) [o, d] in ego-0
    rays_lidar: torch.Tensor,          # (B, L_lidar, 6)
    num_frames: int,
    height: int,
    width: int,
    lidar_num_frames: int,
    lidar_height: int,
    lidar_width: int,
    num_cameras: int = 1,
    num_cameras_lidar: int = 1,
    rope_interpolation_scale: Optional[Any] = None,
    lidar_rope_interpolation_scale: Optional[Any] = None,
    raxel_context: Optional[torch.Tensor] = None,
    rabeam_context: Optional[torch.Tensor] = None,
    rgb_drop_mask: Optional[torch.Tensor] = None,
    lidar_drop_mask: Optional[torch.Tensor] = None,
    attention_kwargs: Optional[dict] = None,
    return_dict: bool = True,
):
    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)

    lidar = self.lidar_branch
    B = hidden_states_rgb.size(0)
    dtype = self.proj_in.weight.dtype

    # --- multi-camera (6-cam ring) -------------------------------------------
    # The RGB stream carries n_cams camera views concatenated in the token axis, canonical order
    # (cam, t, h, w): hidden_states_rgb is (B, n_cams*T*H*W, C), and so are rays_rgb / timestep_rgb /
    # raxel_context. Cameras are folded into the BATCH dim for everything that is per-camera by
    # nature (proj_in, adaLN, the now intra-camera self-attn, text cross-attn, FFN, proj_out) — that
    # fold IS the block-diagonal intra-camera mask, at zero attention cost. Only two places see all
    # cameras at once: the new inter-camera self-attn (regrouped per latent frame) and the
    # inter-modal cross-attn towards LiDAR (which keeps the full (B, n_cams*L_cam) query set).
    n_cams = int(num_cameras)
    assert n_cams >= 1, f"num_cameras must be >= 1 (got {n_cams})"
    multi_cam = n_cams > 1
    L_cam = num_frames * height * width
    if multi_cam:
        assert getattr(self, "_dual_num_cameras", 1) == n_cams, (
            f"forward got num_cameras={n_cams} but the model was patched for "
            f"{getattr(self, '_dual_num_cameras', 1)} — the inter-cam modules would be mis-sized"
        )
        assert hidden_states_rgb.size(1) == n_cams * L_cam, (
            f"multi-cam RGB token count {hidden_states_rgb.size(1)} != n_cams*T*H*W = "
            f"{n_cams}*{num_frames}*{height}*{width} = {n_cams * L_cam}"
        )
    B_cam = B * n_cams  # effective batch of the per-camera path

    # --- multi-camera 2nd branch (the DEPTH ring) ------------------------------
    # Same token contract as the RGB ring, on the 2nd branch: hidden_states_lidar is
    # (B, n_cams_l*T*H*W, C) in (cam, t, h, w) order, and so are rays_lidar / timestep_lidar. The
    # cameras fold into the batch dim for the per-camera work (proj_in, adaLN, the now intra-camera
    # LTX self-attn, text cross-attn, FFN, proj_out); the inter-camera pass sees each latent frame's
    # views (restricted to ring neighbours by the patch's mask), and the inter-modal cross-attn sees
    # all n_cams_l*L_cam_l tokens at once.
    n_cams_l = int(num_cameras_lidar)
    assert n_cams_l >= 1, f"num_cameras_lidar must be >= 1 (got {n_cams_l})"
    multi_cam_l = n_cams_l > 1
    L_cam_l = lidar_num_frames * lidar_height * lidar_width
    # Reduced-resolution side views (lidar_other_views_downsample = f > 1): the front (camera 0) keeps
    # the (T, H, W) grid given by lidar_height/lidar_width, the other views are on (T, H/f, W/f). Views
    # of different sizes cannot be folded into the batch dim, so the 2nd branch then stays FLAT
    # (B, L_total, D) like a single-view branch (every per-token op is unchanged), and only the three
    # camera-structured ops split it: LTX's intra-camera self-attn (one attn1 call per view size), the
    # inter-camera pass (latent-frame groups by index permutation) and the inter-modal cross-attn.
    f_l = int(getattr(self, "_dual_lidar_other_views_downsample", 1)) if multi_cam_l else 1
    hetero_l = f_l > 1
    fold_l = multi_cam_l and not hetero_l          # the uniform ring: views folded into the batch dim
    hw_front_l = lidar_height * lidar_width
    if hetero_l:
        assert lidar_height % f_l == 0 and lidar_width % f_l == 0, (
            f"lidar_other_views_downsample={f_l} must divide the front latent grid "
            f"{lidar_height}x{lidar_width}")
        hw_other_l = (lidar_height // f_l) * (lidar_width // f_l)
    else:
        hw_other_l = hw_front_l
    L_front_l = lidar_num_frames * hw_front_l
    L_other_l = lidar_num_frames * hw_other_l
    L_total_l = L_front_l + (n_cams_l - 1) * L_other_l
    if multi_cam_l:
        assert getattr(self, "_dual_num_cameras_lidar", 1) == n_cams_l, (
            f"forward got num_cameras_lidar={n_cams_l} but the model was patched for "
            f"{getattr(self, '_dual_num_cameras_lidar', 1)} — the 2nd-branch inter-cam modules would be "
            f"mis-sized"
        )
        assert hidden_states_lidar.size(1) == L_total_l, (
            f"multi-cam 2nd-branch token count {hidden_states_lidar.size(1)} != front {lidar_num_frames}*"
            f"{lidar_height}*{lidar_width} + {n_cams_l - 1} views x {L_other_l} (downsample {f_l}) = {L_total_l}"
        )
    B_cam_l = B * n_cams_l

    # RGB-only ablation (inference): the RGB->LiDAR inter-modal cross-attn is the IDENTITY
    # (h_rgb_i = h_rgb_s) -> the RGB stream is fully decoupled from the LiDAR branch, so we skip the
    # entire LiDAR branch (self-attn + both cross-attns + the inter-modal PE apply-fns + rope_lidar).
    # The LiDAR output is a zero dummy for the caller's denoise loop (ignored downstream via
    # --no_lidar_output); even the LiDAR input/text/time/output projections are skipped. Default off ->
    # the normal dual path below is byte-identical.
    rgb_only = getattr(self, "_dual_rgb_only", False)

    # Ablation: drop ONLY the RGB-branch inter-modal cross-attn (h_rgb_i = h_rgb_s) -> the RGB
    # branch no longer reads LiDAR; the LiDAR branch still reads RGB. Distinct from rgb_only (which
    # also skips the whole LiDAR branch). The RGB-branch inter_cross_attn is frozen by the trainer.
    drop_rgb_ca = getattr(self, "_dual_drop_rgb_cross_attn", False)


    # --- per-branch rope (different token grids) ----------------------------
    # Multi-cam: built on the PER-CAMERA grid at the folded batch B*n_cams, so LTX's own self-attn
    # below is intra-camera. ``rope`` only reads shape/device from its first argument.
    _rope_ref_rgb = hidden_states_rgb.view(B_cam, L_cam, -1) if multi_cam else hidden_states_rgb
    rope_rgb = self.rope(_rope_ref_rgb, num_frames, height, width, rope_interpolation_scale, None)
    rope_lidar = rope_lidar_front = rope_lidar_other = None
    if hetero_l and not rgb_only:
        # One rope per view size. The side views keep LTX's own rope scale, i.e. the positions of a
        # (H/f, W/f) latent video — what LTX does natively at a lower resolution.
        rope_lidar_front = lidar.rope(
            hidden_states_lidar[:, :L_front_l], lidar_num_frames, lidar_height, lidar_width,
            lidar_rope_interpolation_scale, None)
        rope_lidar_other = lidar.rope(
            hidden_states_lidar[:, L_front_l:].reshape(B * (n_cams_l - 1), L_other_l, -1),
            lidar_num_frames, lidar_height // f_l, lidar_width // f_l, lidar_rope_interpolation_scale, None)
    elif not rgb_only:
        _rope_ref_lidar = hidden_states_lidar.view(B_cam_l, L_cam_l, -1) if fold_l else hidden_states_lidar
        rope_lidar = lidar.rope(
            _rope_ref_lidar, lidar_num_frames, lidar_height, lidar_width,
            lidar_rope_interpolation_scale, None,
        )

    def _attn1_lidar_hetero(attn1, x):
        xo = x[:, L_front_l:].reshape(B * (n_cams_l - 1), L_other_l, x.size(-1))
        o_f = attn1(hidden_states=x[:, :L_front_l], encoder_hidden_states=None, image_rotary_emb=rope_lidar_front)
        o_o = attn1(hidden_states=xo, encoder_hidden_states=None, image_rotary_emb=rope_lidar_other)
        return torch.cat([o_f, o_o.reshape(B, (n_cams_l - 1) * L_other_l, -1)], dim=1)

    attn1_fn_lidar = _attn1_lidar_hetero if hetero_l else None

    # --- modality drop: how rgb_drop_mask / lidar_drop_mask mask a stream ----
    # "null_token" (default, legacy): the masked stream's INPUT latent becomes its learned null
    #   BEFORE proj_in -> the modality is destroyed for everyone, its own branch included (the
    #   caller therefore excludes that sample from the modality's loss).
    # "cross_attn_identity": the masked stream keeps its real noisy latent and is still generated
    #   (its loss counts); only the HEALTHY branch's inter-modal cross-attn TOWARDS it becomes the
    #   identity for that sample -> the healthy modality does not see the masked one, while the
    #   masked one still reads the healthy one. rgb_null / lidar_null are unused in this mode.
    ca_drop = getattr(self, "_dual_modality_drop_mode", "null_token") == "cross_attn_identity"

    if not ca_drop:
        if rgb_drop_mask is not None:
            hidden_states_rgb = torch.where(
                rgb_drop_mask.view(-1, 1, 1), self.rgb_null.to(hidden_states_rgb.dtype), hidden_states_rgb
            )
        if lidar_drop_mask is not None and not rgb_only:
            hidden_states_lidar = torch.where(
                lidar_drop_mask.view(-1, 1, 1), self.lidar_null.to(hidden_states_lidar.dtype), hidden_states_lidar
            )

    # Per-sample (B, 1, 1) keep-gates on the two inter-modal cross-attn RESIDUALS (ca_drop only).
    # keep_rgb_reads is 0 where the LiDAR is masked (the RGB branch must not see it) and
    # keep_lidar_reads is 0 where the RGB is masked. None = no gating (all-ones), so the legacy
    # path stays byte-identical. The cross-attn is COMPUTED then masked rather than skipped: an
    # all-masked micro-batch must still keep inter_cross_attn in the autograd graph (we do not set
    # find_unused_parameters under DDP/DeepSpeed). x*0 also zeroes the grad w.r.t. the other
    # branch's hidden states, so no information leaks either way.
    keep_rgb_reads = (~lidar_drop_mask).view(-1, 1, 1) if (ca_drop and lidar_drop_mask is not None) else None
    keep_lidar_reads = (~rgb_drop_mask).view(-1, 1, 1) if (ca_drop and rgb_drop_mask is not None) else None

    # Cameras fold into the batch AFTER the (per-sample) null substitution above.
    if multi_cam:
        hidden_states_rgb = hidden_states_rgb.reshape(B_cam, L_cam, -1)
    if fold_l:
        hidden_states_lidar = hidden_states_lidar.reshape(B_cam_l, L_cam_l, -1)
    h_rgb = self.proj_in(hidden_states_rgb)
    h_lidar = (
        hidden_states_lidar.new_zeros((*hidden_states_lidar.shape[:-1], h_rgb.size(-1)))
        if rgb_only else lidar.proj_in(hidden_states_lidar)
    )

    # --- per-branch timestep adaLN ------------------------------------------
    temb_rgb, emb_rgb = self.time_embed(timestep_rgb.flatten(), batch_size=B, hidden_dtype=dtype)
    temb_rgb = temb_rgb.view(B, -1, temb_rgb.size(-1))
    emb_rgb = emb_rgb.view(B, -1, emb_rgb.size(-1))
    temb_lidar = emb_lidar = None
    if not rgb_only:
        temb_lidar, emb_lidar = lidar.time_embed(timestep_lidar.flatten(), batch_size=B, hidden_dtype=dtype)
        temb_lidar = temb_lidar.view(B, -1, temb_lidar.size(-1))
        emb_lidar = emb_lidar.view(B, -1, emb_lidar.size(-1))
    if multi_cam:
        temb_rgb = _split_cams_tokenwise(temb_rgb, n_cams, L_cam)
        emb_rgb = _split_cams_tokenwise(emb_rgb, n_cams, L_cam)
    if fold_l and not rgb_only:
        temb_lidar = _split_cams_tokenwise(temb_lidar, n_cams_l, L_cam_l)
        emb_lidar = _split_cams_tokenwise(emb_lidar, n_cams_l, L_cam_l)

    # --- per-branch text projection (shared text tokens) --------------------
    if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
        eam = (1 - encoder_attention_mask.to(dtype)) * -10000.0
        eam = eam.unsqueeze(1)
    else:
        eam = encoder_attention_mask
    ehs_rgb = self.caption_projection(encoder_hidden_states).view(B, -1, h_rgb.size(-1))
    ehs_lidar = None
    if not rgb_only:
        ehs_lidar = lidar.caption_projection(encoder_hidden_states).view(B, -1, h_lidar.size(-1))
    # ONE caption per clip for the whole ring (the dataset's decision) -> repeat it per camera, on
    # whichever branch carries the ring. A single-view branch stays at batch B with the ORIGINAL mask.
    eam_rgb = eam
    if multi_cam:
        ehs_rgb = ehs_rgb.repeat_interleave(n_cams, dim=0)
        if eam is not None and torch.is_tensor(eam):
            eam_rgb = eam.repeat_interleave(n_cams, dim=0)
    eam_lidar = eam
    if fold_l and not rgb_only:
        ehs_lidar = ehs_lidar.repeat_interleave(n_cams_l, dim=0)
        if eam is not None and torch.is_tensor(eam):
            eam_lidar = eam.repeat_interleave(n_cams_l, dim=0)

    # --- RGB-branch raxel conditioning (ada), RGB ONLY ----------------------
    shared_raxel = None
    if getattr(self, "_dual_inject_raxel", False) and raxel_context is not None:
        shared_raxel = self.shared_raxel_swiglu(raxel_context)
        if multi_cam:
            shared_raxel = _split_cams_tokenwise(shared_raxel, n_cams, L_cam)

    # --- LiDAR-branch rabeam conditioning (ada), LiDAR ONLY -----------------
    shared_rabeam = None
    if not rgb_only and getattr(self, "_dual_inject_rabeam", False) and rabeam_context is not None:
        shared_rabeam = self.shared_rabeam_swiglu(rabeam_context)
        if fold_l:
            shared_rabeam = _split_cams_tokenwise(shared_rabeam, n_cams_l, L_cam_l)

    # --- inter-modal positional-encoding apply fns (built once, reused across all blocks) ----
    # Each direction is a 4-tuple (apply_q, apply_k, apply_v, apply_o). Three encodings:
    #   * ray-direction RoPE (Plan A): pure rotary on c=(d_x,d_y,d_z,tau); rotate Q/K only.
    #   * native LTX 3D RoPE (ablation): reuse each branch's self-attn rope; rotate Q/K only.
    #   * UCPE RRE (default): GTA SE(3) on Q (Pᵀ), K & V (P⁻¹), output (P) + temporal RoPE.
    # The RRE / ray-RoPE tables depend only on the rays + the grid, both constant across a
    # clip's ~50 denoising steps -> cache them (inference only; see cached_geom_fns).
    grid_key = (num_frames, height, width, lidar_num_frames, lidar_height, lidar_width, B, n_cams, n_cams_l, f_l)
    # Per-token (camera, latent frame) of the 2nd-branch ring, flat (cam, t, h, w) order. For the uniform
    # ring frame_dep_tok == latent_frame_index(...).repeat(n_cams_l), value for value.
    cam_dep_tok = frame_dep_tok = None
    if multi_cam_l and not rgb_only:
        cam_dep_tok, frame_dep_tok = ring_token_layout(
            n_cams_l, lidar_num_frames, hw_front_l, hw_other_l, device=hidden_states_lidar.device)
    if rgb_only:
        # No inter-modal cross-attn -> no PE apply-fns needed (and rays_lidar may be absent).
        fns_rgb2lidar = fns_lidar2rgb = None
    elif getattr(self, "_dual_cross_attn_ray_rope", False):
        # Plan A: rotate Q/K with the token's ray DIRECTION + latent frame index (V/output untouched).
        assert rope_interpolation_scale is not None and lidar_rope_interpolation_scale is not None, (
            "ray-RoPE needs rope_interpolation_scale on both branches (for the LTX time scaling)"
        )
        hd = self._dual_head_dim
        td = getattr(self, "_dual_ray_rope_theta_dir", 10000.0)
        # time_scale = rope_interpolation_scale[0]*patch_size_t/base_num_frames (per branch), matching LTX.
        pst, bnf = self.rope.patch_size_t, self.rope.base_num_frames
        ts_rgb = float(rope_interpolation_scale[0]) * pst / bnf
        ts_lidar = float(lidar_rope_interpolation_scale[0]) * pst / bnf

        def _build_ray_rope():
            d_rgb = rays_rgb.to(torch.float32)[..., 3:6]
            d_lidar = rays_lidar.to(torch.float32)[..., 3:6]
            tpos_rgb = latent_frame_index(num_frames, height, width).to(h_rgb.device)
            if multi_cam:  # tiled across cameras, like the RRE path below
                tpos_rgb = tpos_rgb.repeat(n_cams)
            tpos_rgb = tpos_rgb[None].expand(B, -1)
            tpos_lidar = latent_frame_index(lidar_num_frames, lidar_height, lidar_width).to(h_lidar.device)
            if multi_cam_l:
                tpos_lidar = frame_dep_tok.to(tpos_lidar.dtype)
            tpos_lidar = tpos_lidar[None].expand(B, -1)
            # pair builder: each branch's cos/sin built once and wired into BOTH directions.
            return make_ray_rope_apply_fns_pair(
                d_rgb, tpos_rgb, d_lidar, tpos_lidar, hd,
                time_scale_a=ts_rgb, time_scale_b=ts_lidar, theta_dir=td)

        fns_rgb2lidar, fns_lidar2rgb = cached_geom_fns(
            self, "_dual_ray_rope_cache", grid_key + (hd, td, ts_rgb, ts_lidar),
            (rays_rgb, rays_lidar), _build_ray_rope)
    elif getattr(self, "_dual_cross_attn_rope", False):
        assert not (multi_cam or multi_cam_l), (
            "cross_attn_rope (native LTX 3D RoPE in the inter-modal cross-attn) + multi-camera is not "
            "implemented: rope_rgb is built on the PER-CAMERA grid at batch B*n_cams, while the "
            "inter-modal query set is all n_cams*L_cam tokens at batch B — the tables do not line up. "
            "Use the default RRE (or cross_attn_ray_rope) for the 6-camera ring."
        )
        # Q on the query branch's grid, K on the kv branch's grid; V/output untouched.
        # Not cached: this path only closes over rope_rgb/rope_lidar, which the self-attn
        # already built this forward -> make_rope_apply_fns does no tensor work.
        fns_rgb2lidar = make_rope_apply_fns(rope_rgb, rope_lidar)   # RGB queries, LiDAR keys
        fns_lidar2rgb = make_rope_apply_fns(rope_lidar, rope_rgb)   # LiDAR queries, RGB keys
    else:
        hd, gd = self._dual_head_dim, self._dual_rre_geom_dim

        def _build_rre():
            # multi-cam: the RGB query set is all n_cams*L_cam tokens, so the latent-frame schedule
            # is TILED across cameras (the 6 views are time-synchronised by construction — that is
            # what the CAM_FRONT-anchored extraction guarantees).
            tpos_rgb = latent_frame_index(num_frames, height, width).to(h_rgb.device)
            if multi_cam:
                tpos_rgb = tpos_rgb.repeat(n_cams)
            tpos_rgb = tpos_rgb[None].expand(B, -1)
            tpos_lidar = latent_frame_index(lidar_num_frames, lidar_height, lidar_width).to(h_lidar.device)
            if multi_cam_l:  # the depth ring's views are time-synchronised too (same anchor)
                tpos_lidar = frame_dep_tok.to(tpos_lidar.dtype)
            tpos_lidar = tpos_lidar[None].expand(B, -1)
            # pair builder: P_rgb / P_lidar (+ their SE(3) inverses and RoPE tables) built ONCE and
            # wired into both directions -- bit-identical to two symmetric make_rre_apply_fns calls,
            # which would each rebuild both branches' tables.
            (aq_rgb, akv_lidar, ao_rgb), (aq_lidar, akv_rgb, ao_lidar) = make_rre_apply_fns_pair(
                rays_rgb.to(torch.float32), tpos_rgb, rays_lidar.to(torch.float32), tpos_lidar,
                hd, geom_dim=gd)
            # RRE applies the SAME transform (P⁻¹) to K and V -> pass akv_* as both apply_k and apply_v.
            return ((aq_rgb, akv_lidar, akv_lidar, ao_rgb), (aq_lidar, akv_rgb, akv_rgb, ao_lidar))

        fns_rgb2lidar, fns_lidar2rgb = cached_geom_fns(
            self, "_dual_rre_cache", grid_key + (hd, gd), (rays_rgb, rays_lidar), _build_rre)

    # --- inter-CAMERA self-attn PE (multi-cam only) --------------------------
    # Same RRE family as the inter-modal cross-attn, on the per-latent-frame token groups. The RRE is
    # NOT optional here: LTX's native 3D RoPE is indexed by (f,h,w), so two cameras' tokens at the same
    # pixel would get the IDENTICAL positional encoding and the pass would be structurally blind to
    # which view is speaking. The rays (ego-0 frame, shared world-up basis) are what distinguishes them.
    hw_cam = height * width
    hw_cam_l = lidar_height * lidar_width
    hd_c = self._dual_head_dim
    gd_c = self._dual_inter_cam_rre_geom_dim

    def _inter_cam_rre_builder(rays, n, t_lat, hw):
        def _build():
            rays_g = _cams_to_frame_groups(rays.to(torch.float32).reshape(B * n, t_lat * hw, 6), n, t_lat, hw)
            # Every token of a group sits on the same latent frame -> tpos is constant per group
            # (== latent_frame_index reshaped the same way; pinned in the self-check). The temporal
            # RRE channels then apply the same rotation to Q and K and cancel in the dot product,
            # degenerating to plain content matching -- appearance matching across views, not dead
            # channels. That is why geom_dim stays at the default head_dim//2.
            tpos_g = torch.arange(t_lat, device=rays.device, dtype=torch.float32)
            tpos_g = tpos_g.view(1, t_lat, 1).expand(B, t_lat, n * hw).reshape(B * t_lat, n * hw)
            aq, akv, ao = make_rre_self_apply_fns(rays_g, tpos_g, hd_c, geom_dim=gd_c)
            # RRE applies the SAME transform (P⁻¹) to K and V.
            return (aq, akv, akv, ao)
        return _build

    fns_inter_cam = None
    mask_inter_cam = blocks_inter_cam = None
    time_radius = getattr(self, "_dual_rgb_inter_cam_time_radius", 0)
    if multi_cam and time_radius:
        # Keep each key's own ray/pose and absolute latent time before gathering windows.
        def _build_temporal_rre():
            rays = rays_rgb.to(torch.float32).reshape(B, n_cams * num_frames * hw_cam, 6)
            times = torch.arange(num_frames, device=rays.device, dtype=torch.float32)
            times = times.repeat_interleave(hw_cam).repeat(n_cams).expand(B, -1)
            aq, akv, ao = make_rre_self_apply_fns(rays, times, hd_c, geom_dim=gd_c)
            return aq, akv, akv, ao
        fns_inter_cam = cached_geom_fns(
            self, "_inter_cam_temporal_rre_cache", grid_key + (n_cams, hd_c, gd_c),
            (rays_rgb,), _build_temporal_rre)
        nb_rgb = self._dual_rgb_inter_cam_neighbors
        blocks_inter_cam = _cached_struct(
            self, "_inter_cam_temporal_blocks_cache",
            (n_cams, num_frames, hw_cam, nb_rgb, time_radius, str(h_rgb.device)),
            lambda: ring_temporal_neighbour_blocks(
                n_cams, num_frames, hw_cam, nb_rgb, time_radius, device=h_rgb.device))
    elif multi_cam:
        fns_inter_cam = cached_geom_fns(
            self, "_inter_cam_rre_cache", grid_key + (n_cams, hd_c, gd_c), (rays_rgb,),
            _inter_cam_rre_builder(rays_rgb, n_cams, num_frames, hw_cam))
        # RGB ring neighbours (user design, 2026-09-18): a view only attends to itself and the two
        # views adjacent to it on the ring. None (the default) = every view sees every view, the
        # dense pass, byte-identical to a model built without this feature.
        nb_rgb = getattr(self, "_dual_rgb_inter_cam_neighbors", None)
        nb_key = (n_cams, hw_cam, nb_rgb, str(h_rgb.device))
        if getattr(self, "_dual_ring_local_impl", "fast") == "blocks":
            # Index groups: half the pairs, but each camera's group copies its three neighbours' K/V.
            blocks_inter_cam = _cached_struct(
                self, "_inter_cam_blocks_cache", nb_key,
                lambda: ring_neighbour_blocks(n_cams, hw_cam, nb_rgb, device=h_rgb.device))
        else:
            # Default ("fast"): a boolean mask on the latent-frame group, which is ALREADY the layout
            # the pass runs in — so the restriction costs no copy at all. It computes the full group's
            # pairs and discards half, but on a 2016-token group that is cheaper than duplicating K/V.
            mask_inter_cam = _cached_struct(
                self, "_inter_cam_mask_cache", nb_key,
                lambda: ring_neighbour_mask(n_cams, hw_cam, nb_rgb, device=h_rgb.device))
    # The 2nd branch's ring: same RRE family on its own rays, plus the ring-NEIGHBOUR mask (the depth
    # ring's views only see their adjacent views; None = all views, i.e. the RGB ring's behaviour).
    fns_inter_cam_l = mask_inter_cam_l = None
    perm_l = inv_perm_l = None
    group_l = 0
    if hetero_l and not rgb_only:
        # Views of different sizes: the latent-frame groups come from an index permutation.
        perm_l, inv_perm_l, group_l, cam_in_group_l = ring_frame_group_perm(
            n_cams_l, lidar_num_frames, hw_front_l, hw_other_l, device=h_lidar.device)

        def _build_inter_cam_hetero():
            rays_g = rays_lidar.to(torch.float32)[:, perm_l].reshape(B * lidar_num_frames, group_l, 6)
            tpos_g = torch.arange(lidar_num_frames, device=rays_lidar.device, dtype=torch.float32)
            tpos_g = tpos_g.view(1, -1, 1).expand(B, lidar_num_frames, group_l).reshape(B * lidar_num_frames, group_l)
            aq, akv, ao = make_rre_self_apply_fns(rays_g, tpos_g, hd_c, geom_dim=gd_c)
            return (aq, akv, akv, ao)

        fns_inter_cam_l = cached_geom_fns(
            self, "_inter_cam_rre_cache_lidar", grid_key + (n_cams_l, hd_c, gd_c), (rays_lidar,),
            _build_inter_cam_hetero)
        mask_inter_cam_l = ring_neighbour_mask_tokens(
            cam_in_group_l, n_cams_l, getattr(self, "_dual_lidar_inter_cam_neighbors", None))
    elif multi_cam_l and not rgb_only:
        fns_inter_cam_l = cached_geom_fns(
            self, "_inter_cam_rre_cache_lidar", grid_key + (n_cams_l, hd_c, gd_c), (rays_lidar,),
            _inter_cam_rre_builder(rays_lidar, n_cams_l, lidar_num_frames, hw_cam_l))
        mask_inter_cam_l = ring_neighbour_mask(
            n_cams_l, hw_cam_l, getattr(self, "_dual_lidar_inter_cam_neighbors", None), device=h_lidar.device)

    # Inter-MODAL cross-attn connectivity (user design, 2026-09-12): the front camera keeps full
    # cross-attn, the other depth-ring views are restricted to the SAME latent frame. Run as groups of
    # (query, key) indices so only the allowed pairs are computed and SDPA keeps its flash kernel; the
    # "mask" implementation (every pair computed, then masked) is the reference for the CPU gates only.
    # Orthogonal to the inter-camera self-attn mask above (depth<->depth; this one is RGB<->depth).
    # None (default) -> the existing dense cross-attn, byte-identical.
    mask_rgb2lidar = mask_lidar2rgb = blocks_rgb2lidar = blocks_lidar2rgb = None
    frames_rgb2lidar = frames_lidar2rgb = None
    # Angular-sector cross-attn of the RGB ring (user design, 2026-09-18): an RGB token of camera c
    # reads only the LiDAR tokens of its OWN latent frame whose azimuth column lies in c's field of
    # view, and a LiDAR token reads only the cameras that see its column, at its own latent frame.
    # The table lives in the buffer _dual_camera_sector_table, frozen from the calibration by
    # src.camera_sectors (see the patch kwarg camera_sector_cross_attn).
    if multi_cam and not rgb_only and getattr(self, "_dual_camera_sector_cross_attn", False):
        cam_col = self._dual_camera_sector_table.to(h_rgb.device)
        assert cam_col.shape == (n_cams, lidar_width), (
            f"camera sector table {tuple(cam_col.shape)} does not match this forward's "
            f"{n_cams} cameras x {lidar_width} LiDAR latent columns")
        assert num_frames == lidar_num_frames, (
            f"the angular-sector cross-attn pairs tokens by latent frame, so the two branches must "
            f"share that axis (rgb {num_frames} vs lidar {lidar_num_frames})")
        sector_args = (cam_col, n_cams, num_frames, hw_cam, lidar_height, lidar_width)
        sector_key = (n_cams, num_frames, hw_cam, lidar_height, lidar_width, str(h_rgb.device))
        impl = getattr(self, "_dual_ring_local_impl", "fast")
        if impl == "mask":
            mask_rgb2lidar, mask_lidar2rgb = _cached_struct(
                self, "_sector_mask_cache", sector_key, lambda: camera_sector_token_masks(*sector_args))
        elif impl == "blocks":
            blocks_rgb2lidar, blocks_lidar2rgb = _cached_struct(
                self, "_sector_blocks_cache", sector_key, lambda: camera_sector_blocks(*sector_args))
        else:
            # Default: the frame-major layout. Measured on 8xA100 (smokes 5077811 vs the rewrite),
            # the index-group version was SLOWER than the dense ring despite computing 8x fewer
            # pairs — it copies Q/K/V once per group, eighteen times per block, twice under gradient
            # checkpointing. Here each stream is regrouped by latent frame with ONE contiguous copy,
            # and each direction is a single attention over 1/T of the keys.
            fm = _cached_struct(
                self, "_sector_frames_cache", sector_key,
                lambda: camera_sector_frame_mask(cam_col, hw_cam, lidar_height, lidar_width))
            hw_lid = lidar_height * lidar_width
            frames_rgb2lidar = (n_cams, hw_cam, 1, hw_lid, num_frames, fm[None, None])
            frames_lidar2rgb = (1, hw_lid, n_cams, hw_cam, num_frames, fm.transpose(0, 1)[None, None])
    if multi_cam_l and not rgb_only and getattr(self, "_dual_lidar_cross_attn_front_local_time", False):
        frame_rgb_tok = torch.arange(num_frames, device=h_rgb.device).repeat_interleave(height * width)
        if getattr(self, "_dual_front_local_impl", "blocks") == "mask":
            mask_rgb2lidar, mask_lidar2rgb = front_camera_local_time_masks(frame_rgb_tok, cam_dep_tok, frame_dep_tok)
        else:
            blocks_rgb2lidar, blocks_lidar2rgb = front_camera_local_time_blocks(
                frame_rgb_tok, cam_dep_tok, frame_dep_tok, num_frames)

    def dual_step(rgb_blk, lidar_blk, h_rgb, h_lidar):
        # (1) LTX self-attn -- INTRA-camera under multi_cam (cameras are in the batch dim).
        h_rgb_s, mlp_rgb = _self_attn(rgb_blk, h_rgb, temb_rgb, rope_rgb, shared_raxel)
        # (2) inter-CAMERA self-attn over the configured latent-time window.
        if multi_cam:
            h_rgb_s = h_rgb_s + _inter_cam(
                rgb_blk, h_rgb_s, temb_rgb, fns_inter_cam, n_cams, num_frames, hw_cam,
                mask_inter_cam, blocks_inter_cam, time_radius=time_radius)
        if rgb_only:
            # RGB->LiDAR cross-attn = identity, LiDAR branch skipped (h_lidar passed through).
            h_rgb_o = _text_and_ffn(rgb_blk, h_rgb_s, ehs_rgb, eam_rgb, *mlp_rgb)
            return h_rgb_o, h_lidar
        # (1') 2nd-branch LTX self-attn -- INTRA-camera under a depth ring (cameras in the batch dim),
        # (2') then its inter-camera pass on each latent frame, restricted to the ring neighbours.
        h_lidar_s, mlp_lidar = _self_attn(lidar_blk, h_lidar, temb_lidar, rope_lidar, None, shared_rabeam,
                                          attn1_fn=attn1_fn_lidar)
        if hetero_l:
            h_lidar_s = h_lidar_s + _inter_cam_flat(
                lidar_blk, h_lidar_s, temb_lidar, fns_inter_cam_l, perm_l, inv_perm_l, lidar_num_frames,
                group_l, mask_inter_cam_l)
        elif multi_cam_l:
            h_lidar_s = h_lidar_s + _inter_cam(
                lidar_blk, h_lidar_s, temb_lidar, fns_inter_cam_l, n_cams_l, lidar_num_frames, hw_cam_l,
                mask_inter_cam_l)
        # (3) inter-modal cross-attn: both read the POST-self-attn snapshots (parallel update).
        # Cameras come back OUT of the batch dim here, on both branches: each direction sees all the
        # other branch's views at once (a single 360° LiDAR sees the 6 RGB views; the front RGB sees
        # the 6 depth views and each depth view sees the front RGB). Their rays share ego-0.
        h_rgb_q = h_rgb_s.reshape(B, n_cams * L_cam, -1) if multi_cam else h_rgb_s
        h_lidar_q = h_lidar_s.reshape(B, n_cams_l * L_cam_l, -1) if fold_l else h_lidar_s
        if drop_rgb_ca:
            h_rgb_i = h_rgb_q  # ablation: RGB no longer reads LiDAR (RGB-branch cross-attn = identity)
        else:
            h_rgb_i = h_rgb_q + _gated_inter(
                rgb_blk.inter_cross_attn, h_rgb_q, h_lidar_q, fns_rgb2lidar, keep_rgb_reads,
                attn_mask=mask_rgb2lidar, blocks=blocks_rgb2lidar, frames=frames_rgb2lidar)
        h_lidar_i = h_lidar_q + _gated_inter(
            lidar_blk.inter_cross_attn, h_lidar_q, h_rgb_q, fns_lidar2rgb, keep_lidar_reads,
            attn_mask=mask_lidar2rgb, blocks=blocks_lidar2rgb, frames=frames_lidar2rgb)
        if multi_cam:
            h_rgb_i = h_rgb_i.reshape(B_cam, L_cam, -1)
        if fold_l:
            h_lidar_i = h_lidar_i.reshape(B_cam_l, L_cam_l, -1)
        # (4) text cross-attn + FFN, per camera again.
        h_rgb_o = _text_and_ffn(rgb_blk, h_rgb_i, ehs_rgb, eam_rgb, *mlp_rgb)
        h_lidar_o = _text_and_ffn(lidar_blk, h_lidar_i, ehs_lidar, eam_lidar, *mlp_lidar)
        return h_rgb_o, h_lidar_o


    use_ckpt = torch.is_grad_enabled() and getattr(self, "gradient_checkpointing", False)
    for i, (rgb_blk, lidar_blk) in enumerate(zip(self.transformer_blocks, lidar.transformer_blocks)):
        if use_ckpt:
            h_rgb, h_lidar = self._gradient_checkpointing_func(dual_step, rgb_blk, lidar_blk, h_rgb, h_lidar)
        else:
            h_rgb, h_lidar = dual_step(rgb_blk, lidar_blk, h_rgb, h_lidar)


    # --- per-branch final norm + proj_out -----------------------------------
    def _finalize(branch, h, emb):
        ss = branch.scale_shift_table[None, None] + emb[:, :, None]
        shift, scale = ss[:, :, 0], ss[:, :, 1]
        h = branch.norm_out(h)
        h = h * (1 + scale) + shift
        return branch.proj_out(h)

    out_rgb = _finalize(self, h_rgb, emb_rgb)
    out_lidar = (
        hidden_states_lidar.new_zeros((*hidden_states_lidar.shape[:-1], lidar.config.out_channels))
        if rgb_only else _finalize(lidar, h_lidar, emb_lidar)
    )
    if multi_cam:  # unfold the cameras back into the token axis, canonical (cam, t, h, w) order
        out_rgb = out_rgb.reshape(B, n_cams * L_cam, out_rgb.size(-1))
    if fold_l:
        out_lidar = out_lidar.reshape(B, n_cams_l * L_cam_l, out_lidar.size(-1))

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (out_rgb, out_lidar)
    return {"rgb": out_rgb, "lidar": out_lidar}


def patch_transformer_for_dual_branch(
    transformer: nn.Module,
    rre_geom_dim: Optional[int] = None,
    inject_raxel: bool = True,
    raxel_dim: int = 128,
    raxel_hidden_dim: int = 2048,
    raxel_shared_dim: int = 768,
    inject_rabeam: bool = False,
    rabeam_dim: int = 128,
    rabeam_hidden_dim: int = 2048,
    rabeam_shared_dim: int = 768,
    cross_attn_rope: bool = False,
    cross_attn_ray_rope: bool = False,
    ray_rope_theta_dir: float = 10000.0,
    drop_rgb_cross_attn: bool = False,
    modality_drop_mode: str = "null_token",
    qk_norm: bool = False,
    cross_attn_gate: bool = False,
    cross_attn_lg_rope: bool = False,
    num_cameras: int = 1,
    inter_cam_rre_geom_dim: Optional[int] = None,
    rgb_inter_cam_neighbors: Optional[int] = None,
    camera_sector_cross_attn: bool = False,
    cameras: Optional[tuple[str, ...]] = None,
    lidar_latent_width: int = 32,
    num_cameras_lidar: int = 1,
    lidar_inter_cam_neighbors: Optional[int] = None,
    lidar_cross_attn_front_local_time: bool = False,
    lidar_other_views_downsample: int = 1,
    rgb_inter_cam_time_radius: int = 0,
    rgb_inter_cam_gate_init: float = 0.0,
) -> nn.Module:
    """Build the LiDAR branch, attach inter-modal cross-attn to both branches (+ RGB raxel ada),
    and rewire ``transformer.forward`` for dual-branch RGB+LiDAR diffusion.

    ``transformer`` is the loaded ``LTXVideoTransformer3DModel`` (= the RGB branch). The LiDAR
    branch is a ``copy.deepcopy`` attached as ``transformer.lidar_branch`` so one ``add_adapter``
    LoRA-wraps both. ``rre_geom_dim`` (default head_dim//2, must be divisible by 4) is the number
    of per-head channels carrying the ray-geometry rotation; the rest carry temporal RoPE.

    The inter-modal positional encoding is one of three (the module structure / save-load /
    base-tie / LoRA are identical for all three — only the per-forward transforms differ):
      * default = UCPE RRE (GTA SE(3) on Q/K/V + output transform + temporal RoPE).
      * ``cross_attn_rope`` (ABLATION) = LTX's native 3D RoPE (the same ``image_rotary_emb``
        self-attention uses), Q/K only; ``rre_geom_dim`` and the ray geometry are unused.
      * ``cross_attn_ray_rope`` (Plan A) = a PURE rotary on ``c=(d_x,d_y,d_z,tau)`` (3 unit
        ray-direction components + latent frame index), Q/K only — drops RRE's SE(3) frame and
        V/output transform; ``ray_rope_theta_dir`` is the direction-axis bank base (default = the
        time theta=10000). ``rre_geom_dim`` is unused; the ray geometry (directions) IS used.
    ``cross_attn_rope`` and ``cross_attn_ray_rope`` are mutually exclusive.

    ``drop_rgb_cross_attn`` (ABLATION, orthogonal to the PE choice): if True, the RGB-branch
    inter-modal cross-attn is the IDENTITY (``h_rgb_i = h_rgb_s``) — the RGB branch no longer reads
    the LiDAR branch, while the LiDAR branch still reads RGB (``h_lidar_i`` unchanged). The
    RGB-branch ``inter_cross_attn`` modules are still instantiated (so save/load stay strict) but
    should be FROZEN by the caller (they get no gradient); the forward just skips calling them.

    ``modality_drop_mode`` selects how the per-sample ``rgb_drop_mask`` / ``lidar_drop_mask``
    forward kwargs mask a stream:
      * ``"null_token"`` (default, legacy) — the masked stream's INPUT latent is replaced by its
        learned null (``rgb_null`` / ``lidar_null``) before ``proj_in``: the modality is destroyed
        for everyone, its own branch included (so the caller excludes it from that loss).
      * ``"cross_attn_identity"`` — the masked stream keeps its real noisy latent and is still
        generated (its loss counts); only the HEALTHY branch's inter-modal cross-attn TOWARDS it
        becomes the identity for that sample (``lidar_drop`` -> RGB-branch CA = identity;
        ``rgb_drop`` -> LiDAR-branch CA = identity), the masked branch still reading the healthy
        one. ``rgb_null`` / ``lidar_null`` are then never touched -> the caller must FREEZE them
        (they stay instantiated so save/load remain strict). Per-sample, both-directions
        counterpart of ``drop_rgb_cross_attn`` (mutually exclusive with it).

    ``qk_norm`` / ``cross_attn_gate`` (both default False, orthogonal to everything above) add,
    to every inter-modal cross-attn: a per-Q/K RMSNorm across heads (LTX's
    ``rms_norm_across_heads``, identity init) and a ReZero scalar residual gate ``tanh(alpha)``
    (``alpha`` zero-init). Warm-start is preserved for either. Both add tensors to
    ``inter_cross_attn.state_dict()`` -> they are saved/loaded by ``save/load_dual_branch_modules``
    and detected from the checkpoint by ``dual_modules_injection_flags`` (so inference rebuilds the
    matching module), and both fall under the existing ``inter_cross_attn`` trainable marker.
    ⚠️ With ``cross_attn_gate`` the ``to_out`` uses its STANDARD init (see ``InterModalCrossAttention``).

    ``num_cameras`` > 1 turns on the **multi-camera ring**: the RGB stream carries that many camera
    views concatenated in the token axis (canonical order ``(cam, t, h, w)``), LTX's own self-attn
    becomes intra-camera (cameras folded into the batch dim), and a NEW
    :class:`InterCamSelfAttention` per RGB block lets the views at one latent frame attend to each
    other, gated by ``tanh(inter_cam_gate(temb))`` (zero-init -> exact warm-start). Its base weights
    are warm-started from that block's ``attn1``, stay frozen, and are tied back onto ``attn1`` by
    :func:`tie_inter_cam_frozen_base`; PEFT LoRA-wraps them like any other attention.
    ``inter_cam_rre_geom_dim`` (default = ``rre_geom_dim``'s default, ``head_dim//2``) is that
    module's RRE geometry/temporal channel split.

    ``rgb_inter_cam_time_radius`` extends RGB ring attention to a clipped latent-time window
    (1 = t-1, t, t+1), with the same spatial neighbours at each time. Default 0 preserves the
    frame-group implementation. ``rgb_inter_cam_gate_init`` sets the effective initial RGB
    gate via W=0, b=atanh(value); default 0 preserves the exact warm start. Learned gate weights
    in a ring checkpoint override this initialization on resume.

    Two options restrict that ring to its geometry (user design, 2026-09-18, the run
    ``..._vae_v2_ring6_local``); both default off, so a model built without them is byte-identical to
    the original all-views ring:

    * ``rgb_inter_cam_neighbors`` = k restricts the inter-camera self-attn to the views at most k
      steps away on the ring (k = 1: a view sees itself and its two adjacent views, at the same
      latent frame). Run as index groups, so only the allowed pairs are computed
      (:func:`ring_neighbour_blocks`).
    * ``camera_sector_cross_attn`` restricts the INTER-MODAL cross-attn, in both directions, to
      tokens that look at the same part of the world: an RGB token of camera c reads only the LiDAR
      tokens of its own latent frame whose azimuth column lies in c's field of view, and a LiDAR
      token reads only the cameras that see its column, at its own latent frame. The camera-to-column
      table is frozen from the nuScenes calibration by :mod:`src.camera_sectors` and stored as the
      buffer ``_dual_camera_sector_table``; ``cameras`` (the run's ``data.cameras``, in token order)
      and ``lidar_latent_width`` are what build it. Also run as index groups
      (:func:`camera_sector_blocks`); :func:`camera_sector_token_masks` is the gates' reference.

    ``num_cameras_lidar`` > 1 is the same construction on the **2nd branch**, for when it generates a
    per-camera modality over the ring (the OccAny+ depth of the 6 views, ``..._joint_rgb_depth_ring6``):
    its tokens carry that many views in ``(cam, t, h, w)`` order, its LTX self-attn becomes
    intra-camera, and each of its blocks gets an :class:`InterCamSelfAttention` + timestep gate
    (warm-started from that block's ``attn1``, same RRE split). ``lidar_inter_cam_neighbors`` restricts
    that pass to the ring NEIGHBOURS: 1 = each view sees itself and its two adjacent views at the same
    latent frame (the user's design, 2026-09-11); None = all views. Independent of ``num_cameras``
    (the RGB branch may stay the single front camera).

    ``lidar_cross_attn_front_local_time`` (user design, 2026-09-12; requires ``num_cameras_lidar > 1``
    and ``num_cameras == 1``, i.e. the RGB branch stays the single front camera) restricts the
    INTER-MODAL cross-attn's connectivity instead of the inter-camera self-attn's: the front depth
    view keeps dense cross-attention with RGB over the whole clip (unchanged), but the other
    ``num_cameras_lidar - 1`` views may only exchange information with RGB tokens AT THE SAME LATENT
    FRAME. Same module and weights, called both directions as usual — only the SDPA ``attn_mask``
    changes (see :func:`front_camera_local_time_blocks`); default False -> dense cross-attn, unchanged.

    ``lidar_other_views_downsample`` = f > 1 (user decision, 2026-09-12; requires ``num_cameras_lidar > 1``
    and ``num_cameras == 1``) puts every 2nd-branch view except the front (camera 0) on a latent grid
    reduced by f in height and width, to cut the token count: the front keeps ``lidar_height x
    lidar_width``, the others are ``(H/f) x (W/f)``, same latent frames. No weight changes; the branch
    stays flat and only its three camera-structured ops split it (see the forward). 1 = uniform ring.
    """
    assert modality_drop_mode in ("null_token", "cross_attn_identity"), (
        f"modality_drop_mode must be 'null_token' or 'cross_attn_identity' (got {modality_drop_mode!r})"
    )
    assert not (modality_drop_mode == "cross_attn_identity" and drop_rgb_cross_attn), (
        "modality_drop_mode='cross_attn_identity' is incompatible with drop_rgb_cross_attn "
        "(the RGB-branch cross-attn is already the identity at every step)"
    )
    if cross_attn_lg_rope:
        raise ValueError("This checkpoint architecture is unsupported by JoLI.")
    n_pe = int(cross_attn_rope) + int(cross_attn_ray_rope)
    assert n_pe <= 1, (
        "cross_attn_rope / cross_attn_ray_rope are mutually exclusive "
        "inter-modal encodings (pick at most one)"
    )
    heads = transformer.config.num_attention_heads
    head_dim = transformer.config.attention_head_dim
    D = heads * head_dim
    if rre_geom_dim is None:
        rre_geom_dim = head_dim // 2
    if not (cross_attn_rope or cross_attn_ray_rope):  # rre_geom_dim is meaningless in the RoPE/ray-RoPE modes
        assert rre_geom_dim % 4 == 0, f"rre_geom_dim {rre_geom_dim} must be divisible by 4"
        assert (head_dim - rre_geom_dim) % 2 == 0, "RoPE channels (head_dim - rre_geom_dim) must be even"
    num_cameras = int(num_cameras)
    assert num_cameras >= 1, f"num_cameras must be >= 1 (got {num_cameras})"
    num_cameras_lidar = int(num_cameras_lidar)
    assert num_cameras_lidar >= 1, f"num_cameras_lidar must be >= 1 (got {num_cameras_lidar})"
    if lidar_inter_cam_neighbors is not None:
        lidar_inter_cam_neighbors = int(lidar_inter_cam_neighbors)
        assert lidar_inter_cam_neighbors >= 1, (
            f"lidar_inter_cam_neighbors must be >= 1 or None (got {lidar_inter_cam_neighbors})")
    lidar_other_views_downsample = int(lidar_other_views_downsample)
    assert lidar_other_views_downsample >= 1, (
        f"lidar_other_views_downsample must be >= 1 (got {lidar_other_views_downsample})")
    if lidar_other_views_downsample > 1:
        assert num_cameras_lidar > 1 and num_cameras == 1, (
            "lidar_other_views_downsample > 1 needs a 2nd-branch ring (num_cameras_lidar > 1) next to a "
            "single-view (front) RGB branch (num_cameras == 1): the front view keeps the full grid.")
    if lidar_cross_attn_front_local_time:
        assert num_cameras_lidar > 1, (
            "lidar_cross_attn_front_local_time needs num_cameras_lidar > 1 (a single-view 2nd branch "
            "has no 'other views' to restrict)."
        )
        assert num_cameras == 1, (
            "lidar_cross_attn_front_local_time assumes a single-view (front) RGB branch — it is not "
            "defined when num_cameras > 1 (which RGB view would be the 'front' anchor?)."
        )
    assert isinstance(rgb_inter_cam_time_radius, int) and rgb_inter_cam_time_radius >= 0
    assert 0.0 <= rgb_inter_cam_gate_init < 1.0, "RGB gate initial value must be in [0, 1)"
    assert num_cameras > 1 or (rgb_inter_cam_time_radius == 0 and rgb_inter_cam_gate_init == 0), (
        "RGB inter-camera temporal window / gate initialization require an RGB ring")
    if rgb_inter_cam_neighbors is not None:
        rgb_inter_cam_neighbors = int(rgb_inter_cam_neighbors)
        assert rgb_inter_cam_neighbors >= 1, (
            f"rgb_inter_cam_neighbors must be >= 1 or None (got {rgb_inter_cam_neighbors})")
        assert num_cameras > 1, "rgb_inter_cam_neighbors needs an RGB ring (num_cameras > 1)"
    if camera_sector_cross_attn:
        assert num_cameras > 1, (
            "camera_sector_cross_attn restricts each RGB camera to its own azimuth sector of the "
            "LiDAR, so it needs an RGB ring (num_cameras > 1).")
        assert num_cameras_lidar == 1, (
            "camera_sector_cross_attn is defined against ONE 360° LiDAR (num_cameras_lidar == 1), "
            "not against a per-camera 2nd branch.")
        assert cameras is not None and len(cameras) == num_cameras, (
            f"camera_sector_cross_attn needs the run's camera order: got cameras={cameras} for "
            f"num_cameras={num_cameras}. Pass data.cameras, in token order.")
        assert not lidar_cross_attn_front_local_time, (
            "camera_sector_cross_attn and lidar_cross_attn_front_local_time both rewire the "
            "inter-modal cross-attn; they are mutually exclusive.")
    if inter_cam_rre_geom_dim is None:
        inter_cam_rre_geom_dim = head_dim // 2
    if num_cameras > 1 or num_cameras_lidar > 1:
        assert inter_cam_rre_geom_dim % 4 == 0, (
            f"inter_cam_rre_geom_dim {inter_cam_rre_geom_dim} must be divisible by 4")
        assert (head_dim - inter_cam_rre_geom_dim) % 2 == 0, (
            "inter-cam RoPE channels (head_dim - inter_cam_rre_geom_dim) must be even")
        assert not cross_attn_rope, (
            "cross_attn_rope (native LTX RoPE in the inter-modal cross-attn) + a camera ring is not "
            "implemented (see the forward's assert)")
    dev, dt = transformer.proj_in.weight.device, transformer.proj_in.weight.dtype

    transformer._dual_heads = heads
    transformer._dual_head_dim = head_dim
    transformer._dual_rre_geom_dim = rre_geom_dim
    transformer._dual_cross_attn_rope = cross_attn_rope
    transformer._dual_cross_attn_ray_rope = cross_attn_ray_rope
    transformer._dual_ray_rope_theta_dir = ray_rope_theta_dir
    transformer._dual_drop_rgb_cross_attn = drop_rgb_cross_attn
    transformer._dual_modality_drop_mode = modality_drop_mode
    transformer._dual_qk_norm = qk_norm
    transformer._dual_cross_attn_gate = cross_attn_gate
    transformer._dual_inject_raxel = inject_raxel
    transformer._dual_inject_rabeam = inject_rabeam
    transformer._dual_num_cameras = num_cameras
    transformer._dual_inter_cam_rre_geom_dim = inter_cam_rre_geom_dim
    transformer._dual_rgb_inter_cam_neighbors = rgb_inter_cam_neighbors if num_cameras > 1 else None
    transformer._dual_rgb_inter_cam_time_radius = rgb_inter_cam_time_radius
    transformer._dual_rgb_inter_cam_gate_init = rgb_inter_cam_gate_init
    # How the ring's restrictions are COMPUTED — never what they compute. The three paths are gated
    # against each other (they agree to ~1e-7, the level of floating-point reordering), so this is a
    # kernel choice, like picking a matmul algorithm: "fast" = the latent-frame layout for the
    # cross-attn plus a boolean mask for the neighbourhood; "blocks" = index groups everywhere, which
    # keeps SDPA's flash kernel at the price of copying the keys; "mask" = every pair computed then
    # masked, the reference the CPU gates compare against. Settable by environment variable because
    # the only way to choose between them is to time them on the real GPU.
    transformer._dual_ring_local_impl = os.environ.get("LTXV_RING_LOCAL_IMPL", "fast")
    assert transformer._dual_ring_local_impl in ("fast", "blocks", "mask"), (
        f"LTXV_RING_LOCAL_IMPL must be fast/blocks/mask (got {transformer._dual_ring_local_impl!r})")
    if num_cameras > 1 and (rgb_inter_cam_neighbors is not None or camera_sector_cross_attn):
        # Printed because it is chosen by an environment variable: without this line a job silently
        # falling back to the default would only show up as a couple of percent in the step time.
        print(f"[dual] RGB ring restrictions: neighbours={rgb_inter_cam_neighbors}, "
              f"camera sectors={camera_sector_cross_attn}, computed via "
              f"'{transformer._dual_ring_local_impl}'")
    transformer._dual_camera_sector_cross_attn = camera_sector_cross_attn
    transformer._dual_cameras = tuple(cameras) if cameras is not None else None
    if camera_sector_cross_attn:
        table = camera_sector_column_mask(tuple(cameras), int(lidar_latent_width))
        transformer.register_buffer(
            "_dual_camera_sector_table", torch.from_numpy(table).to(dev), persistent=False)
    transformer._dual_num_cameras_lidar = num_cameras_lidar
    transformer._dual_lidar_inter_cam_neighbors = lidar_inter_cam_neighbors if num_cameras_lidar > 1 else None
    transformer._dual_lidar_cross_attn_front_local_time = (
        lidar_cross_attn_front_local_time if num_cameras_lidar > 1 else False)
    transformer._dual_lidar_other_views_downsample = lidar_other_views_downsample if num_cameras_lidar > 1 else 1

    # --- LiDAR branch = deepcopy of the loaded LTX (frozen base, own LoRA later) ---
    transformer.lidar_branch = copy.deepcopy(transformer)

    # --- inter-CAMERA self-attn on every block of each branch that carries a ring ---
    # Built AFTER the deepcopy on purpose: a branch without a ring must NOT carry a copy — an unused
    # module means unused parameters, which DDP / DeepSpeed reject (we do not set
    # find_unused_parameters). Warm-started from that block's attn1 (structural init: same
    # projections, but it will be fed RRE-rotated Q/K and a post-self-attn input, so it is NOT a
    # functional identity) -> the residual is gated by tanh(gate(temb)) with gate zero-init, which IS
    # the exact warm-start.
    temb_dim = transformer.transformer_blocks[0].scale_shift_table.shape[0] * D

    def _add_inter_cam(blocks, gate_init=0.0):
        for blk in blocks:
            mod = InterCamSelfAttention(D, heads, head_dim)
            mod.warm_start_from(blk.attn1)
            blk.inter_cam_attn = mod.to(device=dev, dtype=dt)
            # Weight zero; bias gives the requested effective gate (default zero = exact warm start).
            # to_out keeps its LTX weights (NOT zero-init): zero gate x zero out-proj = dead module.
            gate = nn.Linear(temb_dim, 1, bias=True)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, math.atanh(gate_init))
            blk.inter_cam_gate = gate.to(device=dev, dtype=dt)

    if num_cameras > 1:
        _add_inter_cam(transformer.transformer_blocks, rgb_inter_cam_gate_init)
    if num_cameras_lidar > 1:
        _add_inter_cam(transformer.lidar_branch.transformer_blocks)

    # --- inter-modal cross-attn on EVERY block of BOTH branches (zero-init out, or ReZero gate) ---
    for blk in transformer.transformer_blocks:
        blk.inter_cross_attn = InterModalCrossAttention(
            D, heads, head_dim, qk_norm=qk_norm, gate=cross_attn_gate).to(device=dev, dtype=dt)
    for blk in transformer.lidar_branch.transformer_blocks:
        blk.inter_cross_attn = InterModalCrossAttention(
            D, heads, head_dim, qk_norm=qk_norm, gate=cross_attn_gate).to(device=dev, dtype=dt)


    # --- RGB-branch raxel conditioning (ada mode), zero-init for warm-start ---
    if inject_raxel:
        transformer.shared_raxel_swiglu = SharedRaxelSwiGLU(
            raxel_dim, raxel_hidden_dim, raxel_shared_dim
        ).to(device=dev, dtype=dt)
        for blk in transformer.transformer_blocks:
            blk.proj_raxel_ada = RaxelAdaProj(shared_dim=raxel_shared_dim, transformer_dim=D).to(device=dev, dtype=dt)

    # --- LiDAR-branch rabeam conditioning (ada mode), zero-init for warm-start ---
    # Mirror of raxel-ada on the LiDAR branch: shared SwiGLU lives on the top transformer (for
    # save/load symmetry), per-block proj on the LiDAR-branch blocks. Same module types as raxel
    # (PluckerAdaProj/SharedPluckerSwiGLU aliases) -> excluded from LoRA the same way (their
    # submodule names don't match the LoRA target suffixes), trainable via the dual-branch markers.
    if inject_rabeam:
        transformer.shared_rabeam_swiglu = SharedRaxelSwiGLU(
            rabeam_dim, rabeam_hidden_dim, rabeam_shared_dim
        ).to(device=dev, dtype=dt)
        for blk in transformer.lidar_branch.transformer_blocks:
            blk.proj_rabeam_ada = RaxelAdaProj(shared_dim=rabeam_shared_dim, transformer_dim=D).to(device=dev, dtype=dt)

    # --- learned CFG null embeddings (zero-init) ----------------------------
    in_ch = transformer.proj_in.in_features
    transformer.register_parameter("rgb_null", nn.Parameter(torch.zeros(1, 1, in_ch, device=dev, dtype=dt)))
    transformer.register_parameter("lidar_null", nn.Parameter(torch.zeros(1, 1, in_ch, device=dev, dtype=dt)))

    transformer.forward = types.MethodType(_patched_transformer_forward_dual, transformer)
    return transformer


# --------------------------------------------------------------------------- save / load

_INTER_ATTR = "inter_cross_attn"
# Global SwiGLU modules attached to the top transformer object: raxel (RGB cond) + rabeam (LiDAR cond).
_RGB_GLOBAL_ATTRS = ("shared_raxel_swiglu", "shared_rabeam_swiglu", "lg_rope_head")
_RGB_PARAM_ATTRS = ("rgb_null", "lidar_null")
# per-block on the RGB branch. NOTE ``inter_cam_attn`` is deliberately ABSENT: its base is a frozen,
# tied copy of that block's ``attn1`` (rebuilt identically by the patch) and everything trained on it
# lives in the LoRA safetensors — only the gate is a genuinely new tensor. Same convention as not
# saving the LiDAR branch's base weights.
_RGB_BLOCK_ATTRS = ("proj_raxel_ada", "inter_cam_gate")
# per-block on the LiDAR branch; inter_cam_gate only exists there for a 2nd-branch ring (depth ring).
_LIDAR_BLOCK_ATTRS = ("proj_rabeam_ada", "lg_rope_residual", "inter_cam_gate")
# The 2nd-branch ring's STRUCTURE is not a weight: the neighbour count only lives in the forward's
# attention mask. Recording it here makes the checkpoint self-describing, so inference rebuilds the
# exact mask the run was trained with ([num_cameras_lidar, neighbors], neighbors = -1 for "all views").
_LIDAR_RING_META = "lidar_inter_cam_meta"
# Same idea for the RGB ring's own two geometric restrictions, which are likewise pure forward-pass
# structure and not weights: [num_cameras, rgb_inter_cam_neighbors (-1 = all views),
# camera_sector_cross_attn (0/1)], plus the camera ORDER as indices into
# ``camera_sectors.RING_CAMERAS`` — the order is load-bearing, since it is what the sector table and
# the ring's neighbour relation are indexed by. Absent in checkpoints saved before 2026-09-18, which
# read back as the all-views ring with a dense cross-attn (what those runs were).
_RGB_RING_META = "rgb_inter_cam_meta"
_RGB_RING_CAMERAS = "rgb_ring_cameras"
_RGB_RING_TIME_RADIUS = "rgb_inter_cam_time_radius"


def _iter_block_modules(blocks, attrs):
    for i, blk in enumerate(blocks):
        for attr in attrs:
            mod = getattr(blk, attr, None)
            if mod is not None:
                yield i, attr, mod


def save_dual_branch_modules(transformer: nn.Module, path: Path | str) -> None:
    """Save all dual-branch full-trained tensors NOT captured by ``get_peft_model_state_dict``:
    the inter-modal cross-attn (both branches), the RGB raxel-ada modules, the CFG nulls. The
    LiDAR branch's base weights are NOT saved — they equal the pretrained LTX and are reloaded
    from the base checkpoint on resume (only LoRA differs them).
    """
    state: dict[str, torch.Tensor] = {}
    for i, _attr, mod in _iter_block_modules(transformer.transformer_blocks, (_INTER_ATTR,)):
        for n, t in mod.state_dict().items():
            state[f"rgb.transformer_blocks.{i}.{_INTER_ATTR}.{n}"] = t.detach().cpu().contiguous()
    for i, _attr, mod in _iter_block_modules(transformer.lidar_branch.transformer_blocks, (_INTER_ATTR,)):
        for n, t in mod.state_dict().items():
            state[f"lidar.transformer_blocks.{i}.{_INTER_ATTR}.{n}"] = t.detach().cpu().contiguous()
    for i, attr, mod in _iter_block_modules(transformer.transformer_blocks, _RGB_BLOCK_ATTRS):
        for n, t in mod.state_dict().items():
            state[f"rgb.transformer_blocks.{i}.{attr}.{n}"] = t.detach().cpu().contiguous()
    for i, attr, mod in _iter_block_modules(transformer.lidar_branch.transformer_blocks, _LIDAR_BLOCK_ATTRS):
        for n, t in mod.state_dict().items():
            state[f"lidar.transformer_blocks.{i}.{attr}.{n}"] = t.detach().cpu().contiguous()
    for attr in _RGB_GLOBAL_ATTRS:
        mod = getattr(transformer, attr, None)
        if mod is not None:
            for n, t in mod.state_dict().items():
                state[f"{attr}.{n}"] = t.detach().cpu().contiguous()
    for attr in _RGB_PARAM_ATTRS:
        p = getattr(transformer, attr, None)
        if p is not None:
            state[attr] = p.detach().cpu().contiguous()
    n_cams_rgb = int(getattr(transformer, "_dual_num_cameras", 1))
    if n_cams_rgb > 1:
        nb_rgb = getattr(transformer, "_dual_rgb_inter_cam_neighbors", None)
        state[_RGB_RING_TIME_RADIUS] = torch.tensor(
            [getattr(transformer, "_dual_rgb_inter_cam_time_radius", 0)], dtype=torch.int64)
        state[_RGB_RING_META] = torch.tensor(
            [n_cams_rgb, -1 if nb_rgb is None else int(nb_rgb),
             int(bool(getattr(transformer, "_dual_camera_sector_cross_attn", False)))],
            dtype=torch.int64)
        cams = getattr(transformer, "_dual_cameras", None)
        if cams is not None:
            state[_RGB_RING_CAMERAS] = torch.tensor(
                [RING_CAMERAS.index(c) for c in cams], dtype=torch.int64)
    n_cams_l = int(getattr(transformer, "_dual_num_cameras_lidar", 1))
    if n_cams_l > 1:
        nb = getattr(transformer, "_dual_lidar_inter_cam_neighbors", None)
        front_local = bool(getattr(transformer, "_dual_lidar_cross_attn_front_local_time", False))
        down = int(getattr(transformer, "_dual_lidar_other_views_downsample", 1))
        # 3rd element (front_local_time) and 4th (other-views downsample) added 2026-09-12; a shorter
        # tensor is still a valid LOAD (older checkpoints): missing entries read as False / 1.
        state[_LIDAR_RING_META] = torch.tensor(
            [n_cams_l, -1 if nb is None else int(nb), int(front_local), down], dtype=torch.int64)
    if not state:
        raise RuntimeError(f"save_dual_branch_modules: empty state for {path} (not patched?).")
    from safetensors.torch import save_file
    save_file(state, str(path))


def load_dual_branch_modules(
    transformer: nn.Module, path: Path | str, allow_new_inter_cam: bool = False
) -> None:
    """Load the tensors saved by :func:`save_dual_branch_modules`.

    ``allow_new_inter_cam`` covers ONE deliberate case: warm-starting a camera-ring run from a
    single-camera checkpoint, where the inter-camera modules legitimately do not exist yet and start
    from their zero-init gate. It only downgrades that specific "no inter_cam_gate in the file" stop
    to a printed warning; a checkpoint that DOES describe a ring still has to match the model.

    Every loop below is guarded (``if sub:`` / ``_iter_block_modules`` skips absent attrs) so that a
    checkpoint may legitimately carry MORE streams than the model was patched with (e.g. ``--no_raxel``
    deliberately drops raxel). That tolerance is also a silent-failure trap: a checkpoint carrying
    ``lg_rope_head`` / ``lg_rope_residual`` loaded into a model patched WITHOUT ``cross_attn_lg_rope``
    used to drop those weights without a word and generate with the DEFAULT RRE = train/inference PE
    mismatch (video still plausible — FVD/FID near-normal — but trajectory grounding collapses:
    ADE 1.35 -> 3.08 on the dual lg_rope run, see errors.md). So we now track which keys were actually
    consumed and fail loud on an unconsumed LOAD-BEARING positional-encoding module (lg_rope), and warn
    on anything else left over.
    """
    from safetensors.torch import load_file
    state = load_file(str(path))
    consumed: set[str] = set()

    def _take(pre: str) -> dict:
        sub = {}
        for k, v in state.items():
            if k.startswith(pre):
                sub[k[len(pre):]] = v
                consumed.add(k)
        return sub

    def _load_blocks(blocks, prefix):
        for i, _attr, mod in _iter_block_modules(blocks, (_INTER_ATTR,)):
            pre = f"{prefix}.transformer_blocks.{i}.{_INTER_ATTR}."
            sub = _take(pre)
            if not sub:
                raise KeyError(f"no {_INTER_ATTR} weights for {prefix} block {i} in {path}")
            mod.load_state_dict(sub)

    _load_blocks(transformer.transformer_blocks, "rgb")
    _load_blocks(transformer.lidar_branch.transformer_blocks, "lidar")
    for i, attr, mod in _iter_block_modules(transformer.transformer_blocks, _RGB_BLOCK_ATTRS):
        sub = _take(f"rgb.transformer_blocks.{i}.{attr}.")
        if sub:
            mod.load_state_dict(sub)
    for i, attr, mod in _iter_block_modules(transformer.lidar_branch.transformer_blocks, _LIDAR_BLOCK_ATTRS):
        sub = _take(f"lidar.transformer_blocks.{i}.{attr}.")
        if sub:
            mod.load_state_dict(sub)
    for attr in _RGB_GLOBAL_ATTRS:
        mod = getattr(transformer, attr, None)
        if mod is not None:
            sub = _take(f"{attr}.")
            if sub:
                mod.load_state_dict(sub)
    for attr in _RGB_PARAM_ATTRS:
        p = getattr(transformer, attr, None)
        if p is not None and attr in state:
            with torch.no_grad():
                p.copy_(state[attr].to(device=p.device, dtype=p.dtype))
            consumed.add(attr)

    # RGB ring: the checkpoint and the patched model must agree on the camera count, the neighbour
    # restriction, the sector cross-attn and the camera ORDER. None of those are weights, so a
    # disagreement is invisible at load time and simply makes inference read a different set of
    # tokens than training did. A checkpoint saved before these options existed carries no meta and
    # is read as the all-views ring with a dense cross-attn — what those runs actually were.
    n_cams_rgb = int(getattr(transformer, "_dual_num_cameras", 1))
    has_rgb_gates = any(k.startswith("rgb.") and ".inter_cam_gate." in k for k in state)
    if n_cams_rgb > 1 and has_rgb_gates:
        ck_radius = int(state[_RGB_RING_TIME_RADIUS].item()) if _RGB_RING_TIME_RADIUS in state else 0
        model_radius = getattr(transformer, "_dual_rgb_inter_cam_time_radius", 0)
        if ck_radius != model_radius:
            raise RuntimeError(
                f"RGB ring temporal radius mismatch: checkpoint={ck_radius}, model={model_radius}. "
                "Rebuild the attention with the checkpoint's rgb_inter_cam_time_radius.")
        if _RGB_RING_TIME_RADIUS in state:
            consumed.add(_RGB_RING_TIME_RADIUS)
    if _RGB_RING_META in state and n_cams_rgb > 1:
        consumed.add(_RGB_RING_META)
        ck_n, ck_nb, ck_sector = (int(v) for v in state[_RGB_RING_META].tolist()[:3])
        nb_rgb = getattr(transformer, "_dual_rgb_inter_cam_neighbors", None)
        model_nb = -1 if nb_rgb is None else int(nb_rgb)
        model_sector = int(bool(getattr(transformer, "_dual_camera_sector_cross_attn", False)))
        if (ck_n, ck_nb, ck_sector) != (n_cams_rgb, model_nb, model_sector):
            raise RuntimeError(
                f"{path} was trained with an RGB ring of {ck_n} cameras / inter-camera "
                f"neighbours={ck_nb} (-1 = all) / camera-sector cross-attn={bool(ck_sector)}, but the "
                f"model is patched with {n_cams_rgb} / {model_nb} / {bool(model_sector)}: the "
                "attention pattern would differ from training. Patch with "
                f"num_cameras={ck_n}, rgb_inter_cam_neighbors={None if ck_nb < 0 else ck_nb}, "
                f"camera_sector_cross_attn={bool(ck_sector)} (all read from the checkpoint by "
                "dual_modules_rgb_ring_meta()).")
        if _RGB_RING_CAMERAS in state:
            consumed.add(_RGB_RING_CAMERAS)
            ck_cams = tuple(RING_CAMERAS[int(i)] for i in state[_RGB_RING_CAMERAS].tolist())
            model_cams = getattr(transformer, "_dual_cameras", None)
            if model_cams is not None and tuple(model_cams) != ck_cams:
                raise RuntimeError(
                    f"{path} was trained with the camera order {list(ck_cams)} but the model is "
                    f"patched with {list(model_cams)}. That order is what the ring's neighbour "
                    "relation and the azimuth-sector table are indexed by, so a different order "
                    "silently pairs each camera with the wrong part of the world. Set data.cameras "
                    f"to {list(ck_cams)}.")
    elif n_cams_rgb > 1 and not any(k.startswith("rgb.") and ".inter_cam_gate." in k for k in state):
        if not allow_new_inter_cam:
            raise RuntimeError(
                f"the model is patched with a {n_cams_rgb}-camera RGB ring but {path} has NO RGB "
                "inter_cam_gate: it is not a ring checkpoint. Loading it would leave every inter-camera "
                "gate at its initial value. If this is a deliberate warm "
                "start from a single-camera run, pass allow_new_inter_cam=True (config: "
                "model.load_checkpoint_new_inter_cam).")
        print(f"WARNING: warm start — {path} is a single-camera checkpoint and carries no RGB "
              f"inter_cam_gate. The {n_cams_rgb}-camera ring's inter-camera attention starts from its "
              f"configured gate={getattr(transformer, '_dual_rgb_inter_cam_gate_init', 0.0)}, "
              f"latent-time radius={getattr(transformer, '_dual_rgb_inter_cam_time_radius', 0)}.")

    # 2nd-branch ring: the checkpoint and the patched model must agree on the camera count AND the
    # neighbour mask. Both directions fail loud: a ring checkpoint in a non-ring model (the gates would
    # be dropped below), and a ring model fed a checkpoint without its gates (they would stay at their
    # zero init = six silently independent depth views).
    n_cams_l = int(getattr(transformer, "_dual_num_cameras_lidar", 1))
    if _LIDAR_RING_META in state and n_cams_l > 1:
        consumed.add(_LIDAR_RING_META)
        meta_vals = [int(v) for v in state[_LIDAR_RING_META].tolist()]
        ck_n, ck_nb = meta_vals[0], meta_vals[1]
        # 3rd element (front_local_time) is absent in checkpoints saved before 2026-09-12 -> False.
        ck_front_local = bool(meta_vals[2]) if len(meta_vals) > 2 else False
        ck_down = int(meta_vals[3]) if len(meta_vals) > 3 else 1
        model_down = int(getattr(transformer, "_dual_lidar_other_views_downsample", 1))
        if ck_down != model_down:
            raise RuntimeError(
                f"{path} was trained with lidar_other_views_downsample={ck_down} but the model is patched "
                f"with {model_down}: the side views' latent grid would differ from training. Patch with "
                f"lidar_other_views_downsample={ck_down} (read from the checkpoint by "
                "dual_modules_lidar_ring_meta()).")
        nb = getattr(transformer, "_dual_lidar_inter_cam_neighbors", None)
        model_nb = -1 if nb is None else int(nb)
        model_front_local = bool(getattr(transformer, "_dual_lidar_cross_attn_front_local_time", False))
        if (ck_n, ck_nb) != (n_cams_l, model_nb):
            raise RuntimeError(
                f"{path} was trained with a 2nd-branch ring of {ck_n} cameras / neighbours={ck_nb} "
                f"(-1 = all) but the model is patched with {n_cams_l} / {model_nb}: the inter-camera "
                f"attention mask would differ from training. Patch with num_cameras_lidar={ck_n}, "
                f"lidar_inter_cam_neighbors={None if ck_nb < 0 else ck_nb}.")
        if ck_front_local != model_front_local:
            raise RuntimeError(
                f"{path} was trained with lidar_cross_attn_front_local_time={ck_front_local} but the "
                f"model is patched with {model_front_local}: the inter-MODAL cross-attn's connectivity "
                "would differ from training (dense vs front-camera-full/others-same-time). Patch with "
                f"lidar_cross_attn_front_local_time={ck_front_local} (read from the checkpoint by "
                "dual_modules_lidar_ring_meta()).")
    if n_cams_l > 1 and not any(k.startswith("lidar.") and ".inter_cam_gate." in k for k in state):
        raise RuntimeError(
            f"the model is patched with a {n_cams_l}-camera 2nd branch but {path} has NO 2nd-branch "
            "inter_cam_gate: it is not a depth-ring checkpoint. Loading it would leave every "
            "inter-camera gate at zero (independent views, no error). Drop num_cameras_lidar.")

    leftover = sorted(set(state) - consumed)
    if leftover:
        # Group by the module name for a readable message (drop block indices / tensor names).
        groups = sorted({re.sub(r"\.\d+\.", ".*.", k).rsplit(".", 1)[0] for k in leftover})
        lg = [g for g in groups if "lg_rope" in g]
        if lg:
            raise RuntimeError(f"{path} contains unsupported positional-encoding weights: {lg}")
        # Same class of silent failure, same hard stop: an unconsumed inter_cam_gate means a
        # 6-CAMERA checkpoint is being loaded into a 1-camera model. Every block's inter-camera
        # attention would simply not exist, the ~384 inter_cam_attn LoRA tensors would be dropped by
        # diffusers with a mere warning, and the run would generate a plausible single view from a
        # model that was never trained that way.
        cam_l = [g for g in groups if g.startswith("lidar.") and "inter_cam" in g]
        cam_l += [g for g in groups if g == _LIDAR_RING_META]
        if cam_l:
            raise RuntimeError(
                f"{path} carries 2nd-BRANCH MULTI-CAMERA (depth ring) weights that were NOT loaded: "
                f"{cam_l}.\nThe model was patched WITHOUT num_cameras_lidar > 1 -> the depth branch's "
                "inter-camera attention is missing and its LoRA deltas are silently dropped (architecture "
                "MISMATCH, no error). Patch with num_cameras_lidar=<the run's value> and "
                "lidar_inter_cam_neighbors (both read from the checkpoint by "
                "dual_modules_injection_flags()['inter_cam_lidar'] / dual_modules_lidar_ring_meta()).")
        cam = [g for g in groups if "inter_cam" in g]
        if cam:
            raise RuntimeError(
                f"{path} carries MULTI-CAMERA weights that were NOT loaded: {cam}.\n"
                "The model was patched WITHOUT num_cameras > 1 -> the whole inter-camera "
                "self-attention is missing and the LoRA deltas trained on it are silently dropped "
                "(architecture MISMATCH, no error, plausible-looking video). Patch with "
                "num_cameras=<the run's value> (detected via dual_modules_injection_flags()"
                "['inter_cam']) before loading."
            )
        print(f"WARNING: {len(leftover)} tensor(s) in {path} were not loaded (model patched without "
              f"these modules): {groups}")


def dual_cross_attn_gate_profile(transformer: nn.Module) -> Optional[dict[str, list[float]]]:
    """Per-block ``tanh(alpha)`` coupling strength of the inter-modal cross-attn gate, per branch.

    Returns ``None`` if the model was not patched with ``cross_attn_gate`` (no gate params). The two
    lists (``rgb``, ``lidar``) are the learnable coupling-vs-depth profile the gate exposes — read it
    from a live model during training (log to W&B) or offline from a checkpoint (patch with
    ``cross_attn_gate=True``, ``load_dual_branch_modules``, then call this).
    """
    if not getattr(transformer, "_dual_cross_attn_gate", False):
        return None

    def _profile(blocks):
        out = []
        for blk in blocks:
            g = getattr(blk.inter_cross_attn, "gate", None)
            out.append(float(torch.tanh(g).item()) if g is not None else float("nan"))
        return out

    return {"rgb": _profile(transformer.transformer_blocks),
            "lidar": _profile(transformer.lidar_branch.transformer_blocks)}


def inter_cam_gate_profile(
    transformer: nn.Module, timesteps: tuple[float, ...] = (0.1, 0.5, 0.9), branch: str = "rgb"
) -> Optional[dict[str, list[float]]]:
    """Per-block coupling strength ``tanh(inter_cam_gate(temb(t)))`` of the inter-camera self-attn,
    evaluated at a few reference flow-matching times.

    The inter-cam gate is a FUNCTION of the timestep, not a scalar, so the interpretable observable
    is a curve per block: one list of ``num_blocks`` values per ``t``, keyed ``"t=0.10"`` etc. Log it
    during training or read it offline from a checkpoint. Returns ``None`` if the model is not
    multi-camera. (Contrast ``dual_cross_attn_gate_profile``, whose gate is a constant — on the
    ``qknorm_gate`` run it stalled near 0.005 for 30k steps, which is what this parametrisation is
    meant to unblock.) ``branch="lidar"`` reads the 2nd branch's ring instead (the depth ring), with
    that branch's own timestep embedding.
    """
    assert branch in ("rgb", "lidar"), f"branch must be 'rgb' or 'lidar' (got {branch!r})"
    if branch == "rgb":
        if getattr(transformer, "_dual_num_cameras", 1) <= 1:
            return None
        owner = transformer
    else:
        if getattr(transformer, "_dual_num_cameras_lidar", 1) <= 1:
            return None
        owner = transformer.lidar_branch
    blocks = owner.transformer_blocks
    dev = blocks[0].inter_cam_gate.weight.device
    dtype = blocks[0].inter_cam_gate.weight.dtype
    out: dict[str, list[float]] = {}
    with torch.no_grad():
        for t in timesteps:
            s = torch.tensor([t * 1000.0], device=dev)
            temb, _ = owner.time_embed(s, batch_size=1, hidden_dtype=dtype)
            temb = temb.view(1, -1, temb.size(-1))
            out[f"t={t:.2f}"] = [float(torch.tanh(blk.inter_cam_gate(temb)).mean().item()) for blk in blocks]
    return out


def dual_modules_injection_flags(path: Path | str) -> dict[str, bool]:
    """Inspect a saved dual-modules checkpoint and report which ada-conditioning streams it carries.

    Used by inference (``generate_val_dual``) to set ``inject_raxel`` / ``inject_rabeam`` from the
    checkpoint ITSELF, not from a fragile run-name string: the rabeam-only run has no
    ``proj_raxel_ada`` keys, so patching with ``inject_raxel=True`` would create empty raxel modules
    that ``load_dual_branch_modules`` leaves at zero-init (silent no-op) — or worse, a future strict
    load would raise. Patch with exactly the flags returned here, then load.
    """
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        keys = list(f.keys())
    raxel = any(".proj_raxel_ada." in k or k.startswith("shared_raxel_swiglu.") for k in keys)
    rabeam = any(".proj_rabeam_ada." in k or k.startswith("shared_rabeam_swiglu.") for k in keys)
    # QK-norm and the ReZero gate are extra tensors inside every inter_cross_attn -> self-describing
    # (mirrors raxel/rabeam): rebuild the module with exactly these flags so the strict load matches.
    qk_norm = any(k.endswith(".inter_cross_attn.norm_q.weight") for k in keys)
    gate = any(k.endswith(".inter_cross_attn.gate") for k in keys)
    lg_rope = any(".lg_rope_residual." in k or k.startswith("lg_rope_head.") for k in keys)
    # Multi-camera ring: the per-block timestep-conditioned inter-cam gate is the one NEW tensor the
    # inter-cam module contributes (its attention base is a frozen tied copy of attn1, its trainable
    # part is LoRA) -> its presence is the self-describing marker, like qk_norm / gate above. The
    # branch prefix tells WHICH branch carries the ring: "inter_cam" = the RGB ring (..._ring6),
    # "inter_cam_lidar" = the 2nd-branch ring (the depth ring, ..._joint_rgb_depth_ring6).
    inter_cam = any(k.startswith("rgb.") and ".inter_cam_gate." in k for k in keys)
    inter_cam_lidar = any(k.startswith("lidar.") and ".inter_cam_gate." in k for k in keys)
    return {"raxel": raxel, "rabeam": rabeam, "qk_norm": qk_norm, "gate": gate, "lg_rope": lg_rope,
            "inter_cam": inter_cam, "inter_cam_lidar": inter_cam_lidar}


def dual_modules_lidar_ring_meta(path: Path | str) -> Optional[tuple[int, Optional[int], bool, int]]:
    """``(num_cameras_lidar, lidar_inter_cam_neighbors, lidar_cross_attn_front_local_time,
    lidar_other_views_downsample)`` recorded in a depth-ring checkpoint, or ``None`` if the checkpoint
    has no 2nd-branch ring. Neighbours ``None`` = every view sees every view. The last two are absent
    (-> False / 1) in checkpoints saved before 2026-09-12. Inference patches with exactly these values
    (see ``save_dual_branch_modules``)."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        if _LIDAR_RING_META not in f.keys():
            return None
        vals = [int(v) for v in f.get_tensor(_LIDAR_RING_META).tolist()]
    n, nb = vals[0], vals[1]
    front_local = bool(vals[2]) if len(vals) > 2 else False
    down = int(vals[3]) if len(vals) > 3 else 1
    return n, (None if nb < 0 else nb), front_local, down


def dual_modules_rgb_time_radius(path: Path | str) -> int:
    """Read the RGB latent-time radius without loading weights; legacy checkpoints use zero."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        radius = int(f.get_tensor(_RGB_RING_TIME_RADIUS).item()) if _RGB_RING_TIME_RADIUS in f.keys() else 0
    if radius < 0:
        raise ValueError(f"Invalid RGB inter-camera time radius {radius} in {path}")
    return radius


def dual_modules_rgb_ring_meta(
    path: Path | str,
) -> Optional[tuple[int, Optional[int], bool, Optional[tuple[str, ...]]]]:
    """``(num_cameras, rgb_inter_cam_neighbors, camera_sector_cross_attn, cameras)`` recorded in an
    RGB-ring checkpoint, or ``None`` if the checkpoint has no RGB ring. Neighbours ``None`` = every
    view sees every view; ``cameras`` is the token order (``None`` in checkpoints saved before
    2026-09-18, which are all-views rings with a dense cross-attn). Inference patches with exactly
    these values (see :func:`save_dual_branch_modules`)."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        keys = f.keys()
        if _RGB_RING_META not in keys:
            return None
        vals = [int(v) for v in f.get_tensor(_RGB_RING_META).tolist()]
        cams = None
        if _RGB_RING_CAMERAS in keys:
            cams = tuple(RING_CAMERAS[int(i)] for i in f.get_tensor(_RGB_RING_CAMERAS).tolist())
    n, nb = vals[0], vals[1]
    sector = bool(vals[2]) if len(vals) > 2 else False
    return n, (None if nb < 0 else nb), sector, cams


# --------------------------------------------------------------------------- VRAM: base tying


def tie_lidar_branch_frozen_base(transformer: nn.Module) -> int:
    """Tie the LiDAR branch's frozen base weights to the RGB branch's (share one ``nn.Parameter``
    object per tensor), freeing one ~2B copy of the frozen LTX base from memory (~3.8 GB in bf16).

    Both branches start bit-identical (the ``lidar_branch`` deepcopy) and their base stays frozen
    for the whole run -- they diverge ONLY through their independent LoRA adapters and the
    inter-modal cross-attn. So pointing each LiDAR base ``nn.Parameter`` at the RGB counterpart is
    *exactly equivalent* to the two-identical-copies setup, at half the base VRAM. PEFT keeps the
    frozen weight at ``...base_layer.weight`` and adds ``lora_A``/``lora_B`` as separate params, so
    sharing ``base_layer.weight`` leaves each branch's LoRA untouched; the no-LoRA case (plain
    ``...weight``) is handled by the same name-based code path. Covers attention bases, the FFN,
    ``proj_in``/``proj_out``, norms, ``scale_shift_table`` and embeds (every frozen base tensor).

    MUST be called once the model is on its FINAL device/dtype: AFTER ``accelerator.prepare`` in the
    trainer / after the last ``.to(device, dtype)`` in inference. An earlier ``.to`` would
    re-allocate storage via ``Module._apply`` and silently undo the tie. Idempotent (re-tying an
    already-shared param is a no-op). Returns the number of bytes freed.
    """
    lidar = transformer.lidar_branch
    rgb_params = dict(transformer.named_parameters())  # keyed by the un-prefixed (RGB-relative) name
    freed_bytes = 0
    freed_count = 0
    witness = None  # (name, rgb_param) of one tied param, to assert sharing survived gc

    for name, l_param in list(lidar.named_parameters()):
        if ("lora_" in name or "inter_cross_attn" in name or "proj_rabeam_ada" in name
                or "lg_rope_residual" in name or "inter_cam_attn" in name or "inter_cam_gate" in name):
            continue
        if name not in rgb_params:
            raise KeyError(f"tie_lidar_branch_frozen_base: no RGB counterpart for lidar_branch.{name}")
        r_param = rgb_params[name]
        if l_param.data_ptr() == r_param.data_ptr():
            continue  # already tied -> idempotent
        assert l_param.shape == r_param.shape, (
            f"tie: shape mismatch {name}: lidar {tuple(l_param.shape)} vs rgb {tuple(r_param.shape)}"
        )
        assert l_param.dtype == r_param.dtype and l_param.device == r_param.device, (
            f"tie: dtype/device mismatch {name}: lidar {l_param.dtype}/{l_param.device} "
            f"vs rgb {r_param.dtype}/{r_param.device}"
        )
        assert not l_param.requires_grad, (
            f"tie: refusing to tie trainable lidar base param {name} (requires_grad=True)"
        )
        # Self-check: the two bases must still be bit-identical before we drop the lidar copy.
        assert torch.equal(l_param, r_param), f"tie: lidar/rgb base diverged at {name} -- NOT tying"

        parent_path, _, leaf = name.rpartition(".")
        parent = lidar.get_submodule(parent_path) if parent_path else lidar
        freed_bytes += l_param.numel() * l_param.element_size()
        freed_count += 1
        setattr(parent, leaf, r_param)  # drop the lidar Parameter; both modules now share one object
        if witness is None:
            witness = (name, r_param)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if witness is not None:
        name, r_param = witness
        tied = dict(lidar.named_parameters())[name]
        assert tied.data_ptr() == r_param.data_ptr(), (
            f"tie: data_ptr not shared for {name} after gc/empty_cache"
        )
    return freed_bytes


def tie_inter_cam_frozen_base(transformer: nn.Module) -> int:
    """Tie every RGB block's inter-camera attention base onto that block's ``attn1`` (one shared
    ``nn.Parameter`` per tensor), freeing one full copy of the self-attention weights (~0.88 GB at 2B).

    The inter-cam module is warm-started as an exact copy of ``attn1`` and its base is never trained
    (only the LoRA deltas and the gate are), so pointing ``inter_cam_attn.<name>`` at
    ``attn1.<name>`` is *exactly equivalent* to holding two identical copies. Names line up because
    :class:`InterCamSelfAttention` deliberately mirrors diffusers' ``Attention`` layout — including
    PEFT's ``...base_layer.weight`` once LoRA is attached, which is also why the LoRA adapters (kept
    per-module and genuinely different) are skipped.

    Same two gotchas as :func:`tie_lidar_branch_frozen_base`: call it once the model is on its FINAL
    device/dtype (an later ``.to`` re-allocates through ``Module._apply`` and silently undoes the
    aliasing), and keep the tied names out of the trainable-parameter markers. Idempotent. Returns
    the number of bytes freed.

    A 2nd-branch ring (depth ring) is tied the same way, each LiDAR-branch block's inter-cam base onto
    THAT block's ``attn1`` — which :func:`tie_lidar_branch_frozen_base` has already aliased onto the
    RGB ``attn1`` when it ran first, so all copies end up sharing one tensor.
    """
    blocks = []
    if getattr(transformer, "_dual_num_cameras", 1) > 1:
        blocks += list(transformer.transformer_blocks)
    if getattr(transformer, "_dual_num_cameras_lidar", 1) > 1:
        blocks += list(transformer.lidar_branch.transformer_blocks)
    if not blocks:
        return 0
    freed_bytes = 0
    witness = None
    for blk in blocks:
        mod = getattr(blk, "inter_cam_attn", None)
        if mod is None:
            continue
        src = dict(blk.attn1.named_parameters())
        for name, c_param in list(mod.named_parameters()):
            if "lora_" in name:
                continue  # per-module trainable delta, untied by design
            if name not in src:
                raise KeyError(f"tie_inter_cam_frozen_base: no attn1 counterpart for inter_cam_attn.{name}")
            s_param = src[name]
            if c_param.data_ptr() == s_param.data_ptr():
                continue  # already tied -> idempotent
            assert c_param.shape == s_param.shape, (
                f"tie: shape mismatch {name}: inter_cam {tuple(c_param.shape)} vs attn1 {tuple(s_param.shape)}")
            assert c_param.dtype == s_param.dtype and c_param.device == s_param.device, (
                f"tie: dtype/device mismatch {name}: inter_cam {c_param.dtype}/{c_param.device} "
                f"vs attn1 {s_param.dtype}/{s_param.device}")
            assert not c_param.requires_grad, (
                f"tie: refusing to tie trainable inter_cam base param {name} (requires_grad=True)")
            assert torch.equal(c_param, s_param), (
                f"tie: inter_cam/attn1 base diverged at {name} -- NOT tying (warm-start broken?)")
            parent_path, _, leaf = name.rpartition(".")
            parent = mod.get_submodule(parent_path) if parent_path else mod
            freed_bytes += c_param.numel() * c_param.element_size()
            setattr(parent, leaf, s_param)
            if witness is None:
                witness = (mod, name, s_param)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if witness is not None:
        mod, name, s_param = witness
        tied = dict(mod.named_parameters())[name]
        assert tied.data_ptr() == s_param.data_ptr(), f"tie: data_ptr not shared for {name} after gc"
    return freed_bytes


TEACHER_UNTIED_PARAM_SUBSTRINGS = (
    "lora_", "inter_cross_attn", "proj_raxel_ada", "proj_rabeam_ada",
    "inter_cam_gate",
)


def frozen_base_deepcopy_memo(student: nn.Module) -> dict[int, torch.Tensor]:
    """Pre-seeded ``copy.deepcopy`` memo that shares the student's frozen base with the teacher copy.

    ``Parameter.__deepcopy__`` returns ``memo[id(self)]`` when present, so seeding the memo with
    ``{id(p): p}`` for every frozen base param makes ``copy.deepcopy(student, memo)`` hand back the
    student's OWN tensor for those, and only allocate the trainable deltas. Same end state as
    deep-copying everything and calling ``tie_teacher_frozen_base`` afterwards, minus the transient
    +1 full base copy (~3.8 GB bf16) at the most memory-loaded moment of setup.

    Only ``requires_grad=False`` params are seeded: the teacher is ``requires_grad_(False)``'d right
    after the copy, which would otherwise flip the student's own params through the shared objects.
    """
    memo: dict[int, torch.Tensor] = {}
    for name, p in student.named_parameters():
        if p.requires_grad or any(s in name for s in TEACHER_UNTIED_PARAM_SUBSTRINGS):
            continue
        memo[id(p)] = p
    return memo


def tie_teacher_frozen_base(student: nn.Module, teacher: nn.Module) -> int:
    """Tie a Self-Flow EMA teacher's frozen base weights to the student's (share one object per tensor).

    The teacher is a ``copy.deepcopy`` of the patched dual-branch student; its base is bit-identical and
    stays frozen, diverging only via the EMA-updated trainable deltas (LoRA + inter-modal cross-attn +
    raxel/rabeam ada). Re-pointing every frozen base param at the student's same-named param frees the
    teacher's whole base copy (~3.8 GB bf16). Names that diverge by design (the trainable deltas, and the
    student-only ``selfflow_heads``) are skipped. MUST run with both models on their FINAL device/dtype.
    Returns bytes freed.

    With ``frozen_base_deepcopy_memo`` seeding the copy, the base comes out already shared and this is
    a backstop: every base param hits the ``data_ptr`` fast path and it returns 0 freed bytes.
    """
    skip = TEACHER_UNTIED_PARAM_SUBSTRINGS
    s_params = dict(student.named_parameters())
    freed_bytes = 0
    witness = None
    for name, t_param in list(teacher.named_parameters()):
        if any(s in name for s in skip):
            continue
        if name not in s_params:
            raise KeyError(f"tie_teacher_frozen_base: no student counterpart for {name}")
        s_param = s_params[name]
        if t_param.data_ptr() == s_param.data_ptr():
            continue
        assert t_param.shape == s_param.shape, f"tie: shape mismatch {name}"
        assert t_param.dtype == s_param.dtype and t_param.device == s_param.device, (
            f"tie: dtype/device mismatch {name}: teacher {t_param.dtype}/{t_param.device} "
            f"vs student {s_param.dtype}/{s_param.device}"
        )
        assert not t_param.requires_grad, f"tie: refusing to tie trainable teacher base param {name}"
        assert torch.equal(t_param, s_param), f"tie: teacher/student base diverged at {name} -- NOT tying"
        parent_path, _, leaf = name.rpartition(".")
        parent = teacher.get_submodule(parent_path) if parent_path else teacher
        freed_bytes += t_param.numel() * t_param.element_size()
        setattr(parent, leaf, s_param)
        if witness is None:
            witness = (name, s_param)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if witness is not None:
        name, s_param = witness
        tied = dict(teacher.named_parameters())[name]
        assert tied.data_ptr() == s_param.data_ptr(), f"tie: data_ptr not shared for {name}"
    return freed_bytes


# --------------------------------------------------------------------------- self-check
# Verifies the warm-start invariant (STRICT): at step 0 the dual forward equals TWO independent
# vanilla-LTX forwards (RGB on RGB latents at s_rgb, LiDAR on range latents at s_lidar), for any
# rays / raxel content / drop masks; that opening inter_cross_attn changes the output; save/load.
if __name__ == "__main__":
    from diffusers.models.transformers.transformer_ltx import LTXVideoTransformer3DModel

    torch.manual_seed(0)
    C = 128
    model = LTXVideoTransformer3DModel(
        in_channels=C, out_channels=C, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=16,
    ).eval()
    vanilla = copy.deepcopy(model)
    patch_transformer_for_dual_branch(model, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32)

    nf_r, h_r, w_r = 2, 3, 4
    nf_l, h_l, w_l = 2, 2, 4
    L_r, L_l = nf_r * h_r * w_r, nf_l * h_l * w_l
    B = 2
    x_rgb = torch.randn(B, L_r, C)
    x_lidar = torch.randn(B, L_l, C)
    ehs = torch.randn(B, 5, 16)
    eam = torch.ones(B, 5)
    s_rgb = torch.randint(0, 1000, (B,)).long()
    s_lidar = torch.randint(0, 1000, (B,)).long()
    rays_rgb = torch.randn(B, L_r, 6); rays_rgb[..., 3:6] = F.normalize(rays_rgb[..., 3:6], dim=-1)
    rays_lidar = torch.randn(B, L_l, 6); rays_lidar[..., 3:6] = F.normalize(rays_lidar[..., 3:6], dim=-1)
    raxel_ctx = torch.randn(B, L_r, C)
    rabeam_ctx = torch.randn(B, L_l, C)
    rope = (1.0, 1.0, 1.0)

    common = dict(
        encoder_hidden_states=ehs, encoder_attention_mask=eam,
        num_frames=nf_r, height=h_r, width=w_r,
        lidar_num_frames=nf_l, lidar_height=h_l, lidar_width=w_l,
        rope_interpolation_scale=rope, lidar_rope_interpolation_scale=rope,
        return_dict=False,
    )
    with torch.no_grad():
        v_rgb = vanilla(hidden_states=x_rgb, timestep=s_rgb, encoder_hidden_states=ehs,
                        encoder_attention_mask=eam, num_frames=nf_r, height=h_r, width=w_r,
                        rope_interpolation_scale=rope, return_dict=False)[0]
        v_lidar = vanilla(hidden_states=x_lidar, timestep=s_lidar, encoder_hidden_states=ehs,
                          encoder_attention_mask=eam, num_frames=nf_l, height=h_l, width=w_l,
                          rope_interpolation_scale=rope, return_dict=False)[0]
        # Warm-start equivalence: NO drops (a drop would zero an input and rightly diverge).
        # Raxel content is non-trivial; it must NOT affect the output at init (ada zero-init).
        out_rgb, out_lidar = model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar,
            timestep_rgb=s_rgb, timestep_lidar=s_lidar,
            rays_rgb=rays_rgb, rays_lidar=rays_lidar,
            raxel_context=raxel_ctx,
            **common,
        )
    assert out_rgb.shape == (B, L_r, C) and out_lidar.shape == (B, L_l, C)
    d_rgb = (out_rgb - v_rgb).abs().max().item()
    d_lidar = (out_lidar - v_lidar).abs().max().item()
    assert d_rgb < 1e-4, f"RGB warm-start broken (max|d|={d_rgb:.2e})"
    assert d_lidar < 1e-4, f"LiDAR warm-start broken (max|d|={d_lidar:.2e})"
    print(f"  step-0 dual == two vanilla LTX : OK (rgb {d_rgb:.2e}, lidar {d_lidar:.2e}; raxel content ignored at init)")

    # CFG wiring: dropping a stream replaces its input with its (zero) null -> output changes.
    with torch.no_grad():
        drop_rgb, drop_lidar = model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx,
            rgb_drop_mask=torch.tensor([True, True]), lidar_drop_mask=torch.tensor([True, True]), **common,
        )
    assert not torch.allclose(drop_rgb, v_rgb, atol=1e-5) and not torch.allclose(drop_lidar, v_lidar, atol=1e-5)
    print("  CFG null substitution OK (drop replaces stream input with its null)")

    # order-independence: inter-attn reads POST-self-attn snapshots -> symmetric, so swapping the
    # branch update order yields the same result. (Implicitly true; we just re-run for stability.)
    with torch.no_grad():
        o2 = model(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                   timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar,
                   raxel_context=raxel_ctx, **common)
    assert torch.allclose(o2[0], model(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar,
                          timestep_rgb=s_rgb, timestep_lidar=s_lidar, rays_rgb=rays_rgb,
                          rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)[0])
    print("  determinism OK")

    # sensitivity: opening the inter-modal cross-attn out-proj must change BOTH outputs.
    with torch.no_grad():
        for blk in model.transformer_blocks:
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.02)
        for blk in model.lidar_branch.transformer_blocks:
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.02)
        o3_rgb, o3_lidar = model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar,
            raxel_context=raxel_ctx, **common,
        )
    assert not torch.allclose(o3_rgb, v_rgb, atol=1e-5) and not torch.allclose(o3_lidar, v_lidar, atol=1e-5)
    print("  inter-modal sensitivity OK (both branches respond once cross-attn is active)")

    # --- RGB-only ablation (inference): RGB->LiDAR cross-attn = identity, LiDAR branch skipped -----
    # The inter-modal cross-attn is ACTIVE here (weights randomised above). Turning on _dual_rgb_only
    # must (a) make the RGB output bit-equal to the full dual forward whose RGB-branch inter_cross_attn
    # output is zeroed, (b) leave the RGB output invariant to the LiDAR input, and (c) DIFFER from the
    # coupled RGB output o3_rgb (proving a non-trivial term was removed).
    ro_model = copy.deepcopy(model)
    ro_model._dual_rgb_only = True
    # Fail on ANY LiDAR module call, including the projections outside the block loop.
    # Register on descendants too: the dual forward calls block submodules directly.
    def _reject_lidar_compute(module, inputs):
        raise AssertionError(f"rgb_only executed a disabled module: {type(module).__name__}")

    skipped_modules = list(ro_model.lidar_branch.modules())
    skipped_modules += [blk.inter_cross_attn for blk in ro_model.transformer_blocks]
    skip_hooks = [module.register_forward_pre_hook(_reject_lidar_compute) for module in skipped_modules]
    with torch.no_grad():
        ro_rgb, ro_lidar = ro_model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
        ro_rgb2, _ = ro_model(  # same model, DIFFERENT LiDAR input -> RGB output must be unchanged
            hidden_states_rgb=x_rgb, hidden_states_lidar=torch.randn_like(x_lidar), timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    for hook in skip_hooks:
        hook.remove()
    assert ro_lidar.shape == o3_lidar.shape and torch.count_nonzero(ro_lidar) == 0
    rz_model = copy.deepcopy(model)  # reference: full dual with RGB-branch cross-attn output zeroed
    with torch.no_grad():
        for blk in rz_model.transformer_blocks:
            blk.inter_cross_attn.to_out.weight.zero_(); blk.inter_cross_attn.to_out.bias.zero_()
        rz_rgb, _ = rz_model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    assert torch.allclose(ro_rgb, rz_rgb, atol=1e-6), \
        f"rgb_only != RGB-cross-attn-zeroed (max|d|={(ro_rgb - rz_rgb).abs().max().item():.2e})"
    assert torch.allclose(ro_rgb, ro_rgb2, atol=1e-6), "rgb_only RGB output not invariant to LiDAR input"
    assert not torch.allclose(ro_rgb, o3_rgb, atol=1e-5), "rgb_only did not change RGB vs coupled (cross-attn inactive?)"
    # The train-time LiDAR-branch-drop ablation toggles THIS attribute on the patched module (the one
    # carrying _dual_inject_raxel); the trainer reaches it via accelerator.unwrap_model(transformer).
    assert hasattr(model, "_dual_inject_raxel"), "patched module missing _dual_inject_raxel marker"
    assert getattr(ro_model, "_dual_rgb_only") is True
    print("  rgb_only OK (RGB->LiDAR cross-attn = identity, RGB invariant to LiDAR, differs from coupled)")

    # --- drop_rgb_cross_attn ablation (training): RGB-branch cross-attn = identity, LiDAR branch KEPT ---
    # Unlike rgb_only, the LiDAR branch stays fully active and STILL reads RGB. With the inter-modal
    # cross-attn active (weights randomised above), turning on _dual_drop_rgb_cross_attn must:
    #   (a) make the RGB output bit-equal to the RGB-cross-attn-zeroed reference rz_rgb (== rgb_only's RGB),
    #   (b) leave the RGB output invariant to the LiDAR input,
    #   (c) keep the LiDAR output DEPENDENT on the RGB input (the LiDAR<-RGB read survives — the key
    #       difference vs rgb_only, which skips the LiDAR branch entirely),
    #   (d) DIFFER from the fully-coupled RGB output o3_rgb (a non-trivial term was removed).
    dca_model = copy.deepcopy(model)
    dca_model._dual_drop_rgb_cross_attn = True
    with torch.no_grad():
        dca_rgb, dca_lidar = dca_model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
        dca_rgb_l2, _ = dca_model(  # different LiDAR input -> RGB output must be unchanged
            hidden_states_rgb=x_rgb, hidden_states_lidar=torch.randn_like(x_lidar), timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
        _, dca_lidar_r2 = dca_model(  # different RGB input -> LiDAR output MUST change (LiDAR still reads RGB)
            hidden_states_rgb=torch.randn_like(x_rgb), hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    assert torch.allclose(dca_rgb, rz_rgb, atol=1e-6), \
        f"drop_rgb_cross_attn RGB != RGB-cross-attn-zeroed (max|d|={(dca_rgb - rz_rgb).abs().max().item():.2e})"
    assert torch.allclose(dca_rgb, dca_rgb_l2, atol=1e-6), "drop_rgb_cross_attn RGB output not invariant to LiDAR input"
    assert not torch.allclose(dca_lidar, dca_lidar_r2, atol=1e-5), "drop_rgb_cross_attn LiDAR output not dependent on RGB input"
    assert not torch.allclose(dca_rgb, o3_rgb, atol=1e-5), "drop_rgb_cross_attn did not change RGB vs coupled"
    print("  drop_rgb_cross_attn OK (RGB-branch CA = identity; RGB invariant to LiDAR; LiDAR still reads RGB; differs from coupled)")

    # --- modality_drop_mode='cross_attn_identity' (PER-SAMPLE cross-attn drop) -------------------
    # Semantics: the masked modality keeps its real latent and is still generated; only the HEALTHY
    # branch's cross-attn towards it is the identity, for THAT sample only. Checks:
    #   (a) all-False masks == the coupled forward (the gate path is a strict no-op),
    #   (b) lidar_drop=[True, False]: sample 0's RGB == the global drop_rgb_cross_attn RGB, sample 1's
    #       RGB == the coupled RGB (per-sample isolation, exactly),
    #   (c) sample 0's RGB is invariant to the LiDAR input, sample 1's is NOT,
    #   (d) the LiDAR output still depends on the RGB input for the masked sample (the masked branch
    #       keeps reading the healthy one) and DIFFERS from the null-token mode (the real LiDAR latent
    #       is still consumed -> the masked modality is genuinely still generated),
    #   (e) symmetry: rgb_drop=[True, False] gates the LiDAR branch instead,
    #   (f) autograd: with EVERYTHING masked the inter_cross_attn params still receive a (zero)
    #       gradient — they stay in the graph, so DDP/DeepSpeed's unused-parameter check is safe —
    #       while rgb_null/lidar_null get NO gradient at all (the trainer freezes them).
    ca_model = copy.deepcopy(model)
    ca_model._dual_modality_drop_mode = "cross_attn_identity"
    m_on, m_off = torch.tensor([True, False]), torch.tensor([False, False])
    x_lidar_alt, x_rgb_alt = torch.randn_like(x_lidar), torch.randn_like(x_rgb)
    ca_kw = dict(timestep_rgb=s_rgb, timestep_lidar=s_lidar, rays_rgb=rays_rgb,
                 rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    with torch.no_grad():
        ca_noop_rgb, ca_noop_lidar = ca_model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar,
            rgb_drop_mask=m_off, lidar_drop_mask=m_off, **ca_kw)
        ca_rgb, ca_lidar = ca_model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, lidar_drop_mask=m_on, **ca_kw)
        ca_rgb_l2, ca_lidar_l2 = ca_model(  # different LiDAR input
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar_alt, lidar_drop_mask=m_on, **ca_kw)
        _, ca_lidar_r2 = ca_model(  # different RGB input
            hidden_states_rgb=x_rgb_alt, hidden_states_lidar=x_lidar, lidar_drop_mask=m_on, **ca_kw)
        nt_rgb, nt_lidar = model(  # legacy null-token mode, same mask
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, lidar_drop_mask=m_on, **ca_kw)
        car_rgb, car_lidar = ca_model(  # symmetric direction
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, rgb_drop_mask=m_on, **ca_kw)
        _, car_lidar_r2 = ca_model(
            hidden_states_rgb=x_rgb_alt, hidden_states_lidar=x_lidar, rgb_drop_mask=m_on, **ca_kw)
    assert torch.allclose(ca_noop_rgb, o3_rgb, atol=1e-6) and torch.allclose(ca_noop_lidar, o3_lidar, atol=1e-6), \
        "all-False drop masks are not a no-op under cross_attn_identity"
    assert torch.allclose(ca_rgb[0], dca_rgb[0], atol=1e-6), \
        "masked sample's RGB != the global drop_rgb_cross_attn RGB (per-sample gate wrong)"
    assert torch.allclose(ca_rgb[1], o3_rgb[1], atol=1e-6), "unmasked sample's RGB was affected by the mask"
    assert torch.allclose(ca_rgb[0], ca_rgb_l2[0], atol=1e-6), "masked sample's RGB not invariant to the LiDAR input"
    assert not torch.allclose(ca_rgb[1], ca_rgb_l2[1], atol=1e-5), "unmasked sample's RGB not reading LiDAR"
    assert not torch.allclose(ca_lidar[0], ca_lidar_r2[0], atol=1e-5), \
        "masked LiDAR sample stopped reading RGB (only the healthy->masked direction must be cut)"
    assert not torch.allclose(ca_lidar[0], nt_lidar[0], atol=1e-5), \
        "cross_attn_identity LiDAR == null-token LiDAR (the real latent is not being consumed?)"
    assert not torch.allclose(ca_lidar[0], ca_lidar_l2[0], atol=1e-5), \
        "masked LiDAR sample is invariant to its OWN latent (it must still be generated from it)"
    assert torch.allclose(car_lidar[1], o3_lidar[1], atol=1e-6), "unmasked sample's LiDAR was affected by the rgb mask"
    assert torch.allclose(car_lidar[0], car_lidar_r2[0], atol=1e-6), \
        "rgb_drop: masked sample's LiDAR not invariant to the RGB input"
    assert torch.allclose(car_rgb[1], o3_rgb[1], atol=1e-6), "unmasked sample's RGB was affected by the rgb mask"
    # Sample 0's RGB DOES move vs coupled, indirectly: the LiDAR branch no longer reads RGB, and the
    # RGB branch reads that (now different) LiDAR state at the NEXT block. Only the healthy->masked
    # direction is cut; the masked->healthy read stays, by design.
    assert not torch.allclose(car_rgb[0], o3_rgb[0], atol=1e-5), \
        "rgb_drop left the RGB output bit-identical (the LiDAR branch never read RGB to begin with?)"

    gm = copy.deepcopy(model)
    gm._dual_modality_drop_mode = "cross_attn_identity"
    all_on = torch.tensor([True, True])
    g_rgb, g_lidar = gm(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar,
                        rgb_drop_mask=all_on, lidar_drop_mask=all_on, **ca_kw)
    (g_rgb.pow(2).mean() + g_lidar.pow(2).mean()).backward()
    w_grad = gm.transformer_blocks[0].inter_cross_attn.to_out.weight.grad
    assert w_grad is not None, "inter_cross_attn left the autograd graph when fully masked (DDP would fail)"
    assert torch.count_nonzero(w_grad) == 0, "fully-masked inter_cross_attn received a non-zero gradient"
    assert gm.rgb_null.grad is None and gm.lidar_null.grad is None, \
        "rgb_null/lidar_null still receive gradient under cross_attn_identity (they must be unused+frozen)"
    print("  modality_drop_mode='cross_attn_identity' OK (per-sample identity CA both directions; masked "
          "modality still generated & still reads the healthy one; nulls unused; CA stays in the graph)")

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dual.safetensors"
        save_dual_branch_modules(model, p)
        ref = model.transformer_blocks[0].inter_cross_attn.to_out.weight.clone()
        model.transformer_blocks[0].inter_cross_attn.to_out.weight.data.add_(1.0)
        load_dual_branch_modules(model, p)
        assert torch.allclose(model.transformer_blocks[0].inter_cross_attn.to_out.weight, ref)
    print("  save/load round-trip OK")

    # --- frozen-base parameter tying (VRAM dedup) ---------------------------------------------
    # Pre-tie reference forward (current weights). The tie only aliases identical frozen tensors, so
    # every output must stay bit-identical. Then freeze the base exactly as the trainer does, so the
    # tie sees frozen base params (it refuses, by assert, to tie a trainable one).
    with torch.no_grad():
        pre_rgb, pre_lidar = model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)

    _markers = ("inter_cross_attn", "shared_raxel_swiglu", "proj_raxel_ada", "rgb_null", "lidar_null")
    model.requires_grad_(False)
    for _n, _p in model.named_parameters():
        if any(m in _n for m in _markers):
            _p.requires_grad_(True)

    freed = tie_lidar_branch_frozen_base(model)
    assert freed > 0, "tie freed 0 bytes (nothing tied?)"

    # (a) frozen base params share storage; LoRA / inter-modal cross-attn are NOT tied.
    _rgb_named = dict(model.named_parameters())
    _lid_named = dict(model.lidar_branch.named_parameters())
    _witness = ["proj_in.weight", "transformer_blocks.0.attn1.to_q.weight",
                "transformer_blocks.0.ff.net.0.proj.weight", "transformer_blocks.0.scale_shift_table"]
    _checked = 0
    for _nm in _witness:
        if _nm in _lid_named and _nm in _rgb_named:
            assert _lid_named[_nm].data_ptr() == _rgb_named[_nm].data_ptr(), f"base not tied: {_nm}"
            _checked += 1
    assert _checked >= 3, f"too few base witness params verified ({_checked})"
    for _nm, _lp in _lid_named.items():
        if "lora_" in _nm or "inter_cross_attn" in _nm:
            assert _nm not in _rgb_named or _lp.data_ptr() != _rgb_named[_nm].data_ptr(), \
                f"trainable param wrongly tied: {_nm}"
    print(f"  tie: {_checked} base params share storage, LoRA/inter-attn untied, freed {freed} B : OK")

    # (b) dual forward bit-identical vs before tying.
    with torch.no_grad():
        post_rgb, post_lidar = model(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    assert torch.equal(post_rgb, pre_rgb) and torch.equal(post_lidar, pre_lidar), "tie changed the forward"
    print("  tie: dual forward bit-identical pre/post : OK")

    # (c) backward -> grads on trainable modules (inter-attn / raxel), NONE on the shared frozen base.
    model.zero_grad(set_to_none=True)
    _o_rgb, _o_lidar = model(
        hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
        timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    (_o_rgb.float().pow(2).mean() + _o_lidar.float().pow(2).mean()).backward()
    _saw_trainable_grad = False
    for _n, _p in model.named_parameters():
        if any(m in _n for m in _markers):
            _saw_trainable_grad = _saw_trainable_grad or (_p.grad is not None and _p.grad.abs().sum().item() > 0)
        else:
            assert _p.grad is None, f"frozen/shared base got a grad: {_n}"
    assert _saw_trainable_grad, "no grad on any trainable param after backward"
    print("  tie: grads on trainable modules, none on shared base : OK")

    # (d) save/load still round-trips and the base stays tied (load_dual_branch_modules never writes base).
    with tempfile.TemporaryDirectory() as td:
        p2 = Path(td) / "dual2.safetensors"
        save_dual_branch_modules(model, p2)
        ref2 = model.lidar_branch.transformer_blocks[0].inter_cross_attn.to_out.weight.clone()
        model.lidar_branch.transformer_blocks[0].inter_cross_attn.to_out.weight.data.add_(1.0)
        load_dual_branch_modules(model, p2)
        assert torch.allclose(model.lidar_branch.transformer_blocks[0].inter_cross_attn.to_out.weight, ref2)
        assert dict(model.lidar_branch.named_parameters())["proj_in.weight"].data_ptr() \
            == dict(model.named_parameters())["proj_in.weight"].data_ptr()
    print("  tie: save/load round-trip + base still tied : OK")

    # --- RABEAM: LiDAR-branch ada conditioning (inject_rabeam=True), the new capability ----------
    # Self-contained (fresh patched model) so it does not disturb the raxel-only tests above. Checks:
    #  (1) warm-start: with BOTH raxel (RGB) and rabeam (LiDAR) ada present (zero-init), the dual
    #      forward still equals two vanilla LTX, for non-trivial raxel/rabeam content.
    #  (2) rabeam sensitivity is ISOLATED to the LiDAR branch (opening proj_rabeam_ada changes LiDAR
    #      only); raxel sensitivity is isolated to RGB.
    #  (3) save/load round-trips proj_rabeam_ada + shared_rabeam_swiglu.
    #  (4) the frozen-base tie still works with rabeam modules present (proj_rabeam_ada is skipped,
    #      base bit-identical, forward unchanged).
    model_rb = copy.deepcopy(vanilla)
    patch_transformer_for_dual_branch(model_rb, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                      inject_rabeam=True, rabeam_dim=C, rabeam_hidden_dim=32)
    rb_kw = dict(rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx,
                 rabeam_context=rabeam_ctx)
    with torch.no_grad():
        wrb_rgb, wrb_lidar = model_rb(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, **rb_kw, **common)
    drb_r = (wrb_rgb - v_rgb).abs().max().item()
    drb_l = (wrb_lidar - v_lidar).abs().max().item()
    assert drb_r < 1e-4 and drb_l < 1e-4, f"rabeam warm-start broken (rgb {drb_r:.2e}, lidar {drb_l:.2e})"
    print(f"  rabeam warm-start == two vanilla LTX : OK (rgb {drb_r:.2e}, lidar {drb_l:.2e}; raxel+rabeam ignored at init)")

    # (2) rabeam sensitivity -> LiDAR ONLY.
    with torch.no_grad():
        for blk in model_rb.lidar_branch.transformer_blocks:
            for prm in blk.proj_rabeam_ada.parameters():
                prm.normal_(0, 0.05)
        srb_rgb, srb_lidar = model_rb(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, **rb_kw, **common)
    assert torch.allclose(srb_rgb, v_rgb, atol=1e-5), "rabeam leaked into the RGB branch"
    assert not torch.allclose(srb_lidar, v_lidar, atol=1e-5), "rabeam did not affect the LiDAR branch"
    print("  rabeam sensitivity OK (LiDAR responds, RGB unchanged)")

    # (3) save/load round-trips the rabeam modules.
    with tempfile.TemporaryDirectory() as td:
        prb = Path(td) / "dual_rb.safetensors"
        save_dual_branch_modules(model_rb, prb)
        flags = dual_modules_injection_flags(prb)
        assert flags == {"raxel": True, "rabeam": True, "qk_norm": False, "gate": False,
                         "lg_rope": False, "inter_cam": False, "inter_cam_lidar": False}, \
            f"flag-peek wrong: {flags}"
        ref_rb = model_rb.lidar_branch.transformer_blocks[0].proj_rabeam_ada
        ref_w = next(iter(ref_rb.parameters())).clone()
        next(iter(ref_rb.parameters())).data.add_(1.0)
        load_dual_branch_modules(model_rb, prb)
        assert torch.allclose(next(iter(ref_rb.parameters())), ref_w), "proj_rabeam_ada did not round-trip"
    print("  rabeam save/load + flag-peek OK")

    # (4) tie still works with rabeam modules present.
    _markers_rb = ("inter_cross_attn", "shared_raxel_swiglu", "proj_raxel_ada",
                   "shared_rabeam_swiglu", "proj_rabeam_ada", "rgb_null", "lidar_null")
    model_rb.requires_grad_(False)
    for _n, _p in model_rb.named_parameters():
        if any(m in _n for m in _markers_rb):
            _p.requires_grad_(True)
    with torch.no_grad():
        pre_rb = model_rb(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                          timestep_lidar=s_lidar, **rb_kw, **common)
    freed_rb = tie_lidar_branch_frozen_base(model_rb)
    assert freed_rb > 0, "rabeam tie freed 0 bytes"
    with torch.no_grad():
        post_rb = model_rb(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                           timestep_lidar=s_lidar, **rb_kw, **common)
    assert torch.equal(post_rb[0], pre_rb[0]) and torch.equal(post_rb[1], pre_rb[1]), "rabeam tie changed forward"
    print(f"  rabeam + frozen-base tie OK (freed {freed_rb} B, forward bit-identical)")

    # --- ABLATION: native LTX 3D RoPE in the inter-modal cross-attn (cross_attn_rope=True) -------
    # (1) AUTHORITATIVE layout gate (the test that actually matters). _apply_ltx_rope_bhld must equal
    # diffusers' OWN self-attention rope application (apply_rotary_emb at (B,L,inner) then head-split)
    # to ~0. If it didn't, the "native RoPE" baseline would apply SCRAMBLED positions -> degenerate to
    # noise -> RRE would look better than it is -> the ablation conclusion would be INVALID. The
    # head-minor negative control MUST diverge, proving the check discriminates (not tautological).
    from diffusers.models.transformers.transformer_ltx import LTXVideoRotaryPosEmbed, apply_rotary_emb

    from .ray_encoding import _apply_ltx_rope_bhld

    Hn, Dh = 4, 8
    inner = Hn * Dh
    rope_mod = LTXVideoRotaryPosEmbed(dim=inner, patch_size=1, patch_size_t=1)
    Tg, Hg, Wg = 2, 3, 4
    Lg = Tg * Hg * Wg
    cos, sin = rope_mod(torch.zeros(B, Lg, inner), num_frames=Tg, height=Hg, width=Wg,
                        rope_interpolation_scale=(1.0, 1.0, 1.0), video_coords=None)
    assert tuple(cos.shape) == (B, Lg, inner), f"rope not (B,L,inner): {tuple(cos.shape)}"
    Qg = torch.randn(B, Lg, inner)
    q_gt = apply_rotary_emb(Qg, (cos, sin)).unflatten(2, (Hn, -1)).transpose(1, 2)   # diffusers self-attn path
    q_mine = _apply_ltx_rope_bhld(Qg.unflatten(2, (Hn, -1)).transpose(1, 2), cos, sin)
    d_layout = (q_gt - q_mine).abs().max().item()
    assert d_layout < 1e-6, f"RoPE layout != diffusers self-attn ({d_layout:.2e}) -> baseline would be noise!"

    def _wrong_layout(feats, cos, sin):  # head-MINOR reshape (deliberately wrong)
        b_, hn_, l_, d_ = feats.shape
        c = cos.view(b_, l_, d_, hn_).permute(0, 3, 1, 2)
        s = sin.view(b_, l_, d_, hn_).permute(0, 3, 1, 2)
        xr, xi = feats.unflatten(-1, (-1, 2)).unbind(-1)
        xrot = torch.stack([-xi, xr], dim=-1).flatten(-2)
        return (feats.float() * c + xrot.float() * s).to(feats.dtype)

    q_bad = _wrong_layout(Qg.unflatten(2, (Hn, -1)).transpose(1, 2), cos, sin)
    assert (q_gt - q_bad).abs().max().item() > 1e-3, "negative control did not diverge -> test is tautological"
    print(f"  rope layout == diffusers self-attn rope : OK (Δ={d_layout:.2e}; head-minor control diverges)")

    # (2) cross_attn_rope=True warm-start + sensitivity. NECESSARY but NOT sufficient: warm-start
    # passes for ANY rope (zero-init to_out -> cross-attn contributes 0 at step 0) and sensitivity for
    # ANY non-zero rope -> they do NOT validate rope correctness (that is gate (1)). Re-uses the
    # vanilla outputs v_rgb/v_lidar computed above. Rays are passed but ignored in the rope path.
    model_rope = copy.deepcopy(vanilla)
    patch_transformer_for_dual_branch(model_rope, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                      cross_attn_rope=True)
    with torch.no_grad():
        r_rgb, r_lidar = model_rope(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    dr = (r_rgb - v_rgb).abs().max().item()
    dl = (r_lidar - v_lidar).abs().max().item()
    assert dr < 1e-4 and dl < 1e-4, f"rope warm-start broken (rgb {dr:.2e}, lidar {dl:.2e})"
    with torch.no_grad():
        for blk in list(model_rope.transformer_blocks) + list(model_rope.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.02)
        ro_rgb, ro_lidar = model_rope(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    assert not torch.allclose(ro_rgb, v_rgb, atol=1e-5) and not torch.allclose(ro_lidar, v_lidar, atol=1e-5)
    print(f"  cross_attn_rope warm-start == two vanilla LTX : OK (rgb {dr:.2e}, lidar {dl:.2e}); sensitivity OK")

    # --- Plan A: ray-direction RoPE (m=4) in the inter-modal cross-attn (cross_attn_ray_rope) -----
    import math as _math

    from .ray_encoding import _apply_ray_rope_bhld, _ray_rope_cos_sin, make_ray_rope_apply_fns

    # (A) AUTHORITATIVE layout gate: _apply_ray_rope_bhld must equal diffusers' OWN apply_rotary_emb
    # interleaved rotate-half (single head, per-head-shared (B,L,Dh) cos/sin) to ~0. If it didn't, the
    # ray-RoPE would apply SCRAMBLED rotations -> degenerate baseline -> invalid ablation. A split-half
    # (GPT-NeoX) negative control MUST diverge, proving the check discriminates the interleaved layout.
    cosA = torch.randn(B, Lg, Dh)   # random (not unit) cos/sin -> isolates the ROTATE-HALF layout
    sinA = torch.randn(B, Lg, Dh)
    QA = torch.randn(B, Lg, Dh)     # single head, inner = Dh
    qA_gt = apply_rotary_emb(QA, (cosA, sinA)).unflatten(2, (1, -1)).transpose(1, 2)   # (B,1,Lg,Dh)
    qA_mine = _apply_ray_rope_bhld(QA.unflatten(2, (1, -1)).transpose(1, 2), cosA, sinA)
    dA = (qA_gt - qA_mine).abs().max().item()
    assert dA < 1e-6, f"ray-rope rotate-half != diffusers apply_rotary_emb ({dA:.2e}) -> baseline scrambled!"

    def _wrong_split(feats, cos, sin):  # half-split (NeoX) rotate, NOT interleaved -> must diverge
        c, s = cos[:, None], sin[:, None]
        half = feats.shape[-1] // 2
        x1, x2 = feats[..., :half], feats[..., half:]
        x_rot = torch.cat([-x2, x1], dim=-1)
        return (feats.float() * c + x_rot.float() * s).to(feats.dtype)

    qA_bad = _wrong_split(QA.unflatten(2, (1, -1)).transpose(1, 2), cosA, sinA)
    assert (qA_gt - qA_bad).abs().max().item() > 1e-3, "split-half control did not diverge -> test tautological"

    # multi-head broadcast: per-head-shared cos/sin -> every head matches the single-head result.
    QAh = torch.randn(B, Hn, Lg, Dh)
    outAh = _apply_ray_rope_bhld(QAh, cosA, sinA)
    for _h in range(Hn):
        per_h = _apply_ray_rope_bhld(QAh[:, _h:_h + 1], cosA, sinA)
        assert torch.equal(outAh[:, _h:_h + 1], per_h), "ray-rope head broadcast mismatch"
    print(f"  ray-rope rotate-half == diffusers apply_rotary_emb : OK (Δ={dA:.2e}; split-half control diverges; head-broadcast OK)")

    # (B) angle/bank gate: with d=0 the 3 direction axes -> angle 0 (cos=1/sin=0); the time axis must
    # reproduce LTX's bank+affine `theta**linspace(0,1,N)*pi/2 * (2*tau_norm-1)`, placed on axis 3 of the
    # interleaved layout. Independent explicit reconstruction -> catches a wrong affine on EITHER axis
    # group (e.g. applying 2x-1 to directions: d=0 would give cos(-omega)!=1 and fail here).
    Dh_b, Bb, Lb = 16, 1, 4
    Nb = Dh_b // 8
    tau_b = torch.arange(Lb, dtype=torch.float32)[None]            # (1,4)
    ts_b = 1.0 * 1 / 20.0                                         # rope_scale[0]=1, patch_size_t=1, base_num_frames=20
    cosB, sinB = _ray_rope_cos_sin(torch.zeros(Bb, Lb, 3), tau_b, Dh_b, theta=10000.0, time_scale=ts_b)
    omega_b = 10000.0 ** torch.linspace(0.0, 1.0, Nb) * (_math.pi / 2.0)   # log_θ(1)=0, log_θ(θ)=1
    c_time_b = 2.0 * tau_b * ts_b - 1.0                          # (1,4)
    angB = torch.zeros(Bb, Lb, 4, Nb)
    angB[..., 3, :] = c_time_b[..., None] * omega_b              # only the time axis; direction axes stay 0
    angB = angB.transpose(-1, -2).flatten(2)
    exp_cosB = angB.cos().repeat_interleave(2, dim=-1)
    exp_sinB = angB.sin().repeat_interleave(2, dim=-1)
    dB = max((cosB - exp_cosB).abs().max().item(), (sinB - exp_sinB).abs().max().item())
    assert dB < 1e-6, f"ray-rope time-axis bank/affine != LTX formula ({dB:.2e})"
    print(f"  ray-rope time-axis bank/affine == LTX formula : OK (Δ={dB:.2e}; dirs unrotated at d=0)")

    # (C) cross_attn_ray_rope=True warm-start + sensitivity (NECESSARY, not sufficient — gates A/B do
    # the correctness pinning) + the mutual-exclusion assert.
    model_rr = copy.deepcopy(vanilla)
    patch_transformer_for_dual_branch(model_rr, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                      cross_attn_ray_rope=True)
    with torch.no_grad():
        rr_rgb, rr_lidar = model_rr(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    drr = (rr_rgb - v_rgb).abs().max().item()
    dll = (rr_lidar - v_lidar).abs().max().item()
    assert drr < 1e-4 and dll < 1e-4, f"ray-rope warm-start broken (rgb {drr:.2e}, lidar {dll:.2e})"
    with torch.no_grad():
        for blk in list(model_rr.transformer_blocks) + list(model_rr.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.02)
        rro_rgb, rro_lidar = model_rr(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    assert not torch.allclose(rro_rgb, v_rgb, atol=1e-5) and not torch.allclose(rro_lidar, v_lidar, atol=1e-5)
    try:
        patch_transformer_for_dual_branch(copy.deepcopy(vanilla), cross_attn_rope=True, cross_attn_ray_rope=True)
        raise SystemExit("mutual-exclusion assert did NOT fire (cross_attn_rope + cross_attn_ray_rope)")
    except AssertionError:
        pass
    print(f"  cross_attn_ray_rope warm-start == two vanilla LTX : OK (rgb {drr:.2e}, lidar {dll:.2e}); sensitivity + mutual-excl OK")

    # --- QK-norm + ReZero cross-attn gate (both flag-gated, default off) -------------------------
    # (1) baseline injection_flags: the plain raxel model has NEITHER qk_norm NOR gate.
    with tempfile.TemporaryDirectory() as td:
        p0 = Path(td) / "plain.safetensors"
        save_dual_branch_modules(model, p0)
        f0 = dual_modules_injection_flags(p0)
        assert f0["qk_norm"] is False and f0["gate"] is False, f"plain model mis-detected: {f0}"

    qg = copy.deepcopy(vanilla)
    patch_transformer_for_dual_branch(
        qg, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32, qk_norm=True, cross_attn_gate=True)
    assert qg._dual_qk_norm and qg._dual_cross_attn_gate
    # (2) warm-start: tanh(0) gate zeroes the residual even though to_out now has STANDARD init.
    with torch.no_grad():
        qg_rgb, qg_lidar = qg(
            hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
            timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    dqg_r = (qg_rgb - v_rgb).abs().max().item()
    dqg_l = (qg_lidar - v_lidar).abs().max().item()
    assert dqg_r < 1e-4 and dqg_l < 1e-4, f"qk_norm+gate warm-start broken (rgb {dqg_r:.2e}, lidar {dqg_l:.2e})"
    # (3) the profile helper reads a per-block tanh(alpha), all 0 at init.
    prof = dual_cross_attn_gate_profile(qg)
    assert prof is not None and len(prof["rgb"]) == 2 and all(abs(g) < 1e-6 for g in prof["rgb"] + prof["lidar"])
    assert dual_cross_attn_gate_profile(model) is None, "profile should be None without the gate"
    # (4) DEAD-GRADIENT TRAP AVOIDED: with a STANDARD-init to_out, the zero gate still gets a non-zero
    # gradient (dL/dalpha ∝ to_out(out) ≠ 0), so the module is alive and starts opening at step 1.
    # ⚠️ Everything UPSTREAM of the gate multiplication (to_out, norm_q/norm_k, to_q/k/v) has an
    # EXACTLY ZERO gradient while tanh(alpha)==0 — that is ReZero working as designed, not a dead
    # module: they start learning as soon as the gate leaves 0 (checked right after). The dead case
    # is zero gate AND zero-init to_out, where BOTH stay zero forever. (An earlier version of this
    # gate asserted norm_q learns at step 0, which is mathematically impossible: dL/dnorm_q ∝
    # tanh(alpha) = 0. Same two-phase check as the multi-cam inter_cam_gate below.)
    qg.requires_grad_(False)
    for _n, _p in qg.named_parameters():
        if "inter_cross_attn" in _n:
            _p.requires_grad_(True)
    qg.zero_grad(set_to_none=True)
    _gr, _gl = qg(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                  timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar, raxel_context=raxel_ctx, **common)
    (_gr.float().pow(2).mean() + _gl.float().pow(2).mean()).backward()
    _ica0 = qg.transformer_blocks[0].inter_cross_attn
    _gate_g = _ica0.gate.grad
    assert _gate_g is not None and _gate_g.abs().sum().item() > 0, "ReZero gate got NO gradient (dead module!)"
    assert _ica0.norm_q.weight.grad.abs().sum().item() == 0, "norm_q should get 0 grad while the gate is shut"
    assert _ica0.to_out.weight.grad.abs().sum().item() == 0, "to_out should get 0 grad while the gate is shut"
    # (5) opening the gate (alpha != 0) changes the output -> the branch is live, and everything
    # upstream of the gate now receives gradient.
    with torch.no_grad():
        for _blk in qg.transformer_blocks:
            _blk.inter_cross_attn.gate.fill_(1.0)
        for _blk in qg.lidar_branch.transformer_blocks:
            _blk.inter_cross_attn.gate.fill_(1.0)
    qg.zero_grad(set_to_none=True)
    _gr2, _gl2 = qg(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                    timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar,
                    raxel_context=raxel_ctx, **common)
    (_gr2.float().pow(2).mean() + _gl2.float().pow(2).mean()).backward()
    assert _ica0.norm_q.weight.grad.abs().sum().item() > 0, "norm_q still dead once the gate is open"
    assert _ica0.to_out.weight.grad.abs().sum().item() > 0, "to_out still dead once the gate is open"
    qg.zero_grad(set_to_none=True)
    with torch.no_grad():
        og_rgb, og_lidar = qg(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                              timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar,
                              raxel_context=raxel_ctx, **common)
    assert not torch.allclose(og_rgb, v_rgb, atol=1e-5) and not torch.allclose(og_lidar, v_lidar, atol=1e-5)
    # (6) save/load carries norm_q/norm_k/gate; injection_flags detects them; strict load matches.
    with tempfile.TemporaryDirectory() as td:
        pqg = Path(td) / "qg.safetensors"
        save_dual_branch_modules(qg, pqg)
        fqg = dual_modules_injection_flags(pqg)
        assert fqg["qk_norm"] and fqg["gate"], f"qk_norm/gate not detected in checkpoint: {fqg}"
        qg2 = copy.deepcopy(vanilla)
        patch_transformer_for_dual_branch(
            qg2, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
            qk_norm=fqg["qk_norm"], cross_attn_gate=fqg["gate"])
        load_dual_branch_modules(qg2, pqg)  # strict: fails if keys mismatch
        with torch.no_grad():
            r2, l2 = qg2(hidden_states_rgb=x_rgb, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                         timestep_lidar=s_lidar, rays_rgb=rays_rgb, rays_lidar=rays_lidar,
                         raxel_context=raxel_ctx, **common)
        assert torch.allclose(r2, og_rgb, atol=1e-6) and torch.allclose(l2, og_lidar, atol=1e-6), \
            "qk_norm+gate save/load round-trip broken"
    print("  QK-norm + ReZero gate: warm-start exact, gate live at step 0 (norm_q/to_out wake up when "
          "it opens), gate opens, self-describing save/load : OK")

    # ======================================================================================
    # MULTI-CAMERA (6-cam ring): intra-cam self-attn -> inter-cam self-attn (RRE, per latent
    # frame, attn1 warm-start + timestep-gated ReZero) -> inter-modal cross-attn -> text CA + FFN.
    # ======================================================================================
    from .ray_encoding import make_rre_self_apply_fns as _mk_self_rre

    NC = 3                                   # 3 "cameras" is enough to make permutations meaningful
    HW_c = h_r * w_r
    x_rgb_mc = torch.randn(B, NC * L_r, C)
    rays_rgb_mc = torch.randn(B, NC * L_r, 6)
    rays_rgb_mc[..., 3:6] = F.normalize(rays_rgb_mc[..., 3:6], dim=-1)
    raxel_mc = torch.randn(B, NC * L_r, C)
    common_mc = dict(common)
    common_mc["num_cameras"] = NC

    model_mc = copy.deepcopy(vanilla)
    patch_transformer_for_dual_branch(model_mc, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                      num_cameras=NC)

    # (1) WARM-START: the multi-cam forward must equal NC independent vanilla-LTX forwards (one per
    # camera), for several timesteps -- the gate is a FUNCTION of temb, so a single t proves nothing.
    for _t in (5, 500, 995):
        s_mc = torch.full((B,), _t, dtype=torch.long)
        with torch.no_grad():
            v_mc = vanilla(hidden_states=x_rgb_mc.reshape(B * NC, L_r, C),
                           timestep=s_mc.repeat_interleave(NC),
                           encoder_hidden_states=ehs.repeat_interleave(NC, dim=0),
                           encoder_attention_mask=eam.repeat_interleave(NC, dim=0),
                           num_frames=nf_r, height=h_r, width=w_r,
                           rope_interpolation_scale=rope, return_dict=False)[0]
            o_mc, _ = model_mc(hidden_states_rgb=x_rgb_mc, hidden_states_lidar=x_lidar,
                               timestep_rgb=s_mc, timestep_lidar=s_lidar,
                               rays_rgb=rays_rgb_mc, rays_lidar=rays_lidar,
                               raxel_context=raxel_mc, **common_mc)
        assert o_mc.shape == (B, NC * L_r, C), f"multi-cam output shape {tuple(o_mc.shape)}"
        d_mc = (o_mc.reshape(B * NC, L_r, C) - v_mc).abs().max().item()
        assert d_mc < 1e-4, f"multi-cam warm-start broken at t={_t} (max|d|={d_mc:.2e})"
    print(f"  multi-cam step-0 == {NC} vanilla LTX, at t in (5,500,995) : OK (max|d|={d_mc:.2e})")

    # (2) LAYOUT: the grouped (B*T, n_cams*HW) pass must equal ONE attention over all n_cams*T*HW
    # tokens with an explicit same-latent-frame mask. This is the test that catches a wrong
    # (cam,t,h,w) permutation -- warm-start alone would not (the gate zeroes everything).
    _blk0 = model_mc.transformer_blocks[0]
    _mod = _blk0.inter_cam_attn
    _gd_c = model_mc._dual_inter_cam_rre_geom_dim
    _hd_c = model_mc._dual_head_dim
    _D = model_mc.proj_in.out_features                               # transformer hidden dim (!= C)
    _tp_cam = latent_frame_index(nf_r, h_r, w_r)                     # (L_r,) per camera
    _tp_flat = _tp_cam.repeat(NC)[None].expand(B, -1)                # (B, NC*L_r) canonical order
    _hid_mc = torch.randn(B, NC * L_r, _D)                           # a block-level hidden state
    _x_cam = _hid_mc.reshape(B * NC, L_r, _D)

    # -- (2a) the group tpos built in the forward == the canonical helper, permuted the same way.
    _tp_g_ref = _cams_to_frame_groups(
        _tp_flat.reshape(B * NC, L_r, 1).float(), NC, nf_r, HW_c).squeeze(-1)
    _tp_g_fwd = torch.arange(nf_r, dtype=torch.float32).view(1, nf_r, 1).expand(
        B, nf_r, NC * HW_c).reshape(B * nf_r, NC * HW_c)
    assert torch.equal(_tp_g_ref, _tp_g_fwd), "inter-cam group tpos != permuted latent_frame_index"

    with torch.no_grad():
        _fns_g = _mk_self_rre(_cams_to_frame_groups(rays_rgb_mc.reshape(B * NC, L_r, 6), NC, nf_r, HW_c),
                              _tp_g_fwd, _hd_c, geom_dim=_gd_c)
        _out_g = _mod(_cams_to_frame_groups(_x_cam, NC, nf_r, HW_c), _fns_g[0], _fns_g[1], _fns_g[1], _fns_g[2])
        _out_g = _frame_groups_to_cams(_out_g, NC, nf_r, HW_c).reshape(B, NC * L_r, _D)

        # reference: one full-sequence attention, same-latent-frame boolean mask
        _aq, _akv, _ao = _mk_self_rre(rays_rgb_mc, _tp_flat, _hd_c, geom_dim=_gd_c)
        _h = _mod.x_norm(_hid_mc)
        _Q = _mod.norm_q(_mod.to_q(_h)).unflatten(-1, (_mod.heads, _mod.head_dim)).transpose(1, 2)
        _K = _mod.norm_k(_mod.to_k(_h)).unflatten(-1, (_mod.heads, _mod.head_dim)).transpose(1, 2)
        _V = _mod.to_v(_h).unflatten(-1, (_mod.heads, _mod.head_dim)).transpose(1, 2)
        _mask = (_tp_flat[0][:, None] == _tp_flat[0][None, :])[None, None]
        _o = F.scaled_dot_product_attention(_aq(_Q), _akv(_K), _akv(_V), attn_mask=_mask)
        _o = _ao(_o).transpose(1, 2).reshape(B, -1, _mod.heads * _mod.head_dim)
        _out_ref = _mod.to_out[1](_mod.to_out[0](_o))
    d_layout_mc = (_out_g - _out_ref).abs().max().item()
    assert d_layout_mc < 1e-5, f"grouped inter-cam != masked full attention ({d_layout_mc:.2e})"
    # Negative control: read the camera-major tensor as if it were already frame-major (i.e. SKIP the
    # permutation). If that gave the same answer the layout test would be vacuous.
    with torch.no_grad():
        _wrong_in = _x_cam.reshape(B * nf_r, NC * HW_c, _D)          # deliberately un-permuted
        _wrong = _mod(_wrong_in, _fns_g[0], _fns_g[1], _fns_g[1], _fns_g[2])
    assert not torch.allclose(_wrong, _cams_to_frame_groups(_out_g.reshape(B * NC, L_r, _D),
                                                            NC, nf_r, HW_c), atol=1e-5), \
        "un-permuted control did not diverge -> the layout test is tautological"
    print(f"  inter-cam grouped == masked full attention : OK (Δ={d_layout_mc:.2e}; wrong perm diverges)")

    # (3) THE CAMERA MUST MATTER. Permuting cameras in hidden + rays + raxel together permutes the
    # output (equivariance); permuting the RAYS ALONE changes it -> the RRE really does distinguish
    # the views. The latter is the failure mode LTX's native 3D RoPE would have: two cameras' tokens
    # at the same (f,h,w) share the identical native PE, so the pass would be blind to the view.
    with torch.no_grad():
        for blk in model_mc.transformer_blocks:            # open the gate so the pass is observable
            blk.inter_cam_gate.weight.normal_(0, 0.05)
            blk.inter_cam_gate.bias.fill_(0.5)
        _kw_mc = dict(hidden_states_lidar=x_lidar, timestep_rgb=s_rgb, timestep_lidar=s_lidar,
                      rays_lidar=rays_lidar, **common_mc)
        base_mc, _ = model_mc(hidden_states_rgb=x_rgb_mc, rays_rgb=rays_rgb_mc,
                              raxel_context=raxel_mc, **_kw_mc)

        def _perm_cams(t, order):     # (B, NC*L, X) -> cameras reordered
            return t.view(B, NC, -1, t.size(-1))[:, order].reshape(B, -1, t.size(-1))

        order = [1, 0, 2]
        joint_mc, _ = model_mc(hidden_states_rgb=_perm_cams(x_rgb_mc, order),
                               rays_rgb=_perm_cams(rays_rgb_mc, order),
                               raxel_context=_perm_cams(raxel_mc, order), **_kw_mc)
        rays_only, _ = model_mc(hidden_states_rgb=x_rgb_mc, rays_rgb=_perm_cams(rays_rgb_mc, order),
                                raxel_context=raxel_mc, **_kw_mc)
    d_equiv = (joint_mc - _perm_cams(base_mc, order)).abs().max().item()
    assert d_equiv < 1e-5, f"not equivariant to a joint camera permutation ({d_equiv:.2e})"
    assert not torch.allclose(rays_only, base_mc, atol=1e-5), \
        "permuting the RAYS alone left the output unchanged -> the PE does not distinguish cameras"
    print(f"  camera identity: joint perm equivariant ({d_equiv:.1e}), rays-only perm changes output : OK")

    # (4) GRADIENTS. At exactly step 0 tanh(gate)=0, so dL/d(to_out) IS zero -- that is ReZero, not a
    # dead module: the gate itself has a live gradient (to_out keeps its LTX weights, so the attention
    # output is non-zero) and to_out starts learning the moment the gate leaves 0. The dead case of
    # errors.md is zero gate AND zero-init out-proj, where BOTH stay zero forever. Pin both halves.
    grad_mc = copy.deepcopy(vanilla)
    patch_transformer_for_dual_branch(grad_mc, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                      num_cameras=NC)
    grad_mc.requires_grad_(False)
    for _n, _p in grad_mc.named_parameters():
        if "inter_cam" in _n or "inter_cross_attn" in _n:
            _p.requires_grad_(True)
    g0 = grad_mc.transformer_blocks[0]
    out0, _ = grad_mc(hidden_states_rgb=x_rgb_mc, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                      timestep_lidar=s_lidar, rays_rgb=rays_rgb_mc, rays_lidar=rays_lidar,
                      raxel_context=raxel_mc, **common_mc)
    out0.square().mean().backward()
    assert g0.inter_cam_gate.weight.grad is not None and g0.inter_cam_gate.weight.grad.abs().max() > 0, \
        "inter_cam_gate.weight has no gradient at step 0 -> the module is dead"
    assert g0.inter_cam_gate.bias.grad is not None and g0.inter_cam_gate.bias.grad.abs().max() > 0, \
        "inter_cam_gate.bias has no gradient at step 0 -> the module is dead"
    assert g0.inter_cam_attn.to_out[0].weight.grad.abs().max() == 0, \
        "to_out gradient should be exactly 0 while tanh(gate)==0 (ReZero)"
    grad_mc.zero_grad(set_to_none=True)
    with torch.no_grad():
        for blk in grad_mc.transformer_blocks:
            blk.inter_cam_gate.bias.fill_(0.3)               # open the gate
    out1, _ = grad_mc(hidden_states_rgb=x_rgb_mc, hidden_states_lidar=x_lidar, timestep_rgb=s_rgb,
                      timestep_lidar=s_lidar, rays_rgb=rays_rgb_mc, rays_lidar=rays_lidar,
                      raxel_context=raxel_mc, **common_mc)
    out1.square().mean().backward()
    assert g0.inter_cam_attn.to_out[0].weight.grad.abs().max() > 0, \
        "to_out still has no gradient once the gate is open -> dead module"
    print("  inter-cam gradients: gate live at step 0, to_out wakes up when the gate opens : OK")

    # (5) THE GATE IS A FUNCTION OF tau (that is the whole point of not using a scalar).
    prof = inter_cam_gate_profile(model_mc, timesteps=(0.1, 0.9))
    assert prof is not None and set(prof) == {"t=0.10", "t=0.90"}, f"bad gate profile: {prof}"
    assert abs(prof["t=0.10"][0] - prof["t=0.90"][0]) > 1e-6, \
        "the gate is identical at t=0.1 and t=0.9 -> it is not reading the timestep"
    assert inter_cam_gate_profile(model) is None, "gate profile should be None on a 1-camera model"
    # ... and it is CONSTANT across tokens when the timestep is uniform (== the per-sample scalar).
    with torch.no_grad():
        _tt, _ = model_mc.time_embed(torch.full((B * NC * L_r,), 300.0), batch_size=B * NC,
                                     hidden_dtype=torch.float32)
        _tt = _tt.view(B * NC, L_r, -1)
        _g = torch.tanh(model_mc.transformer_blocks[0].inter_cam_gate(_tt))
    assert (_g - _g[:, :1]).abs().max().item() < 1e-6, "gate varies across tokens at a uniform timestep"
    print(f"  gate(tau): t=0.1 -> {prof['t=0.10'][0]:+.4f} vs t=0.9 -> {prof['t=0.90'][0]:+.4f}, "
          "constant over tokens at uniform t : OK")

    # (6) TIE the frozen inter-cam base onto attn1 (0.88 GB at 2B) + forward bit-identical.
    with torch.no_grad():
        pre_mc, pre_mc_l = model_mc(hidden_states_rgb=x_rgb_mc, hidden_states_lidar=x_lidar,
                                    timestep_rgb=s_rgb, timestep_lidar=s_lidar, rays_rgb=rays_rgb_mc,
                                    rays_lidar=rays_lidar, raxel_context=raxel_mc, **common_mc)
    model_mc.requires_grad_(False)
    for _n, _p in model_mc.named_parameters():          # only the gate + inter-modal CA are trainable
        if "inter_cam_gate" in _n or "inter_cross_attn" in _n:
            _p.requires_grad_(True)
    freed_mc = tie_inter_cam_frozen_base(model_mc)
    assert freed_mc > 0, "inter-cam tie freed 0 bytes"
    _b0 = model_mc.transformer_blocks[0]
    assert _b0.inter_cam_attn.to_q.weight.data_ptr() == _b0.attn1.to_q.weight.data_ptr(), \
        "inter_cam_attn.to_q is not aliased onto attn1.to_q"
    assert tie_inter_cam_frozen_base(model_mc) == 0, "tie is not idempotent"
    with torch.no_grad():
        post_mc, post_mc_l = model_mc(hidden_states_rgb=x_rgb_mc, hidden_states_lidar=x_lidar,
                                      timestep_rgb=s_rgb, timestep_lidar=s_lidar, rays_rgb=rays_rgb_mc,
                                      rays_lidar=rays_lidar, raxel_context=raxel_mc, **common_mc)
    assert torch.equal(post_mc, pre_mc) and torch.equal(post_mc_l, pre_mc_l), "inter-cam tie changed the forward"
    print(f"  inter-cam frozen-base tie OK (freed {freed_mc} B, aliased onto attn1, forward bit-identical)")

    # (7) SELF-DESCRIBING save/load: the gate is the marker; the attention base is NOT saved (it is a
    # frozen tied copy of attn1, rebuilt identically by the patch) -> a rebuilt model reproduces the run.
    with tempfile.TemporaryDirectory() as td:
        pmc = Path(td) / "mc.safetensors"
        save_dual_branch_modules(model_mc, pmc)
        fmc = dual_modules_injection_flags(pmc)
        assert fmc["inter_cam"], f"inter_cam not detected in the checkpoint: {fmc}"
        from safetensors import safe_open as _sopen
        with _sopen(str(pmc), framework="pt") as _f:
            _keys = list(_f.keys())
        assert not any(".inter_cam_attn." in k for k in _keys), \
            "inter_cam_attn base weights were saved (they must come from attn1 + LoRA)"
        mc2 = copy.deepcopy(vanilla)
        patch_transformer_for_dual_branch(mc2, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                          num_cameras=NC)
        load_dual_branch_modules(mc2, pmc)
        with torch.no_grad():
            r_mc2, l_mc2 = mc2(hidden_states_rgb=x_rgb_mc, hidden_states_lidar=x_lidar,
                               timestep_rgb=s_rgb, timestep_lidar=s_lidar, rays_rgb=rays_rgb_mc,
                               rays_lidar=rays_lidar, raxel_context=raxel_mc, **common_mc)
        assert torch.allclose(r_mc2, post_mc, atol=1e-6) and torch.allclose(l_mc2, post_mc_l, atol=1e-6), \
            "multi-cam save/load round-trip broken"
    print("  multi-cam save/load: gate round-trips, base rebuilt from attn1, flag self-describing : OK")

    # (8) The LiDAR branch must NOT carry inter-cam modules (unused params break DDP / DeepSpeed).
    assert not any("inter_cam" in n for n, _ in model_mc.lidar_branch.named_parameters()), \
        "the LiDAR branch carries inter-cam parameters -> unused-parameter crash under DDP/ZeRO"
    print("  LiDAR branch free of inter-cam modules (no unused params under DDP/ZeRO) : OK")

    with tempfile.TemporaryDirectory() as td:
        pmc2 = Path(td) / "mc2.safetensors"
        save_dual_branch_modules(model_mc, pmc2)
        mc_1cam = copy.deepcopy(vanilla)
        patch_transformer_for_dual_branch(mc_1cam, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32)
        try:
            load_dual_branch_modules(mc_1cam, pmc2)
        except RuntimeError as e:
            assert "MULTI-CAMERA" in str(e), f"wrong error for a ring ckpt in a 1-cam model: {e}"
        else:
            raise AssertionError(
                "loading a 6-camera checkpoint into a 1-camera model did NOT raise -> the "
                "inter-camera attention would be silently dropped at inference")
    print("  ring ckpt loaded into a 1-camera model fails loud (no silent architecture drop) : OK")

    # ======================================================================================
    # DEPTH RING on the 2nd branch (..._joint_rgb_depth_ring6): the RGB branch stays ONE camera,
    # the 2nd branch carries NL views. Per 2nd-branch block: intra-cam LTX self-attn -> inter-cam
    # pass restricted to the RING NEIGHBOURS at the same latent frame -> inter-modal cross-attn with
    # the front RGB (all NL views at once) -> text CA + FFN.
    # ======================================================================================
    NL = 5                                    # 5 views: with neighbours=1 each sees 3 of 5 (mask non-trivial)
    NB = 1
    HW_l = h_l * w_l
    x_dep = torch.randn(B, NL * L_l, C)
    rays_dep = torch.randn(B, NL * L_l, 6)
    rays_dep[..., 3:6] = F.normalize(rays_dep[..., 3:6], dim=-1)
    common_dr = dict(common)
    common_dr["num_cameras_lidar"] = NL

    def _patch_dr(m, neighbors=NB, n_l=NL):
        return patch_transformer_for_dual_branch(m, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
                                                 num_cameras_lidar=n_l, lidar_inter_cam_neighbors=neighbors)

    model_dr = _patch_dr(copy.deepcopy(vanilla))
    dr_kw = dict(hidden_states_rgb=x_rgb, timestep_rgb=s_rgb, rays_rgb=rays_rgb, raxel_context=raxel_ctx)

    # (DR1) WARM-START at several timesteps: RGB == vanilla single view, depth == NL independent
    # vanilla forwards (one per view) -- the gates are functions of temb, one t would prove nothing.
    for _t in (5, 500, 995):
        s_dr = torch.full((B,), _t, dtype=torch.long)
        with torch.no_grad():
            v_dep = vanilla(hidden_states=x_dep.reshape(B * NL, L_l, C), timestep=s_dr.repeat_interleave(NL),
                            encoder_hidden_states=ehs.repeat_interleave(NL, dim=0),
                            encoder_attention_mask=eam.repeat_interleave(NL, dim=0),
                            num_frames=nf_l, height=h_l, width=w_l,
                            rope_interpolation_scale=rope, return_dict=False)[0]
            o_r, o_d = model_dr(hidden_states_lidar=x_dep, timestep_lidar=s_dr, rays_lidar=rays_dep,
                                **dr_kw, **common_dr)
        assert o_d.shape == (B, NL * L_l, C), f"depth-ring output shape {tuple(o_d.shape)}"
        d_dr = (o_d.reshape(B * NL, L_l, C) - v_dep).abs().max().item()
        d_dr_rgb = (o_r - v_rgb).abs().max().item()
        assert d_dr < 1e-4, f"depth-ring warm-start broken at t={_t} (max|d|={d_dr:.2e})"
        assert d_dr_rgb < 1e-4, f"depth-ring model: RGB warm-start broken at t={_t} ({d_dr_rgb:.2e})"
    print(f"  depth ring step-0 == 1 vanilla RGB + {NL} vanilla depth views, t in (5,500,995) : OK "
          f"(max|d| depth {d_dr:.2e}, rgb {d_dr_rgb:.2e})")

    # (DR2) THE MASK: cyclic ring distance, self included, and nothing else.
    _m = ring_neighbour_mask(NL, 1, NB)
    _exp = torch.tensor([[min(abs(i - j), NL - abs(i - j)) <= NB for j in range(NL)] for i in range(NL)])
    assert torch.equal(_m, _exp), f"ring mask wrong:\n{_m.int()}"
    assert _m[0, NL - 1] and _m[NL - 1, 0], "the ring is not cyclic (first and last views not adjacent)"
    assert not _m[0, 2], "a view at ring distance 2 is allowed with neighbours=1"
    assert ring_neighbour_mask(NL, 3, 2) is None and ring_neighbour_mask(6, 3, None) is None, \
        "a neighbourhood covering every view must give NO mask (flash path)"
    assert ring_neighbour_mask(6, 1, 1).sum().item() == 6 * 3, "6 views x (self + 2 neighbours) expected"
    print("  ring-neighbour mask: cyclic, self + 2 neighbours, None when it covers all views : OK")

    # (DR3) LAYOUT: the grouped masked pass on the 2nd branch == ONE full-sequence attention whose mask
    # is "same latent frame AND ring distance <= NB", built token by token from (cam, t) indices.
    _lblk0 = model_dr.lidar_branch.transformer_blocks[0]
    _modl = _lblk0.inter_cam_attn
    _gd_l, _hd_l = model_dr._dual_inter_cam_rre_geom_dim, model_dr._dual_head_dim
    _Dl = model_dr.proj_in.out_features
    _tp_l = latent_frame_index(nf_l, h_l, w_l).repeat(NL)[None].expand(B, -1)       # (B, NL*L_l)
    _cam_l = torch.arange(NL).repeat_interleave(L_l)                                 # (NL*L_l,)
    _hid_dr = torch.randn(B, NL * L_l, _Dl)
    _x_cam_l = _hid_dr.reshape(B * NL, L_l, _Dl)
    _tp_g_l = torch.arange(nf_l, dtype=torch.float32).view(1, nf_l, 1).expand(B, nf_l, NL * HW_l).reshape(
        B * nf_l, NL * HW_l)
    _mask_g = ring_neighbour_mask(NL, HW_l, NB)
    with torch.no_grad():
        _fns_l = _mk_self_rre(_cams_to_frame_groups(rays_dep.reshape(B * NL, L_l, 6), NL, nf_l, HW_l),
                              _tp_g_l, _hd_l, geom_dim=_gd_l)
        _out_gl = _modl(_cams_to_frame_groups(_x_cam_l, NL, nf_l, HW_l), _fns_l[0], _fns_l[1], _fns_l[1],
                        _fns_l[2], attn_mask=_mask_g)
        _out_gl = _frame_groups_to_cams(_out_gl, NL, nf_l, HW_l).reshape(B, NL * L_l, _Dl)
        _aq, _akv, _ao = _mk_self_rre(rays_dep, _tp_l, _hd_l, geom_dim=_gd_l)
        _h = _modl.x_norm(_hid_dr)
        _Q = _modl.norm_q(_modl.to_q(_h)).unflatten(-1, (_modl.heads, _modl.head_dim)).transpose(1, 2)
        _K = _modl.norm_k(_modl.to_k(_h)).unflatten(-1, (_modl.heads, _modl.head_dim)).transpose(1, 2)
        _V = _modl.to_v(_h).unflatten(-1, (_modl.heads, _modl.head_dim)).transpose(1, 2)
        _dcam = (_cam_l[:, None] - _cam_l[None, :]).abs()
        _dcam = torch.minimum(_dcam, NL - _dcam)
        _full_mask = (_tp_l[0][:, None] == _tp_l[0][None, :]) & (_dcam <= NB)
        _o = F.scaled_dot_product_attention(_aq(_Q), _akv(_K), _akv(_V), attn_mask=_full_mask[None, None])
        _o = _ao(_o).transpose(1, 2).reshape(B, -1, _modl.heads * _modl.head_dim)
        _ref_l = _modl.to_out[1](_modl.to_out[0](_o))
        # negative controls: all views (no mask) and a NON-cyclic neighbourhood must both diverge
        _all = _modl(_cams_to_frame_groups(_x_cam_l, NL, nf_l, HW_l), _fns_l[0], _fns_l[1], _fns_l[1], _fns_l[2])
        _lin = (_cam_l[:, None] - _cam_l[None, :]).abs() <= NB
        _o_lin = F.scaled_dot_product_attention(
            _aq(_Q), _akv(_K), _akv(_V),
            attn_mask=((_tp_l[0][:, None] == _tp_l[0][None, :]) & _lin)[None, None])
        _o_lin = _modl.to_out[1](_modl.to_out[0](_ao(_o_lin).transpose(1, 2).reshape(B, -1, _modl.heads * _modl.head_dim)))
    d_lay_l = (_out_gl - _ref_l).abs().max().item()
    assert d_lay_l < 1e-5, f"grouped masked depth inter-cam != explicit full attention ({d_lay_l:.2e})"
    _all = _frame_groups_to_cams(_all, NL, nf_l, HW_l).reshape(B, NL * L_l, _Dl)
    assert not torch.allclose(_all, _out_gl, atol=1e-5), "dropping the neighbour mask changed nothing"
    assert not torch.allclose(_o_lin, _out_gl, atol=1e-5), "a non-cyclic neighbourhood gave the same result"
    print(f"  depth inter-cam grouped+masked == explicit (frame AND ring-distance) attention : OK "
          f"(Δ={d_lay_l:.2e}; no-mask and non-cyclic controls diverge)")

    # (DR4) LOCALITY of one pass: view 0's output responds to its neighbours (1 and NL-1, the wrap) and
    # is invariant to a view at ring distance 2 -- the functional meaning of the mask.
    with torch.no_grad():
        for blk in model_dr.lidar_branch.transformer_blocks:
            blk.inter_cam_gate.weight.normal_(0, 0.05)
            blk.inter_cam_gate.bias.fill_(0.5)
    _temb_l = torch.randn(B * NL, 1, _lblk0.inter_cam_gate.in_features)
    _fns_l4 = _mk_self_rre(_cams_to_frame_groups(rays_dep.reshape(B * NL, L_l, 6), NL, nf_l, HW_l),
                           _tp_g_l, _hd_l, geom_dim=_gd_l)
    _fns_l4 = (_fns_l4[0], _fns_l4[1], _fns_l4[1], _fns_l4[2])

    def _pass_l(xc):
        with torch.no_grad():
            return _inter_cam(_lblk0, xc, _temb_l, _fns_l4, NL, nf_l, HW_l, _mask_g).view(B, NL, L_l, _Dl)

    _base_p = _pass_l(_x_cam_l)

    def _bump(cam):
        x = _x_cam_l.clone().view(B, NL, L_l, _Dl)
        x[:, cam] += 1.0
        return _pass_l(x.reshape(B * NL, L_l, _Dl))

    assert torch.allclose(_bump(2)[:, 0], _base_p[:, 0], atol=1e-6), "view 0 reads view 2 (ring distance 2)"
    assert not torch.allclose(_bump(1)[:, 0], _base_p[:, 0], atol=1e-5), "view 0 does not read its neighbour 1"
    assert not torch.allclose(_bump(NL - 1)[:, 0], _base_p[:, 0], atol=1e-5), \
        "view 0 does not read its wrap-around neighbour (the ring is not closed)"
    print("  depth inter-cam locality: reads views 1 and NL-1 (wrap), blind to view 2 : OK")

    # (DR5) the views must be told apart by their RAYS (gates open): a rays-only permutation of the
    # depth views changes the output; the RGB branch carries NO inter-cam module (unused params).
    with torch.no_grad():
        _b_r, _b_d = model_dr(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep,
                              **dr_kw, **common_dr)
        _perm = [1, 0, 2, 3, 4]
        _rays_p = rays_dep.view(B, NL, L_l, 6)[:, _perm].reshape(B, NL * L_l, 6)
        _p_r, _p_d = model_dr(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=_rays_p,
                              **dr_kw, **common_dr)
    assert not torch.allclose(_p_d, _b_d, atol=1e-5), "depth views not distinguished by their rays"
    assert not any("inter_cam" in n for n, _ in model_dr.named_parameters() if not n.startswith("lidar_branch.")), \
        "the single-view RGB branch carries inter-cam parameters (unused -> DDP/ZeRO crash)"
    print("  depth views distinguished by rays; RGB branch free of inter-cam modules : OK")

    # (DR6) GRADIENTS at step 0 on the 2nd-branch gate (ReZero: gate live, to_out 0 until it opens).
    grad_dr = _patch_dr(copy.deepcopy(vanilla))
    grad_dr.requires_grad_(False)
    for _n, _p in grad_dr.named_parameters():
        if "inter_cam" in _n or "inter_cross_attn" in _n:
            _p.requires_grad_(True)
    _g0l = grad_dr.lidar_branch.transformer_blocks[0]
    _, _od0 = grad_dr(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
    _od0.square().mean().backward()
    assert _g0l.inter_cam_gate.weight.grad is not None and _g0l.inter_cam_gate.weight.grad.abs().max() > 0, \
        "depth inter_cam_gate has no gradient at step 0 -> dead module"
    assert _g0l.inter_cam_attn.to_out[0].weight.grad.abs().max() == 0, \
        "depth inter-cam to_out gradient should be exactly 0 while tanh(gate)==0"
    print("  depth inter-cam gradients: gate live at step 0 : OK")

    # (DR7) GATE PROFILE per branch.
    prof_l = inter_cam_gate_profile(model_dr, timesteps=(0.1, 0.9), branch="lidar")
    assert prof_l is not None and abs(prof_l["t=0.10"][0] - prof_l["t=0.90"][0]) > 1e-6, f"bad profile {prof_l}"
    assert inter_cam_gate_profile(model_dr, branch="rgb") is None, "RGB profile must be None (no RGB ring)"
    print("  depth gate profile reads the 2nd branch's timestep; RGB profile None : OK")

    # (DR8) TIE: LiDAR-branch tie first (must SKIP the depth inter-cam modules instead of KeyError-ing on
    # them), then the inter-cam tie onto attn1 -> every copy shares ONE tensor, forward bit-identical.
    with torch.no_grad():
        pre_dr = model_dr(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
    model_dr.requires_grad_(False)
    for _n, _p in model_dr.named_parameters():
        if "inter_cam_gate" in _n or "inter_cross_attn" in _n:
            _p.requires_grad_(True)
    freed_l = tie_lidar_branch_frozen_base(model_dr)
    freed_c = tie_inter_cam_frozen_base(model_dr)
    assert freed_l > 0 and freed_c > 0, f"depth-ring ties freed nothing ({freed_l}, {freed_c})"
    assert _lblk0.inter_cam_attn.to_q.weight.data_ptr() == model_dr.transformer_blocks[0].attn1.to_q.weight.data_ptr(), \
        "depth inter_cam_attn.to_q not aliased onto the (shared) attn1.to_q"
    assert tie_inter_cam_frozen_base(model_dr) == 0, "depth-ring inter-cam tie is not idempotent"
    with torch.no_grad():
        post_dr = model_dr(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
    assert torch.equal(post_dr[0], pre_dr[0]) and torch.equal(post_dr[1], pre_dr[1]), "depth-ring ties changed the forward"
    print(f"  depth-ring ties: LiDAR tie skips the ring modules, inter-cam tie aliases them "
          f"(freed {freed_l} + {freed_c} B), forward bit-identical : OK")

    # (DR9) SELF-DESCRIBING checkpoint + both failure directions.
    with tempfile.TemporaryDirectory() as td:
        pdr = Path(td) / "dr.safetensors"
        save_dual_branch_modules(model_dr, pdr)
        fdr = dual_modules_injection_flags(pdr)
        assert fdr["inter_cam_lidar"] and not fdr["inter_cam"], f"depth-ring flags wrong: {fdr}"
        assert dual_modules_lidar_ring_meta(pdr) == (NL, NB, False, 1), \
            f"ring meta wrong: {dual_modules_lidar_ring_meta(pdr)}"
        # an RGB-ring checkpoint (..._ring6) must keep reporting an RGB ring only
        pmc3 = Path(td) / "mc3.safetensors"
        save_dual_branch_modules(model_mc, pmc3)
        fmc3 = dual_modules_injection_flags(pmc3)
        assert fmc3["inter_cam"] and not fmc3["inter_cam_lidar"], f"RGB-ring flags wrong: {fmc3}"
        assert dual_modules_lidar_ring_meta(pmc3) is None, "an RGB-ring checkpoint reports a depth ring"
        dr2 = _patch_dr(copy.deepcopy(vanilla))
        load_dual_branch_modules(dr2, pdr)
        with torch.no_grad():
            r_dr2 = dr2(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
        assert torch.allclose(r_dr2[0], post_dr[0], atol=1e-6) and torch.allclose(r_dr2[1], post_dr[1], atol=1e-6), \
            "depth-ring save/load round-trip broken"
        for bad, why in ((_patch_dr(copy.deepcopy(vanilla), neighbors=None), "DIFFERENT neighbour mask"),
                         (patch_transformer_for_dual_branch(copy.deepcopy(vanilla), inject_raxel=True,
                                                            raxel_dim=C, raxel_hidden_dim=32), "1-view 2nd branch")):
            try:
                load_dual_branch_modules(bad, pdr)
            except RuntimeError as e:
                assert "neighbours" in str(e) or "DEPTH RING" in str(e).upper() or "2nd-BRANCH" in str(e), \
                    f"wrong error for a depth-ring ckpt in a model with a {why}: {e}"
            else:
                raise AssertionError(f"a depth-ring checkpoint loaded into a model with a {why} did NOT raise")
        p1 = Path(td) / "one.safetensors"
        save_dual_branch_modules(model, p1)
        try:
            load_dual_branch_modules(_patch_dr(copy.deepcopy(vanilla)), p1)
        except RuntimeError as e:
            assert "NO 2nd-branch inter_cam_gate" in str(e), f"wrong error for a 1-view ckpt in a ring model: {e}"
        else:
            raise AssertionError("a 1-view checkpoint loaded into a depth-ring model did NOT raise")
    print("  depth-ring checkpoint: flags + (n, neighbours) meta self-describing, round-trip exact, "
          "mismatched mask / 1-view model / 1-view ckpt all fail loud : OK")

    # ======================================================================================
    # INTER-MODAL CROSS-ATTN CONNECTIVITY MASK (lidar_cross_attn_front_local_time, 2026-09-12):
    # the front depth view keeps DENSE cross-attn with RGB (over the whole clip); the other NL-1
    # views only exchange information with RGB tokens AT THE SAME LATENT FRAME. Same
    # InterModalCrossAttention weights in both directions -- only the SDPA attn_mask changes.
    # ======================================================================================
    def _patch_fl(m, n_l=NL):
        return patch_transformer_for_dual_branch(
            m, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32,
            num_cameras_lidar=n_l, lidar_inter_cam_neighbors=NB, lidar_cross_attn_front_local_time=True)

    model_fl = _patch_fl(copy.deepcopy(vanilla))
    # non-zero inter_cross_attn weights on both branches (default is zero-init -> the mask would be
    # unobservable through an identically-zero residual).
    with torch.no_grad():
        for blk in model_fl.transformer_blocks:
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
        for blk in model_fl.lidar_branch.transformer_blocks:
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)

    # (FL1) THE MASK ITSELF: front camera (index 0) unconditionally allowed; other views only at the
    # SAME latent frame as the rgb query; lidar2rgb is exactly the transpose of rgb2lidar.
    _frame_rgb_tok = torch.arange(nf_r).repeat_interleave(h_r * w_r)
    _cam_dep_tok, _frame_dep_tok = ring_token_layout(NL, nf_l, h_l * w_l, h_l * w_l)
    _m_r2l, _m_l2r = front_camera_local_time_masks(_frame_rgb_tok, _cam_dep_tok, _frame_dep_tok)
    assert torch.equal(_m_r2l, _m_l2r.transpose(0, 1)), "lidar2rgb mask is not the transpose of rgb2lidar"
    _frame_rgb = latent_frame_index(nf_r, h_r, w_r)
    _frame_dep = latent_frame_index(nf_l, h_l, w_l).repeat(NL)
    _cam_dep = torch.arange(NL).repeat_interleave(h_l * w_l * nf_l)
    _exp_fl = (_cam_dep == 0)[None, :] | (_frame_rgb[:, None] == _frame_dep[None, :])
    assert torch.equal(_m_r2l, _exp_fl), "front-local-time mask does not match the (front OR same-frame) rule"
    assert _m_r2l[:, :L_l].all(), "the front camera's depth tokens must be reachable from EVERY rgb frame"
    assert not _m_r2l[:, L_l:2 * L_l].all(), "a non-front view must NOT be reachable from every rgb frame"
    print("  front-local-time mask: front camera unrestricted, other views frame-matched, symmetric "
          "transpose : OK")

    # (FL2) LOCALITY OF THE DIRECT CROSS-ATTN EDGE, on one InterModalCrossAttention call. Tested at the
    # module level ON PURPOSE: through the whole model the property does NOT hold, and must not be
    # expected to -- each branch's own LTX self-attn (step 1 of the block, BEFORE the cross-attn) mixes
    # all latent frames of a view, so rgb frame 1 already sits inside rgb frame 0 when a non-front depth
    # view reads rgb frame 0. The mask restricts the direct rgb<->depth edge only, not these 2-hop paths.
    _ident = lambda t: t
    _fns_id = (_ident, _ident, _ident, _ident)
    _Dm = model_fl.proj_in.out_features
    _ica_l = model_fl.lidar_branch.transformer_blocks[0].inter_cross_attn   # depth queries, rgb keys
    _ica_r = model_fl.transformer_blocks[0].inter_cross_attn                # rgb queries, depth keys
    _hd = torch.randn(B, NL * L_l, _Dm)
    _hr = torch.randn(B, L_r, _Dm)

    def _bump_frame(x, n_views, t_lat, hw, view, frame):
        x = x.clone().view(B, n_views, t_lat, hw, _Dm)
        x[:, view, frame] += 1.0
        return x.view(B, n_views * t_lat * hw, _Dm)

    with torch.no_grad():
        _d0 = _ica_l(_hd, _hr, *_fns_id, attn_mask=_m_l2r).view(B, NL, nf_l, h_l * w_l, _Dm)
        _d1 = _ica_l(_hd, _bump_frame(_hr, 1, nf_r, h_r * w_r, 0, 1), *_fns_id,
                     attn_mask=_m_l2r).view(B, NL, nf_l, h_l * w_l, _Dm)            # rgb frame 1 bumped
        _r0 = _ica_r(_hr, _hd, *_fns_id, attn_mask=_m_r2l).view(B, nf_r, h_r * w_r, _Dm)
        _r1 = _ica_r(_hr, _bump_frame(_hd, NL, nf_l, h_l * w_l, 1, 1), *_fns_id,
                     attn_mask=_m_r2l).view(B, nf_r, h_r * w_r, _Dm)                 # view 1, frame 1 bumped
        _r2 = _ica_r(_hr, _bump_frame(_hd, NL, nf_l, h_l * w_l, 0, 1), *_fns_id,
                     attn_mask=_m_r2l).view(B, nf_r, h_r * w_r, _Dm)                 # FRONT, frame 1 bumped
    assert not torch.allclose(_d0[:, 0, 0], _d1[:, 0, 0], atol=1e-6), "front depth frame 0 blind to rgb frame 1"
    assert not torch.allclose(_d0[:, 1, 1], _d1[:, 1, 1], atol=1e-6), "view 1 frame 1 blind to rgb frame 1"
    assert torch.allclose(_d0[:, 1, 0], _d1[:, 1, 0], atol=1e-6), "view 1 frame 0 reads rgb frame 1 (leak)"
    assert torch.allclose(_r0[:, 0], _r1[:, 0], atol=1e-6), "rgb frame 0 reads view 1 frame 1 (leak)"
    assert not torch.allclose(_r0[:, 1], _r1[:, 1], atol=1e-6), "rgb frame 1 blind to view 1 frame 1"
    assert not torch.allclose(_r0[:, 0], _r2[:, 0], atol=1e-6), "rgb frame 0 blind to FRONT frame 1"
    # The BLOCKS implementation (only the allowed pairs computed, what the forward runs) == the mask.
    _b_r2l, _b_l2r = front_camera_local_time_blocks(_frame_rgb_tok, _cam_dep_tok, _frame_dep_tok, nf_r)
    with torch.no_grad():
        _d0b = _ica_l(_hd, _hr, *_fns_id, blocks=_b_l2r).view(B, NL, nf_l, h_l * w_l, _Dm)
        _r0b = _ica_r(_hr, _hd, *_fns_id, blocks=_b_r2l).view(B, nf_r, h_r * w_r, _Dm)
    d_blk = max((_d0b - _d0).abs().max().item(), (_r0b - _r0).abs().max().item())
    assert d_blk < 1e-5, f"blocked cross-attn != masked cross-attn (max|d|={d_blk:.2e})"
    _pairs_blk = sum(q.numel() * k.shape[1] for q, k in _b_r2l[0])
    assert _pairs_blk == int(_m_r2l.sum()), f"blocks compute {_pairs_blk} pairs, the mask allows {int(_m_r2l.sum())}"
    print(f"  front-local-time direct edge: front view full, other views frame-matched, both directions; "
          f"blocks == mask (max|d|={d_blk:.1e}), blocks compute exactly the allowed pairs : OK")

    # (FL2b) WIRING: the real forward hands exactly these masks to both branches' cross-attn, a
    # dense ring model hands None, and with identical weights the flag changes the output.
    _seen = {}

    def _cap(name):
        def _h(mod, args, kwargs):
            _seen[name] = (kwargs.get("attn_mask"), kwargs.get("blocks"))
        return _h

    def _forward_capturing(m):
        _seen.clear()
        hooks = [m.transformer_blocks[0].inter_cross_attn.register_forward_pre_hook(_cap("rgb"), with_kwargs=True),
                 m.lidar_branch.transformer_blocks[0].inter_cross_attn.register_forward_pre_hook(
                     _cap("lidar"), with_kwargs=True)]
        with torch.no_grad():
            out = m(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
        for hk in hooks:
            hk.remove()
        return out

    _on = _forward_capturing(model_fl)
    assert _seen["rgb"][0] is None and _seen["rgb"][1] is not None and _seen["lidar"][1] is not None, \
        "the forward did not pass the front-local-time BLOCKS (and no mask) to the inter-modal cross-attn"
    model_fl._dual_front_local_impl = "mask"
    _on_mask = _forward_capturing(model_fl)
    assert torch.equal(_seen["rgb"][0], _m_r2l) and torch.equal(_seen["lidar"][0], _m_l2r), \
        "the mask reference path did not receive the expected masks"
    del model_fl._dual_front_local_impl
    d_impl = max((_on[0] - _on_mask[0]).abs().max().item(), (_on[1] - _on_mask[1]).abs().max().item())
    assert d_impl < 1e-5, f"whole-model forward: blocks != mask ({d_impl:.2e})"
    model_fl._dual_lidar_cross_attn_front_local_time = False
    _off = _forward_capturing(model_fl)
    model_fl._dual_lidar_cross_attn_front_local_time = True
    assert _seen["rgb"] == (None, None) and _seen["lidar"] == (None, None), "flag off must give the dense cross-attn"
    assert not torch.allclose(_on[1], _off[1], atol=1e-5) and not torch.allclose(_on[0], _off[0], atol=1e-5), \
        "the front-local-time connectivity does not change the forward (same weights, flag on vs off)"
    print(f"  front-local-time wiring: blocks reach both branches' cross-attn, whole forward == mask "
          f"reference ({d_impl:.1e}), dense when off, output changes : OK")

    # (FL3) SELF-DESCRIBING checkpoint: the ring meta carries the front_local_time bit; a mismatch
    # between checkpoint and patched model fails loud in BOTH directions; a pre-2026-09-12 (2-element,
    # no bit) meta tensor loads as front_local_time=False without error.
    with tempfile.TemporaryDirectory() as td:
        pfl = Path(td) / "fl.safetensors"
        save_dual_branch_modules(model_fl, pfl)
        assert dual_modules_lidar_ring_meta(pfl) == (NL, NB, True, 1), \
            f"front-local-time ring meta wrong: {dual_modules_lidar_ring_meta(pfl)}"
        fl2 = _patch_fl(copy.deepcopy(vanilla))
        load_dual_branch_modules(fl2, pfl)
        with torch.no_grad():
            r_fl1 = model_fl(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
            r_fl2 = fl2(hidden_states_lidar=x_dep, timestep_lidar=s_lidar, rays_lidar=rays_dep, **dr_kw, **common_dr)
        assert torch.allclose(r_fl1[0], r_fl2[0], atol=1e-6) and torch.allclose(r_fl1[1], r_fl2[1], atol=1e-6), \
            "front-local-time checkpoint save/load round-trip broken"
        try:
            load_dual_branch_modules(_patch_dr(copy.deepcopy(vanilla)), pfl)
        except RuntimeError as e:
            assert "front_local_time" in str(e), f"wrong error for a front-local-time ckpt in a dense-mask model: {e}"
        else:
            raise AssertionError("a front-local-time checkpoint loaded into a dense-mask model did NOT raise")
        pdr2 = Path(td) / "dr2.safetensors"
        save_dual_branch_modules(model_dr, pdr2)
        try:
            load_dual_branch_modules(_patch_fl(copy.deepcopy(vanilla)), pdr2)
        except RuntimeError as e:
            assert "front_local_time" in str(e), f"wrong error for a dense-mask ckpt in a front-local-time model: {e}"
        else:
            raise AssertionError("a dense-mask checkpoint loaded into a front-local-time model did NOT raise")
        from safetensors.torch import load_file, save_file
        old_state = dict(load_file(str(pdr2)))
        old_state[_LIDAR_RING_META] = old_state[_LIDAR_RING_META][:2].clone()  # pre-2026-09-12 shape
        pold = Path(td) / "old.safetensors"
        save_file(old_state, str(pold))
        assert dual_modules_lidar_ring_meta(pold) == (NL, NB, False, 1), \
            f"a truncated (2-element) ring meta must read front_local_time=False: {dual_modules_lidar_ring_meta(pold)}"
        load_dual_branch_modules(_patch_dr(copy.deepcopy(vanilla)), pold)  # must not raise
    print("  front-local-time checkpoint: self-describing meta, round-trip exact, mismatch both "
          "directions fail loud, pre-2026-09-12 (2-element) meta reads as False : OK")

    # ======================================================================================
    # REDUCED-RESOLUTION SIDE VIEWS (lidar_other_views_downsample = 2, user decision 2026-09-12): the
    # front depth view keeps (nf_l, h_l, w_l), the NL-1 others are on (nf_l, h_l/2, w_l/2). The branch
    # stays FLAT; attn1 runs once per view size, the inter-cam groups come from an index permutation,
    # and the front-local cross-attn runs by blocks.
    # ======================================================================================
    FD = 2
    hs_l, ws_l = h_l // FD, w_l // FD
    L_fr, L_ot = nf_l * h_l * w_l, nf_l * hs_l * ws_l
    L_hr = L_fr + (NL - 1) * L_ot
    x_hr = torch.randn(B, L_hr, C)
    rays_hr = torch.randn(B, L_hr, 6)
    rays_hr[..., 3:6] = F.normalize(rays_hr[..., 3:6], dim=-1)

    def _patch_hr(m, down=FD, front_local=True):
        return patch_transformer_for_dual_branch(
            m, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32, num_cameras_lidar=NL,
            lidar_inter_cam_neighbors=NB, lidar_cross_attn_front_local_time=front_local,
            lidar_other_views_downsample=down)

    model_hr = _patch_hr(copy.deepcopy(vanilla))

    def _fwd_hr(m, x=x_hr, s=s_lidar):
        return m(hidden_states_lidar=x, timestep_lidar=s, rays_lidar=rays_hr, **dr_kw, **common_dr)

    # (HR1) WARM-START at several timesteps: RGB == vanilla; the front view == a vanilla forward on its
    # full grid; each side view == a vanilla forward on the REDUCED grid. Proves the per-size attn1 split
    # and its two ropes (a wrong rope or a wrong split breaks the equality).
    for _t in (5, 500, 995):
        s_hr = torch.full((B,), _t, dtype=torch.long)
        with torch.no_grad():
            o_r, o_d = _fwd_hr(model_hr, s=s_hr)
            v_fr = vanilla(hidden_states=x_hr[:, :L_fr], timestep=s_hr, encoder_hidden_states=ehs,
                           encoder_attention_mask=eam, num_frames=nf_l, height=h_l, width=w_l,
                           rope_interpolation_scale=rope, return_dict=False)[0]
            v_ot = vanilla(hidden_states=x_hr[:, L_fr:].reshape(B * (NL - 1), L_ot, C),
                           timestep=s_hr.repeat_interleave(NL - 1),
                           encoder_hidden_states=ehs.repeat_interleave(NL - 1, dim=0),
                           encoder_attention_mask=eam.repeat_interleave(NL - 1, dim=0),
                           num_frames=nf_l, height=hs_l, width=ws_l,
                           rope_interpolation_scale=rope, return_dict=False)[0]
        assert o_d.shape == (B, L_hr, C), f"reduced-res ring output shape {tuple(o_d.shape)}"
        d_hr = max((o_d[:, :L_fr] - v_fr).abs().max().item(),
                   (o_d[:, L_fr:].reshape(B * (NL - 1), L_ot, C) - v_ot).abs().max().item())
        d_hr_rgb = (o_r - v_rgb).abs().max().item()
        assert d_hr < 1e-4 and d_hr_rgb < 1e-4, f"reduced-res warm-start broken at t={_t} ({d_hr:.2e}, rgb {d_hr_rgb:.2e})"
    print(f"  reduced-res ring step-0 == vanilla RGB + vanilla front ({h_l}x{w_l}) + {NL - 1} vanilla side "
          f"views ({hs_l}x{ws_l}), t in (5,500,995) : OK (max|d| {d_hr:.1e})")

    # (HR2) INTER-CAM on variable-size views: permuted groups + group mask == ONE full-sequence attention
    # whose mask is "same latent frame AND ring distance <= NB", built from the per-token (cam, frame).
    _modh = model_hr.lidar_branch.transformer_blocks[0].inter_cam_attn
    _cam_h, _frm_h = ring_token_layout(NL, nf_l, h_l * w_l, hs_l * ws_l)
    _perm, _inv, _G, _cig = ring_frame_group_perm(NL, nf_l, h_l * w_l, hs_l * ws_l)
    assert torch.equal(_cam_h[_perm].view(nf_l, _G)[0], _cig) and (_frm_h[_perm].view(nf_l, _G) ==
                                                                     torch.arange(nf_l)[:, None]).all(), \
        "frame-group permutation does not gather one latent frame of every view per group"
    _hid_h = torch.randn(B, L_hr, _Dl)
    _tp_gh = torch.arange(nf_l, dtype=torch.float32).view(1, nf_l, 1).expand(B, nf_l, _G).reshape(B * nf_l, _G)
    _mask_gh = ring_neighbour_mask_tokens(_cig, NL, NB)
    with torch.no_grad():
        _fh = _mk_self_rre(rays_hr[:, _perm].reshape(B * nf_l, _G, 6), _tp_gh, _hd_l, geom_dim=_gd_l)
        _og = _modh(_hid_h[:, _perm].reshape(B * nf_l, _G, _Dl), _fh[0], _fh[1], _fh[1], _fh[2], attn_mask=_mask_gh)
        _og = _og.reshape(B, nf_l * _G, _Dl)[:, _inv]
        _aqh, _akvh, _aoh = _mk_self_rre(rays_hr, _frm_h.float()[None].expand(B, -1), _hd_l, geom_dim=_gd_l)
        _h = _modh.x_norm(_hid_h)
        _Q = _modh.norm_q(_modh.to_q(_h)).unflatten(-1, (_modh.heads, _modh.head_dim)).transpose(1, 2)
        _K = _modh.norm_k(_modh.to_k(_h)).unflatten(-1, (_modh.heads, _modh.head_dim)).transpose(1, 2)
        _V = _modh.to_v(_h).unflatten(-1, (_modh.heads, _modh.head_dim)).transpose(1, 2)
        _dc = (_cam_h[:, None] - _cam_h[None, :]).abs()
        _dc = torch.minimum(_dc, NL - _dc)
        _fm = (_frm_h[:, None] == _frm_h[None, :]) & (_dc <= NB)
        _o = F.scaled_dot_product_attention(_aqh(_Q), _akvh(_K), _akvh(_V), attn_mask=_fm[None, None])
        _ref_h = _modh.to_out[1](_modh.to_out[0](_aoh(_o).transpose(1, 2).reshape(B, -1, _modh.heads * _modh.head_dim)))
    d_ic = (_og - _ref_h).abs().max().item()
    assert d_ic < 1e-5, f"variable-size inter-cam != explicit (frame AND ring distance) attention ({d_ic:.2e})"
    print(f"  reduced-res inter-cam: permuted groups == explicit full attention (Δ={d_ic:.1e}) : OK")

    # (HR3) with every new module active (random cross-attn out-proj, open inter-cam gates): the blocked
    # front-local forward == the mask reference, and the views are told apart by their rays.
    with torch.no_grad():
        for blk in list(model_hr.transformer_blocks) + list(model_hr.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
        for blk in model_hr.lidar_branch.transformer_blocks:
            blk.inter_cam_gate.weight.normal_(0, 0.05)
            blk.inter_cam_gate.bias.fill_(0.5)
        hb_r, hb_d = _fwd_hr(model_hr)
        model_hr._dual_front_local_impl = "mask"
        hm_r, hm_d = _fwd_hr(model_hr)
        del model_hr._dual_front_local_impl
    d_hm = max((hb_r - hm_r).abs().max().item(), (hb_d - hm_d).abs().max().item())
    assert d_hm < 1e-5, f"reduced-res whole forward: blocks != mask ({d_hm:.2e})"
    _rays_swap = rays_hr.clone()
    _rays_swap[:, L_fr:L_fr + L_ot], _rays_swap[:, L_fr + L_ot:L_fr + 2 * L_ot] = \
        rays_hr[:, L_fr + L_ot:L_fr + 2 * L_ot], rays_hr[:, L_fr:L_fr + L_ot]
    with torch.no_grad():
        _sw = model_hr(hidden_states_lidar=x_hr, timestep_lidar=s_lidar, rays_lidar=_rays_swap, **dr_kw, **common_dr)
    assert not torch.allclose(_sw[1], hb_d, atol=1e-5), "side views not distinguished by their rays"
    print(f"  reduced-res forward (all modules active): blocks == mask ({d_hm:.1e}), side views told apart "
          f"by their rays : OK")

    # (HR4) GRADIENTS flow through the flat path (attn1 split, permuted inter-cam, blocked cross-attn).
    grad_hr = _patch_hr(copy.deepcopy(vanilla))
    grad_hr.requires_grad_(False)
    for _n, _p in grad_hr.named_parameters():
        if "inter_cam_gate" in _n or "inter_cross_attn" in _n:
            _p.requires_grad_(True)
    _, _odh = _fwd_hr(grad_hr)
    _odh.square().mean().backward()
    _gl = grad_hr.lidar_branch.transformer_blocks[0]
    assert _gl.inter_cam_gate.weight.grad.abs().max() > 0, "reduced-res inter-cam gate has no gradient"
    assert _gl.inter_cross_attn.to_out.weight.grad.abs().max() > 0, "no gradient through the blocked cross-attn"
    print("  reduced-res gradients: inter-cam gate and blocked cross-attn out-proj live at step 0 : OK")

    # (HR5) SELF-DESCRIBING checkpoint: the 4th meta element is the downsample; a model patched with
    # another downsample refuses the checkpoint.
    with tempfile.TemporaryDirectory() as td:
        phr = Path(td) / "hr.safetensors"
        save_dual_branch_modules(model_hr, phr)
        assert dual_modules_lidar_ring_meta(phr) == (NL, NB, True, FD), \
            f"reduced-res ring meta wrong: {dual_modules_lidar_ring_meta(phr)}"
        hr2 = _patch_hr(copy.deepcopy(vanilla))
        load_dual_branch_modules(hr2, phr)
        with torch.no_grad():
            r_hr2 = _fwd_hr(hr2)
        assert torch.allclose(r_hr2[1], hb_d, atol=1e-6), "reduced-res save/load round-trip broken"
        try:
            load_dual_branch_modules(_patch_hr(copy.deepcopy(vanilla), down=1), phr)
        except RuntimeError as e:
            assert "lidar_other_views_downsample" in str(e), f"wrong error for a downsample mismatch: {e}"
        else:
            raise AssertionError("a downsample-2 checkpoint loaded into a full-resolution ring did NOT raise")
    print("  reduced-res checkpoint: downsample recorded, round-trip exact, mismatch fails loud : OK")

    # ======================================================================================
    # RGB RING WITH A LOCAL GEOMETRY (user design, 2026-09-18, run ..._vae_v2_ring6_local):
    #   * the inter-camera self-attn only reaches the two adjacent views of the ring;
    #   * the inter-modal cross-attn only pairs tokens that look at the same part of the world —
    #     an RGB token of camera c with the LiDAR columns inside c's azimuth sector, at its own
    #     latent frame, and symmetrically.
    # Both are run as index groups (only the allowed pairs computed); the boolean masks are the
    # reference every gate below compares against.
    # ======================================================================================
    from .camera_sectors import RING_CAMERAS as _RING_CAMS
    from .camera_sectors import camera_sector_column_mask as _sector_table

    NR = 6                                             # the real ring: 6 cameras, so "adjacent" bites
    NB_R = 1
    CAMS_R = _RING_CAMS
    x_rgb_ring = torch.randn(B, NR * L_r, C)
    rays_rgb_ring = torch.randn(B, NR * L_r, 6)
    rays_rgb_ring[..., 3:6] = F.normalize(rays_rgb_ring[..., 3:6], dim=-1)
    raxel_ring = torch.randn(B, NR * L_r, C)
    common_ring = dict(common)
    common_ring["num_cameras"] = NR

    def _patch_ring(m, neighbors=NB_R, sector=True, impl="fast"):
        patch_transformer_for_dual_branch(
            m, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32, num_cameras=NR,
            rgb_inter_cam_neighbors=neighbors, camera_sector_cross_attn=sector,
            cameras=CAMS_R, lidar_latent_width=w_l)
        m._dual_ring_local_impl = impl
        return m

    def _fwd_ring(m, x=None, xl=None, t=None):
        return m(hidden_states_rgb=x_rgb_ring if x is None else x,
                 hidden_states_lidar=x_lidar if xl is None else xl,
                 timestep_rgb=s_rgb if t is None else t, timestep_lidar=s_lidar,
                 rays_rgb=rays_rgb_ring, rays_lidar=rays_lidar, raxel_context=raxel_ring,
                 **common_ring)

    model_ring = _patch_ring(copy.deepcopy(vanilla))

    # (RL1) WARM-START is untouched by the restrictions: at step 0 both gates are shut, so the model
    # is still NR independent vanilla-LTX forwards. Three timesteps (the gate reads tau).
    for _t in (5, 500, 995):
        s_rl = torch.full((B,), _t, dtype=torch.long)
        with torch.no_grad():
            v_rl = vanilla(hidden_states=x_rgb_ring.reshape(B * NR, L_r, C),
                           timestep=s_rl.repeat_interleave(NR),
                           encoder_hidden_states=ehs.repeat_interleave(NR, dim=0),
                           encoder_attention_mask=eam.repeat_interleave(NR, dim=0),
                           num_frames=nf_r, height=h_r, width=w_r,
                           rope_interpolation_scale=rope, return_dict=False)[0]
            o_rl, _ = _fwd_ring(model_ring, t=s_rl)
        d_rl = (o_rl.reshape(B * NR, L_r, C) - v_rl).abs().max().item()
        assert d_rl < 1e-4, f"local-ring warm-start broken at t={_t} (max|d|={d_rl:.2e})"
    print(f"  local ring step-0 == {NR} vanilla LTX, t in (5,500,995) : OK (max|d|={d_rl:.2e})")

    # (RL2) NEIGHBOUR BLOCKS == the neighbour MASK, at module level, with a control: dropping the
    # restriction must change the answer (otherwise the comparison proves nothing).
    _mod_r = model_ring.transformer_blocks[0].inter_cam_attn
    _gd_r, _hd_r = model_ring._dual_inter_cam_rre_geom_dim, model_ring._dual_head_dim
    _Dr = model_ring.proj_in.out_features
    _hid_r = torch.randn(B * nf_r, NR * HW_c, _Dr)
    _tp_gr = torch.arange(nf_r, dtype=torch.float32).view(1, nf_r, 1).expand(
        B, nf_r, NR * HW_c).reshape(B * nf_r, NR * HW_c)
    _rays_gr = _cams_to_frame_groups(rays_rgb_ring.reshape(B * NR, L_r, 6), NR, nf_r, HW_c)
    with torch.no_grad():
        _fr = _mk_self_rre(_rays_gr, _tp_gr, _hd_r, geom_dim=_gd_r)
        _args_r = (_fr[0], _fr[1], _fr[1], _fr[2])
        _o_blocks = _mod_r(_hid_r, *_args_r, blocks=ring_neighbour_blocks(NR, HW_c, NB_R))
        _o_mask = _mod_r(_hid_r, *_args_r, attn_mask=ring_neighbour_mask(NR, HW_c, NB_R))
        _o_dense = _mod_r(_hid_r, *_args_r)
    d_nb = (_o_blocks - _o_mask).abs().max().item()
    assert d_nb < 1e-5, f"neighbour blocks != neighbour mask ({d_nb:.2e})"
    assert not torch.allclose(_o_blocks, _o_dense, atol=1e-5), \
        "restricting to the ring neighbours changed nothing -> the comparison is vacuous"
    # ... and the blocks really are only the allowed pairs: camera 0 reads 1 and 5, never 2, 3, 4.
    (_grp,), _ = ring_neighbour_blocks(NR, HW_c, NB_R)
    _kv_cams0 = sorted({int(i) // HW_c for i in _grp[1][0]})
    assert _kv_cams0 == [0, 1, NR - 1], f"camera 0 reads views {_kv_cams0}, expected self + 2 neighbours"
    print(f"  ring neighbours: blocks == mask (Δ={d_nb:.2e}), camera 0 reads {_kv_cams0} only : OK")

    # (RL3) The SECTOR cross-attn: blocks == masks, in both directions, at module level.
    _tab = torch.from_numpy(_sector_table(CAMS_R, w_l))
    _bl_r2l, _bl_l2r = camera_sector_blocks(_tab, NR, nf_r, HW_c, h_l, w_l)
    _mk_r2l, _mk_l2r = camera_sector_token_masks(_tab, NR, nf_r, HW_c, h_l, w_l)
    _ca = model_ring.transformer_blocks[0].inter_cross_attn
    _cal = model_ring.lidar_branch.transformer_blocks[0].inter_cross_attn
    # The inter-modal out-proj is zero-init (that IS the warm-start), so every comparison below would
    # be 0 == 0. Give it real weights first, on the model the checkpoint gates round-trip later.
    with torch.no_grad():
        for _m in (_ca, _cal):
            _m.to_out.weight.normal_(0, 0.02)
            _m.to_out.bias.normal_(0, 0.02)
    _q_rgb = torch.randn(B, NR * L_r, _Dr)
    _q_lid = torch.randn(B, L_l, _Dr)
    _tp_rgb_f = latent_frame_index(nf_r, h_r, w_r).repeat(NR)[None].expand(B, -1)
    _tp_lid_f = latent_frame_index(nf_l, h_l, w_l)[None].expand(B, -1)
    with torch.no_grad():
        (_aq_r, _akv_l, _ao_r), (_aq_l, _akv_r, _ao_l) = make_rre_apply_fns_pair(
            rays_rgb_ring, _tp_rgb_f, rays_lidar, _tp_lid_f, _hd_r,
            geom_dim=model_ring._dual_rre_geom_dim)
        _f_r2l = (_aq_r, _akv_l, _akv_l, _ao_r)
        _f_l2r = (_aq_l, _akv_r, _akv_r, _ao_l)
        _r2l_b = _ca(_q_rgb, _q_lid, *_f_r2l, blocks=_bl_r2l)
        _r2l_m = _ca(_q_rgb, _q_lid, *_f_r2l, attn_mask=_mk_r2l)
        _r2l_d = _ca(_q_rgb, _q_lid, *_f_r2l)
        _l2r_b = _cal(_q_lid, _q_rgb, *_f_l2r, blocks=_bl_l2r)
        _l2r_m = _cal(_q_lid, _q_rgb, *_f_l2r, attn_mask=_mk_l2r)
    _fm = camera_sector_frame_mask(_tab, HW_c, h_l, w_l)
    _hw_lid = h_l * w_l
    with torch.no_grad():
        _r2l_f = _ca(_q_rgb, _q_lid, *_f_r2l,
                     frames=(NR, HW_c, 1, _hw_lid, nf_r, _fm[None, None]))
        _l2r_f = _cal(_q_lid, _q_rgb, *_f_l2r,
                      frames=(1, _hw_lid, NR, HW_c, nf_l, _fm.transpose(0, 1)[None, None]))
    d_f1 = (_r2l_f - _r2l_m).abs().max().item()
    d_f2 = (_l2r_f - _l2r_m).abs().max().item()
    assert d_f1 < 1e-5 and d_f2 < 1e-5, (
        f"frame-major sector attention != the masked reference (rgb->lidar {d_f1:.2e}, "
        f"lidar->rgb {d_f2:.2e})")
    d_s1 = (_r2l_b - _r2l_m).abs().max().item()
    d_s2 = (_l2r_b - _l2r_m).abs().max().item()
    assert d_s1 < 1e-5 and d_s2 < 1e-5, f"sector blocks != sector masks (rgb->lidar {d_s1:.2e}, "\
                                        f"lidar->rgb {d_s2:.2e})"
    assert not torch.allclose(_r2l_b, _r2l_d, atol=1e-5), \
        "the sector restriction changed nothing vs the dense cross-attn -> vacuous test"
    assert torch.equal(_mk_r2l, _mk_l2r.transpose(0, 1)), "the two sector masks are not transposes"
    print(f"  sector cross-attn: blocks == masks (Δ={max(d_s1, d_s2):.2e}) and frame-major == masks "
          f"(Δ={max(d_f1, d_f2):.2e}), both ways : OK")

    # (RL4) The MASK IS THE GEOMETRY: a key is allowed exactly when it shares the latent frame AND
    # its column is in the query camera's sector — checked token by token against the frozen table.
    for _qi in (0, NR * L_r - 1, (NR // 2) * L_r + 3):
        _cam_q, _rest = divmod(_qi, L_r)
        _t_q = _rest // HW_c
        for _ki in (0, L_l - 1, L_l // 2 + 1):
            _t_k, _rest_k = divmod(_ki, h_l * w_l)
            _col_k = _rest_k % w_l
            _want = bool(_t_q == _t_k and _tab[_cam_q, _col_k])
            assert bool(_mk_r2l[_qi, _ki]) == _want, (
                f"sector mask wrong at (rgb {_qi} = cam {_cam_q} frame {_t_q}, lidar {_ki} = frame "
                f"{_t_k} column {_col_k}): got {bool(_mk_r2l[_qi, _ki])}, expected {_want}")
    print("  sector mask == 'same latent frame AND column inside the camera sector' : OK")

    # (RL5) LOCALITY OF THE DIRECT EDGE, both ways. Perturbing a LiDAR token OUTSIDE a camera's
    # sector (or outside the query's latent frame) must leave that camera's cross-attn output exactly
    # unchanged, while perturbing one INSIDE it must move — and symmetrically for the LiDAR queries.
    # The test is at MODULE level on purpose: inside a full block each branch's own self-attn runs
    # first and relays information across tokens, so the restriction is a statement about the direct
    # RGB<->LiDAR edge, not about the model as a whole (same caveat as the front-local variant).
    _cam_probe = 0
    _cols_in = torch.nonzero(_tab[_cam_probe]).squeeze(1).tolist()
    _cols_out = [c for c in range(w_l) if c not in _cols_in]
    assert _cols_in and _cols_out, "the probe camera must see some columns and miss some others"

    def _bump_lidar(col, frame=0):
        xl = _q_lid.clone()
        xl[:, frame * (h_l * w_l) + torch.arange(h_l) * w_l + col] += 5.0
        return xl

    _rows_cam0 = slice(_cam_probe * L_r, _cam_probe * L_r + HW_c)      # camera 0, latent frame 0
    with torch.no_grad():
        _out_in = _ca(_q_rgb, _bump_lidar(_cols_in[0]), *_f_r2l, blocks=_bl_r2l)
        _out_out = _ca(_q_rgb, _bump_lidar(_cols_out[0]), *_f_r2l, blocks=_bl_r2l)
        _out_late = _ca(_q_rgb, _bump_lidar(_cols_in[0], frame=nf_l - 1), *_f_r2l, blocks=_bl_r2l)
    assert torch.allclose(_out_out[:, _rows_cam0], _r2l_b[:, _rows_cam0], atol=1e-6), \
        "a LiDAR column outside the camera's sector changed that camera's cross-attn output"
    assert torch.allclose(_out_late[:, _rows_cam0], _r2l_b[:, _rows_cam0], atol=1e-6), \
        "a LiDAR token at another latent frame changed the output"
    assert not torch.allclose(_out_in[:, _rows_cam0], _r2l_b[:, _rows_cam0], atol=1e-6), \
        "a LiDAR column INSIDE the camera's sector did not change anything -> the edge is dead"
    with torch.no_grad():
        _rgb_far = _q_rgb.clone()
        _far_cam = next(c for c in range(NR) if not bool(_tab[c, _cols_in[0]]))
        _rgb_far[:, _far_cam * L_r:(_far_cam + 1) * L_r] += 5.0
        _l2r_far = _cal(_q_lid, _rgb_far, *_f_l2r, blocks=_bl_l2r)
    _lid_rows = torch.arange(h_l) * w_l + _cols_in[0]                   # frame 0, that column
    assert torch.allclose(_l2r_far[:, _lid_rows], _l2r_b[:, _lid_rows], atol=1e-6), \
        "a camera that does not see this LiDAR column still changed its output"
    print(f"  locality: camera {_cam_probe} reads columns {_cols_in} only, at its own latent frame, "
          "and each direction ignores the rest : OK")

    # (RL5b) WIRING: the real forward must carry those index groups into all three places (the
    # inter-camera pass and both directions of the cross-attn). Compare the whole model run with
    # blocks against the same weights run with the reference masks, and against the unrestricted
    # ring — with every gate opened, so the restricted paths are actually observable.
    model_wire = _patch_ring(copy.deepcopy(vanilla))
    with torch.no_grad():
        torch.manual_seed(7)
        for _b in list(model_wire.transformer_blocks) + list(model_wire.lidar_branch.transformer_blocks):
            _b.inter_cross_attn.to_out.weight.normal_(0, 0.02)
            if hasattr(_b, "inter_cam_gate"):
                _b.inter_cam_gate.bias.fill_(0.5)
    model_wire_mask = copy.deepcopy(model_wire)
    model_wire_mask._dual_ring_local_impl = "mask"
    model_wire_blocks = copy.deepcopy(model_wire)
    model_wire_blocks._dual_ring_local_impl = "blocks"
    model_wire_dense = copy.deepcopy(model_wire)
    model_wire_dense._dual_rgb_inter_cam_neighbors = None
    model_wire_dense._dual_camera_sector_cross_attn = False
    with torch.no_grad():
        o_f, l_f = _fwd_ring(model_wire)            # "fast": frame-major layout + neighbour mask
        o_m, l_m = _fwd_ring(model_wire_mask)       # reference: every pair computed, then masked
        o_b, l_b = _fwd_ring(model_wire_blocks)     # index groups
        o_d, l_d = _fwd_ring(model_wire_dense)      # no restriction at all
    d_fm = max((o_f - o_m).abs().max().item(), (l_f - l_m).abs().max().item())
    d_bm = max((o_b - o_m).abs().max().item(), (l_b - l_m).abs().max().item())
    assert d_fm < 1e-5, f"the frame-major path != the masked reference ({d_fm:.2e})"
    assert d_bm < 1e-5, f"the blocked path != the masked reference ({d_bm:.2e})"
    assert not torch.allclose(o_f, o_d, atol=1e-5) and not torch.allclose(l_f, l_d, atol=1e-5), \
        "restricting the ring changed neither branch's output -> the flags do not reach the forward"
    print(f"  local-ring wiring: the THREE implementations agree on the whole forward (frame-major "
          f"{d_fm:.2e}, blocks {d_bm:.2e} vs the masked reference), and all differ from the "
          "unrestricted ring : OK")

    # (RL6) SELF-DESCRIBING CHECKPOINT: camera count, neighbours, sector flag and camera ORDER.
    with tempfile.TemporaryDirectory() as td:
        prl = Path(td) / "ring_local.safetensors"
        save_dual_branch_modules(model_ring, prl)
        assert dual_modules_rgb_ring_meta(prl) == (NR, NB_R, True, tuple(CAMS_R)), \
            f"RGB ring meta wrong: {dual_modules_rgb_ring_meta(prl)}"
        rl2 = _patch_ring(copy.deepcopy(vanilla))
        load_dual_branch_modules(rl2, prl)
        with torch.no_grad():
            o_rl2, _ = _fwd_ring(rl2)
            o_rl1, _ = _fwd_ring(model_ring)
        assert torch.allclose(o_rl2, o_rl1, atol=1e-6), "local-ring save/load round-trip broken"
        for _kw, _needle in ((dict(neighbors=None), "neighbours"),
                             (dict(sector=False), "camera-sector")):
            try:
                load_dual_branch_modules(_patch_ring(copy.deepcopy(vanilla), **_kw), prl)
            except RuntimeError as e:
                assert "RGB ring" in str(e), f"wrong error for {_kw}: {e}"
            else:
                raise AssertionError(f"a {_needle} mismatch did NOT raise")
        # camera ORDER: same flags, two views swapped -> refused (it would pair cameras with the
        # wrong azimuth sector and the wrong ring neighbours, silently).
        swapped = copy.deepcopy(vanilla)
        patch_transformer_for_dual_branch(
            swapped, inject_raxel=True, raxel_dim=C, raxel_hidden_dim=32, num_cameras=NR,
            rgb_inter_cam_neighbors=NB_R, camera_sector_cross_attn=True,
            cameras=tuple([CAMS_R[1], CAMS_R[0]] + list(CAMS_R[2:])), lidar_latent_width=w_l)
        try:
            load_dual_branch_modules(swapped, prl)
        except RuntimeError as e:
            assert "camera order" in str(e), f"wrong error for a camera-order mismatch: {e}"
        else:
            raise AssertionError("a swapped camera order did NOT raise")
        # ... and the deliberate warm start from a single-camera checkpoint is allowed, loudly.
        p1cam = Path(td) / "one_cam.safetensors"
        save_dual_branch_modules(model, p1cam)
        warm = _patch_ring(copy.deepcopy(vanilla))
        try:
            load_dual_branch_modules(warm, p1cam)
        except RuntimeError as e:
            assert "allow_new_inter_cam" in str(e), f"wrong error for a 1-camera warm start: {e}"
        else:
            raise AssertionError("a 1-camera checkpoint loaded into a ring without the opt-in")
        load_dual_branch_modules(warm, p1cam, allow_new_inter_cam=True)
        with torch.no_grad():
            o_warm, _ = _fwd_ring(warm)
        assert torch.isfinite(o_warm).all(), "warm-started ring produced non-finite output"
    print("  local-ring checkpoint: meta recorded, round-trip exact, flag/order mismatches fail "
          "loud, 1-camera warm start opt-in : OK")

    print("OK")
