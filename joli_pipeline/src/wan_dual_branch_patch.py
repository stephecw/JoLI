"""Dual-branch RGB + LiDAR generator on a Wan2.1 backbone (port of ``ltx_dual_branch_patch``).

Two Wan2.1-T2V DiTs — the RGB branch (the loaded model) and a LiDAR branch (a ``copy.deepcopy``
attached as ``transformer.lidar_branch``) — run block by block in lockstep and are coupled by the
same inter-modal cross-attention as the LTX dual branch (``InterModalCrossAttention`` + UCPE
Relative Ray Encoding, zero-init output = warm start). Each block runs::

    self-attn -> inter-modal cross-attn -> text cross-attn -> FFN

Only what the ``..._vae_v2_cfg_cadrop`` recipe uses is ported: RRE inter-modal PE, raxel-ada on
the RGB branch, the CFG cross-attn drop (``lidar_drop_mask`` makes the RGB->LiDAR cross-attn the
identity per sample), the frozen-base tie and gradient checkpointing per dual block.

Differences with the LTX version, all forced by Wan:

* **Per-frame timesteps.** Wan2.1 modulates every token with ONE timestep per sample. The i2v
  recipe keeps the first latent frame clean (t=0) while the others are noisy, so the time
  embedding is computed per latent frame (``timestep_*`` is ``(B, T_lat)``) and broadcast over
  that frame's tokens. With all frames equal it is exactly Wan's own modulation (CPU gate).
* **Packed tokens.** Wan patchifies inside the model (Conv3d, kernel (1, 2, 2)). Here the
  latents arrive already packed as ``(B, T*h*w, 4*C)`` tokens in the ``(p_h, p_w, C)`` order of
  Wan's ``proj_out`` (:func:`pack_wan_latents`), and the patch embedding runs as the equivalent
  linear map on them. The strategy then keeps working on ``(B, L, C)`` tokens exactly as for LTX.
* **fp32 modulation.** Wan computes its AdaLN modulation and residual adds in fp32
  (``scale_shift_table + temb.float()``); the decomposed block below does the same ops in the same
  order, so the warm start is exact (gated in ``__main__``).
"""
from __future__ import annotations

import copy
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .ltx_dual_branch_patch import InterModalCrossAttention, tie_lidar_branch_frozen_base
from .ltx_raxel_patch import RaxelAdaProj, SharedRaxelSwiGLU
from .ray_encoding import latent_frame_index, make_rre_apply_fns_pair

# Wan2.1-T2V-1.3B, from the official config.json (dim 1536 = 12 heads x 128, ffn 8960, 30 layers,
# umT5 text dim 4096). Same values as the hub's Wan-AI/Wan2.1-T2V-1.3B-Diffusers transformer config.
WAN_T2V_1_3B_CONFIG = dict(
    patch_size=(1, 2, 2), num_attention_heads=12, attention_head_dim=128, in_channels=16,
    out_channels=16, text_dim=4096, freq_dim=256, ffn_dim=8960, num_layers=30,
    cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, image_dim=None,
    added_kv_proj_dim=None, rope_max_seq_len=1024,
)
# diffusers' WanTransformer3DModel._keep_in_fp32_modules.
WAN_KEEP_FP32 = ("time_embedder", "scale_shift_table", "norm1", "norm2", "norm3")


def build_wan_transformer(
    ckpt_dir: Optional[str | Path] = None,
    config_overrides: Optional[dict] = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
):
    """Wan2.1-T2V transformer as a diffusers ``WanTransformer3DModel``, built from a LOCAL config.

    ``ckpt_dir`` = the official release folder (``diffusion_pytorch_model.safetensors`` in Wan's own
    key format), converted with diffusers' ``convert_wan_transformer_to_diffusers`` and loaded
    strictly. ``None`` = random init (enough for a throughput benchmark: no data-dependent control
    flow in the model). ``from_single_file`` is avoided on purpose: it fetches the config from the
    hub, which fails on the offline Karolina compute nodes.
    """
    from diffusers import WanTransformer3DModel

    cfg = {**WAN_T2V_1_3B_CONFIG, **(config_overrides or {})}
    if ckpt_dir is None:
        with torch.device(device):  # random init directly on the target device (fast on GPU)
            model = WanTransformer3DModel(**cfg)
    else:
        from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
        from safetensors.torch import load_file

        sd = convert_wan_transformer_to_diffusers(load_file(str(Path(ckpt_dir) / "diffusion_pytorch_model.safetensors")))
        with torch.device("meta"):
            model = WanTransformer3DModel(**cfg)
        model.load_state_dict(sd, strict=True, assign=True)
        # Plain tensor ATTRIBUTES built in __init__ are neither parameters nor buffers, so the state dict
        # does not refill them and they stay on the meta device: the RoPE frequency table (rope.freqs).
        # Rebuild that module on the CPU (it has no weights), then refuse any meta tensor left anywhere.
        from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

        model.rope = WanRotaryPosEmbed(cfg["attention_head_dim"], cfg["patch_size"], cfg["rope_max_seq_len"])
        _assert_no_meta(model)
    model.to(device=device, dtype=dtype)
    for name, p in model.named_parameters():
        if any(k in name for k in WAN_KEEP_FP32):
            p.data = p.data.float()
    return model


def _assert_no_meta(model: nn.Module) -> None:
    """No meta tensor anywhere: parameters, buffers AND plain tensor attributes of every module."""
    bad = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    for mn, m in model.named_modules():
        bad += [f"{mn}.{k}" for k, v in vars(m).items() if torch.is_tensor(v) and v.is_meta]
    if bad:
        raise RuntimeError(f"tensors left on the meta device after loading: {bad[:5]} (+{max(0, len(bad) - 5)})")


# ---------------------------------------------------------------------------------------------
# Token packing (Wan patch (1, 2, 2) moved out of the model)
# ---------------------------------------------------------------------------------------------

def pack_wan_latents(z: torch.Tensor) -> torch.Tensor:
    """``(B, C, T, H, W)`` VAE latents -> ``(B, T*(H/2)*(W/2), 4*C)`` tokens, ``(p_h, p_w, C)`` order."""
    B, C, T, H, W = z.shape
    z = z.view(B, C, T, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 4, 6, 1)  # B, T, h, w, ph, pw, C
    return z.reshape(B, T * (H // 2) * (W // 2), 4 * C)


def unpack_wan_latents(x: torch.Tensor, T: int, h: int, w: int) -> torch.Tensor:
    """Inverse of :func:`pack_wan_latents`: ``(B, T*h*w, 4*C)`` -> ``(B, C, T, 2h, 2w)``."""
    B, _, D = x.shape
    C = D // 4
    x = x.view(B, T, h, w, 2, 2, C).permute(0, 6, 1, 2, 4, 3, 5)  # B, C, T, h, ph, w, pw
    return x.reshape(B, C, T, 2 * h, 2 * w)


def _patch_embed(branch, x: torch.Tensor) -> torch.Tensor:
    """Wan's Conv3d patch embedding applied to packed tokens (same weights, linear form)."""
    w = branch.patch_embedding.weight  # (D, C, 1, 2, 2)
    w = w.permute(0, 2, 3, 4, 1).reshape(w.size(0), -1)  # (D, 1*2*2*C) in (pt, ph, pw, C) order
    return F.linear(x, w, branch.patch_embedding.bias)


def _rope(branch, grid: tuple[int, int, int], device) -> torch.Tensor:
    """Wan's 3D RoPE for a ``(T, h, w)`` token grid (cached per grid)."""
    cache = branch.__dict__.setdefault("_wan_rope_cache", {})
    key = (tuple(grid), str(device))
    if key not in cache:
        T, h, w = grid
        cache[key] = branch.rope(torch.empty((1, 1, T, 2 * h, 2 * w), device=device))
    return cache[key]


def _time_embed(branch, t_frames: torch.Tensor, ref: torch.Tensor):
    """Per-latent-frame Wan time embedding. ``t_frames`` (B, T) in [0, 1000].

    Returns ``temb`` (B, T, D) and ``tproj`` (B, T, 6, D) — Wan's ``temb`` / ``timestep_proj``
    computed for each frame (same ops and dtypes as ``WanTimeTextImageEmbedding.forward``).
    """
    ce = branch.condition_embedder
    B, T = t_frames.shape
    tf = ce.timesteps_proj(t_frames.reshape(-1).float())
    tf = tf.to(next(iter(ce.time_embedder.parameters())).dtype)
    temb = ce.time_embedder(tf).type_as(ref)
    tproj = ce.time_proj(ce.act_fn(temb))
    return temb.view(B, T, -1), tproj.view(B, T, 6, -1)


def _make_mods(blk, tproj: torch.Tensor, ra: Optional[torch.Tensor], T: int, HW: int):
    """Modulation chunk ``k`` (0..5 = shift/scale/gate msa, shift/scale/gate mlp), fp32, broadcast
    to ``(B, T, HW, D)``: Wan's ``scale_shift_table + temb`` per frame (+ the per-token raxel term)."""
    sst = blk.scale_shift_table  # (1, 6, D), fp32
    ra6 = None if ra is None else ra.view(ra.size(0), T, HW, 6, -1)

    def mod(k: int) -> torch.Tensor:
        m = (sst[:, k] + tproj[:, :, k].float())[:, :, None, :]  # (B, T, 1, D)
        if ra6 is not None:
            m = m + ra6[:, :, :, k].float()
        return m

    return mod


def _self_attn(blk, h, mod, rope, T, HW):
    B, L, D = h.shape
    x = blk.norm1(h.float()).view(B, T, HW, D) * (1 + mod(1)) + mod(0)
    a = blk.attn1(hidden_states=x.view(B, L, D).type_as(h), rotary_emb=rope)
    return (h.float().view(B, T, HW, D) + a.view(B, T, HW, D) * mod(2)).view(B, L, D).type_as(h)


def _text_and_ffn(blk, h, ehs, mod, T, HW):
    B, L, D = h.shape
    x = blk.norm2(h.float()).type_as(h)
    h = h + blk.attn2(hidden_states=x, encoder_hidden_states=ehs)
    x = (blk.norm3(h.float()).view(B, T, HW, D) * (1 + mod(4)) + mod(3)).view(B, L, D).type_as(h)
    f = blk.ffn(x)
    return (h.float().view(B, T, HW, D) + f.float().view(B, T, HW, D) * mod(5)).view(B, L, D).type_as(h)


def _finalize(branch, h, temb, T, HW):
    B, L, D = h.shape
    ss = branch.scale_shift_table[:, None] + temb[:, :, None]  # (B, T, 2, D), fp32
    shift, scale = ss[:, :, 0:1], ss[:, :, 1:2]
    x = (branch.norm_out(h.float()).view(B, T, HW, D) * (1 + scale) + shift).view(B, L, D).type_as(h)
    return branch.proj_out(x)


@torch.no_grad()
def wan_rgb_only_forward(self, hidden_states, encoder_hidden_states, timestep, grid, raxel_context):
    """Inference RGB branch with raxel AdaLN, no LiDAR or inter-modal attention."""
    T, h, w = grid
    dt = self.patch_embedding.weight.dtype
    h_rgb = _patch_embed(self, hidden_states.to(dt))
    ehs = encoder_hidden_states.to(dt)
    temb, tproj = _time_embed(self, timestep, ehs)
    ehs = self.condition_embedder.text_embedder(ehs)
    rope = _rope(self, grid, hidden_states.device)
    shared = (self.shared_raxel_swiglu(raxel_context.to(dt))
              if self._wan_dual_inject_raxel and raxel_context is not None else None)
    for blk in self.blocks:
        ra = blk.proj_raxel_ada(shared) if shared is not None else None
        mod = _make_mods(blk, tproj, ra, T, h * w)
        h_rgb = _self_attn(blk, h_rgb, mod, rope, T, h * w)
        h_rgb = _text_and_ffn(blk, h_rgb, ehs, mod, T, h * w)
    return _finalize(self, h_rgb, temb, T, h * w)


def _wan_dual_forward(
    self,
    hidden_states_rgb: torch.Tensor,       # (B, L_rgb, 4*C) packed
    hidden_states_lidar: torch.Tensor,     # (B, L_lidar, 4*C) packed
    encoder_hidden_states: torch.Tensor,   # (B, text_len, text_dim) umT5
    timestep_rgb: torch.Tensor,            # (B, T_rgb) per latent frame, in [0, 1000]
    timestep_lidar: torch.Tensor,          # (B, T_lidar)
    rays_rgb: torch.Tensor,                # (B, L_rgb, 6) [o, d] in ego-0
    rays_lidar: torch.Tensor,              # (B, L_lidar, 6)
    grid_rgb: tuple[int, int, int],        # token grid (T, h, w)
    grid_lidar: tuple[int, int, int],
    raxel_context: Optional[torch.Tensor] = None,   # (B, L_rgb, raxel_dim) packed raxel latents
    lidar_drop_mask: Optional[torch.Tensor] = None,  # (B,) True -> RGB does not read LiDAR
    return_dict: bool = False,
):
    lidar = self.lidar_branch
    T_r, h_r, w_r = grid_rgb
    T_l, h_l, w_l = grid_lidar
    HW_r, HW_l = h_r * w_r, h_l * w_l
    assert hidden_states_rgb.size(1) == T_r * HW_r and hidden_states_lidar.size(1) == T_l * HW_l
    assert timestep_rgb.shape[1] == T_r and timestep_lidar.shape[1] == T_l
    dev = hidden_states_rgb.device
    # The strategy builds the noisy latents in fp32 (s * eps + (1 - s) * x0): cast to the weights' dtype,
    # as the LTX dual forward does (a no-op under the trainer's autocast).
    dt = self.patch_embedding.weight.dtype
    hidden_states_rgb, hidden_states_lidar = hidden_states_rgb.to(dt), hidden_states_lidar.to(dt)
    encoder_hidden_states = encoder_hidden_states.to(dt)
    if raxel_context is not None:
        raxel_context = raxel_context.to(dt)

    h_rgb = _patch_embed(self, hidden_states_rgb)
    h_lid = _patch_embed(lidar, hidden_states_lidar)
    rope_rgb = _rope(self, grid_rgb, dev)
    rope_lid = _rope(lidar, grid_lidar, dev)

    temb_rgb, tproj_rgb = _time_embed(self, timestep_rgb, encoder_hidden_states)
    temb_lid, tproj_lid = _time_embed(lidar, timestep_lidar, encoder_hidden_states)
    ehs_rgb = self.condition_embedder.text_embedder(encoder_hidden_states)
    ehs_lid = lidar.condition_embedder.text_embedder(encoder_hidden_states)

    shared_raxel = None
    if getattr(self, "_wan_dual_inject_raxel", False) and raxel_context is not None:
        shared_raxel = self.shared_raxel_swiglu(raxel_context)

    # CFG cross-attn drop: the RGB branch's residual towards LiDAR is zeroed per sample (identity).
    keep_rgb_reads = None if lidar_drop_mask is None else (~lidar_drop_mask).view(-1, 1, 1)

    # UCPE RRE, both directions, tables built once. Both branches have T latent frames on Wan's x4
    # temporal VAE, so the temporal channels use the latent-frame index, as in the LTX dual branch.
    B = h_rgb.size(0)
    tpos_rgb = latent_frame_index(T_r, h_r, w_r).to(dev)[None].expand(B, -1)
    tpos_lid = latent_frame_index(T_l, h_l, w_l).to(dev)[None].expand(B, -1)
    (aq_r, akv_l, ao_r), (aq_l, akv_r, ao_l) = make_rre_apply_fns_pair(
        rays_rgb.float(), tpos_rgb, rays_lidar.float(), tpos_lid,
        self._wan_dual_head_dim, geom_dim=self._wan_dual_rre_geom_dim)
    fns_r2l = (aq_r, akv_l, akv_l, ao_r)
    fns_l2r = (aq_l, akv_r, akv_r, ao_l)

    def dual_step(rgb_blk, lid_blk, h_rgb, h_lid):
        ra = rgb_blk.proj_raxel_ada(shared_raxel) if shared_raxel is not None else None
        mod_r = _make_mods(rgb_blk, tproj_rgb, ra, T_r, HW_r)
        mod_l = _make_mods(lid_blk, tproj_lid, None, T_l, HW_l)
        h_rgb_s = _self_attn(rgb_blk, h_rgb, mod_r, rope_rgb, T_r, HW_r)
        h_lid_s = _self_attn(lid_blk, h_lid, mod_l, rope_lid, T_l, HW_l)
        # inter-modal cross-attn: both read the other's POST-self-attn snapshot (parallel update)
        ca_r = rgb_blk.inter_cross_attn(h_rgb_s, h_lid_s, *fns_r2l)
        if keep_rgb_reads is not None:
            ca_r = ca_r * keep_rgb_reads.to(ca_r.dtype)
        h_rgb_i = h_rgb_s + ca_r
        h_lid_i = h_lid_s + lid_blk.inter_cross_attn(h_lid_s, h_rgb_s, *fns_l2r)
        h_rgb_o = _text_and_ffn(rgb_blk, h_rgb_i, ehs_rgb, mod_r, T_r, HW_r)
        h_lid_o = _text_and_ffn(lid_blk, h_lid_i, ehs_lid, mod_l, T_l, HW_l)
        return h_rgb_o, h_lid_o

    use_ckpt = torch.is_grad_enabled() and getattr(self, "_wan_dual_grad_ckpt", False)
    for rgb_blk, lid_blk in zip(self.blocks, lidar.blocks):
        if use_ckpt:
            h_rgb, h_lid = checkpoint(dual_step, rgb_blk, lid_blk, h_rgb, h_lid, use_reentrant=False)
        else:
            h_rgb, h_lid = dual_step(rgb_blk, lid_blk, h_rgb, h_lid)

    out_rgb = _finalize(self, h_rgb, temb_rgb, T_r, HW_r)
    out_lid = _finalize(lidar, h_lid, temb_lid, T_l, HW_l)
    if return_dict:
        return {"rgb": out_rgb, "lidar": out_lid}
    return out_rgb, out_lid


def patch_wan_for_dual_branch(
    transformer: nn.Module,
    inject_raxel: bool = True,
    raxel_dim: int = 64,
    raxel_hidden_dim: int = 2048,
    raxel_shared_dim: int = 768,
    rre_geom_dim: Optional[int] = None,
    gradient_checkpointing: bool = True,
) -> nn.Module:
    """Turn a ``WanTransformer3DModel`` into the dual-branch RGB + LiDAR generator (in place).

    Must run BEFORE the LoRA ``add_adapter`` (one call then wraps both branches; the inter-modal
    cross-attn is kept out by ``exclude_modules=r".*inter_cross_attn.*"``) and before the device
    move. ``raxel_dim`` = 4 x the VAE latent channels (packed raxel tokens, 64 for Wan's 16).
    """
    D = transformer.config.num_attention_heads * transformer.config.attention_head_dim
    heads, head_dim = transformer.config.num_attention_heads, transformer.config.attention_head_dim
    ref = transformer.blocks[0].attn1.to_q.weight
    dev, dt = ref.device, ref.dtype

    transformer.lidar_branch = copy.deepcopy(transformer)
    for blk in list(transformer.blocks) + list(transformer.lidar_branch.blocks):
        blk.inter_cross_attn = InterModalCrossAttention(D, heads, head_dim).to(device=dev, dtype=dt)
    if inject_raxel:
        transformer.shared_raxel_swiglu = SharedRaxelSwiGLU(
            raxel_dim, raxel_hidden_dim, raxel_shared_dim).to(device=dev, dtype=dt)
        for blk in transformer.blocks:
            blk.proj_raxel_ada = RaxelAdaProj(shared_dim=raxel_shared_dim, transformer_dim=D).to(device=dev, dtype=dt)

    transformer._wan_dual_inject_raxel = inject_raxel
    transformer._wan_dual_head_dim = head_dim
    transformer._wan_dual_rre_geom_dim = rre_geom_dim
    transformer._wan_dual_grad_ckpt = gradient_checkpointing
    transformer.forward = types.MethodType(_wan_dual_forward, transformer)
    return transformer


TRAINABLE_MARKERS = ("lora_", "inter_cross_attn", "shared_raxel_swiglu", "proj_raxel_ada")


def mark_trainable(transformer: nn.Module) -> int:
    """Freeze the base, train LoRA + inter-modal cross-attn + raxel-ada. Returns #trainable params."""
    n = 0
    for name, p in transformer.named_parameters():
        p.requires_grad_(any(m in name for m in TRAINABLE_MARKERS))
        n += p.numel() if p.requires_grad else 0
    return n


DUAL_MODULE_MARKERS = ("inter_cross_attn", "shared_raxel_swiglu", "proj_raxel_ada")
WAN_DUAL_FORMAT = "wan2.1_dual_branch_modules_v1"


def wan_dual_modules_state_dict(transformer: nn.Module) -> dict[str, torch.Tensor]:
    """The full-rank trainable modules the LoRA file does not carry (both branches' inter-modal
    cross-attn + the RGB raxel-ada), keyed by their names in the (unwrapped) dual transformer."""
    return {n: p.detach().cpu().contiguous() for n, p in transformer.named_parameters()
            if any(m in n for m in DUAL_MODULE_MARKERS) and "lora_" not in n}


def save_wan_dual_modules(transformer: nn.Module, path: str | Path) -> None:
    """``dual_branch_modules_step_*.safetensors`` for the Wan backbone (same file name as LTX, a
    ``format`` metadata key tells them apart; the LiDAR base is NOT saved = the frozen Wan base)."""
    from safetensors.torch import save_file

    sd = wan_dual_modules_state_dict(transformer)
    assert sd, "no dual-branch modules found (patch_wan_for_dual_branch not applied?)"
    save_file(sd, str(path), metadata={"format": WAN_DUAL_FORMAT, "backbone": "wan2.1"})


def load_wan_dual_modules(transformer: nn.Module, path: str | Path) -> int:
    """Strict load of :func:`save_wan_dual_modules` into a patched transformer. Returns #tensors."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), "pt") as f:
        fmt = (f.metadata() or {}).get("format")
    if fmt != WAN_DUAL_FORMAT:
        raise ValueError(f"{path}: format {fmt!r} is not {WAN_DUAL_FORMAT!r} (an LTX dual-branch file?)")
    sd = load_file(str(path))
    own = {n: p for n, p in transformer.named_parameters()
           if any(m in n for m in DUAL_MODULE_MARKERS) and "lora_" not in n}
    missing, unexpected = sorted(set(own) - set(sd)), sorted(set(sd) - set(own))
    if missing or unexpected:
        raise KeyError(f"{path}: missing {missing[:4]} (+{max(0, len(missing) - 4)}), "
                       f"unexpected {unexpected[:4]} (+{max(0, len(unexpected) - 4)})")
    with torch.no_grad():
        for n, p in own.items():
            assert p.shape == sd[n].shape, (n, tuple(p.shape), tuple(sd[n].shape))
            p.copy_(sd[n].to(device=p.device, dtype=p.dtype))
    return len(own)


__all__ = [
    "WAN_T2V_1_3B_CONFIG", "build_wan_transformer", "pack_wan_latents", "unpack_wan_latents",
    "patch_wan_for_dual_branch", "mark_trainable", "tie_lidar_branch_frozen_base",
    "save_wan_dual_modules", "load_wan_dual_modules",
]


# ---------------------------------------------------------------------------------------------
# CPU gates
# ---------------------------------------------------------------------------------------------

def _run_tests() -> None:
    from peft import LoraConfig

    torch.manual_seed(0)
    tiny = dict(num_attention_heads=2, attention_head_dim=32, in_channels=4, out_channels=4,
                text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2)
    B, C = 2, 4
    (T_r, H_r, W_r), (T_l, H_l, W_l) = (3, 8, 12), (3, 4, 16)   # VAE-latent grids (pre-patch)
    g_r, g_l = (T_r, H_r // 2, W_r // 2), (T_l, H_l // 2, W_l // 2)

    # (0) packing round-trip
    z = torch.randn(B, C, T_r, H_r, W_r)
    assert torch.equal(unpack_wan_latents(pack_wan_latents(z), *g_r), z)
    print("  [ok] pack/unpack round-trip")

    model = build_wan_transformer(config_overrides=tiny, dtype=torch.float32)
    # random non-zero values everywhere (the diffusers init leaves some tables at their defaults)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    vanilla = copy.deepcopy(model).eval()

    z_r, z_l = torch.randn(B, C, T_r, H_r, W_r), torch.randn(B, C, T_l, H_l, W_l)
    ehs = torch.randn(B, 7, tiny["text_dim"])
    t = torch.tensor([300.0, 850.0])
    rays_r = torch.cat([torch.randn(B, T_r * g_r[1] * g_r[2], 3),
                        F.normalize(torch.randn(B, T_r * g_r[1] * g_r[2], 3), dim=-1)], -1)
    rays_l = torch.cat([torch.randn(B, T_l * g_l[1] * g_l[2], 3),
                        F.normalize(torch.randn(B, T_l * g_l[1] * g_l[2], 3), dim=-1)], -1)
    rax = torch.randn(B, T_r * g_r[1] * g_r[2], 4 * C)

    patch_wan_for_dual_branch(model, raxel_dim=4 * C, raxel_hidden_dim=32, raxel_shared_dim=16,
                              gradient_checkpointing=False)
    model.eval()

    def run(m, t_r, t_l, drop=None):
        return m(pack_wan_latents(z_r), pack_wan_latents(z_l), ehs, t_r, t_l, rays_r, rays_l, g_r, g_l,
                 raxel_context=rax, lidar_drop_mask=drop)

    # (1) warm start: zero-init cross-attn + zero-init raxel-ada + uniform per-frame t == vanilla Wan
    with torch.no_grad():
        out_r, out_l = run(model, t[:, None].expand(B, T_r), t[:, None].expand(B, T_l))
        ref_r = vanilla(z_r, t, ehs, return_dict=False)[0]
        ref_l = vanilla(z_l, t, ehs, return_dict=False)[0]
    # Not bit-exact: the patch embedding runs as a linear map instead of a Conv3d, so its 4*C-term
    # sums are accumulated in a different order (fp32 rounding, ~1e-7). Everything after it is the
    # same ops in the same order.
    d_r = (unpack_wan_latents(out_r, *g_r) - ref_r).abs().max().item()
    d_l = (unpack_wan_latents(out_l, *g_l) - ref_l).abs().max().item()
    assert d_r < 1e-5 and d_l < 1e-5, (d_r, d_l)
    print(f"  [ok] warm start == two vanilla Wan forwards (max |diff| rgb {d_r:.1e}, lidar {d_l:.1e})")

    # (2) per-frame timesteps: frame 0 clean changes the output, and only through the modulation
    t_ff = t[:, None].expand(B, T_r).clone()
    t_ff[:, 0] = 0.0
    with torch.no_grad():
        out_ff, _ = run(model, t_ff, t[:, None].expand(B, T_l))
    assert not torch.allclose(out_ff, out_r), "per-frame timestep had no effect"
    print("  [ok] per-frame timesteps (clean first frame) change the RGB output")

    # (3) coupling + CFG drop: open the cross-attn, then lidar_drop_mask must make RGB blind to LiDAR
    with torch.no_grad():
        for blk in list(model.blocks) + list(model.lidar_branch.blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
        for blk in model.blocks:
            blk.proj_raxel_ada.linear.weight.normal_(0, 0.05)
        tt_r, tt_l = t[:, None].expand(B, T_r), t[:, None].expand(B, T_l)
        drop = torch.tensor([True, False])
        a_r, _ = run(model, tt_r, tt_l, drop)
        z_l_saved = z_l.clone()
        z_l.add_(torch.randn_like(z_l))
        b_r, _ = run(model, tt_r, tt_l, drop)
        z_l.copy_(z_l_saved)
    assert torch.allclose(a_r[0], b_r[0], atol=0, rtol=0), "dropped sample still reads LiDAR"
    assert not torch.allclose(a_r[1], b_r[1]), "kept sample does not read LiDAR"
    print("  [ok] CFG drop: dropped sample invariant to LiDAR, kept sample reads it")

    # (4) LoRA on both branches, trainable set, tie of the frozen base, grads, grad checkpointing
    model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_q", "to_k", "to_v", "to_out.0", "ffn.net.2"],
                                 exclude_modules=r".*inter_cross_attn.*", init_lora_weights=True))
    n_train = mark_trainable(model)
    assert any("lidar_branch" in n and "lora_" in n for n, _ in model.named_parameters()), "no LoRA on LiDAR branch"
    assert not any("inter_cross_attn" in n and "lora_" in n for n, _ in model.named_parameters())
    with torch.no_grad():
        before = run(model, tt_r, tt_l)
    freed = tie_lidar_branch_frozen_base(model)
    with torch.no_grad():
        after = run(model, tt_r, tt_l)
    assert freed > 0 and all(torch.equal(x, y) for x, y in zip(before, after))
    print(f"  [ok] LoRA on both branches, {n_train} trainable params, tie frees {freed} B, forward unchanged")

    model.train()
    model._wan_dual_grad_ckpt = True
    o_r, o_l = run(model, t_ff, tt_l)
    (o_r.float().pow(2).mean() + 0.5 * o_l.float().pow(2).mean()).backward()
    got = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert not any(not p.requires_grad and p.grad is not None for p in model.parameters()), "grad on frozen base"
    for must in ("lora_B", "lidar_branch.blocks.0.inter_cross_attn.to_out", "blocks.0.proj_raxel_ada",
                 "shared_raxel_swiglu"):
        assert any(must in n for n in got), f"no gradient reaches {must}"
    print("  [ok] backward under grad checkpointing: grads on LoRA / cross-attn / raxel-ada, none on the base")

    # (5) dual-module save/load round trip into a FRESH patched model (zero-init modules)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "dual_branch_modules_step_00010.safetensors"
        save_wan_dual_modules(model, path)
        fresh = build_wan_transformer(config_overrides=tiny, dtype=torch.float32)
        fresh.load_state_dict({k: v for k, v in vanilla.state_dict().items()})
        patch_wan_for_dual_branch(fresh, raxel_dim=4 * C, raxel_hidden_dim=32, raxel_shared_dim=16,
                                  gradient_checkpointing=False)
        n_loaded = load_wan_dual_modules(fresh, path)
        ref_sd = wan_dual_modules_state_dict(model)
        new_sd = wan_dual_modules_state_dict(fresh)
        assert set(ref_sd) == set(new_sd) and all(torch.equal(ref_sd[k], new_sd[k]) for k in ref_sd)
        assert any(k.startswith("lidar_branch.") for k in ref_sd) and any("proj_raxel_ada" in k for k in ref_sd)
    print(f"  [ok] dual-module save/load round trip ({n_loaded} tensors, both branches + raxel-ada)")
    # (6) the REAL checkpoint path (meta build + assign + RoPE rebuild): only with WAN_REAL_CKPT set
    import os

    real = os.environ.get("WAN_REAL_CKPT")
    if real:
        rm = build_wan_transformer(real, dtype=torch.float32)  # fp32: exact comparison, no bf16 noise
        _assert_no_meta(rm)
        ref_m = copy.deepcopy(rm).eval()
        patch_wan_for_dual_branch(rm, raxel_dim=64, gradient_checkpointing=False)
        rm.eval()
        g_r, g_l, Bq = (2, 2, 3), (2, 1, 4), 1
        zr, zl = torch.randn(Bq, 16, 2, 4, 6), torch.randn(Bq, 16, 2, 2, 8)
        e = torch.randn(Bq, 8, 4096)
        tq = torch.tensor([500.0])
        ray = lambda L: torch.cat([torch.randn(Bq, L, 3), F.normalize(torch.randn(Bq, L, 3), dim=-1)], -1)  # noqa: E731
        with torch.no_grad():
            o_r, o_l = rm(pack_wan_latents(zr), pack_wan_latents(zl), e, tq[:, None].expand(Bq, 2),
                          tq[:, None].expand(Bq, 2), ray(12), ray(8), g_r, g_l, raxel_context=torch.randn(Bq, 12, 64))
            v_r = ref_m(zr, tq, e, return_dict=False)[0]
            v_l = ref_m(zl, tq, e, return_dict=False)[0]
        dr = (unpack_wan_latents(o_r.float(), *g_r) - v_r.float()).abs().max().item()
        dl = (unpack_wan_latents(o_l.float(), *g_l) - v_l.float()).abs().max().item()
        scale = v_r.float().abs().mean().item()
        assert torch.isfinite(o_r).all() and dr < 1e-4 and dl < 1e-4, (dr, dl, scale)
        print(f"  [ok] REAL Wan2.1 weights ({real}): no meta tensor, dual warm start == vanilla (fp32) "
              f"(max |diff| rgb {dr:.2e}, lidar {dl:.2e}, mean |v| {scale:.2f})")
    print("ALL WAN DUAL-BRANCH CPU GATES PASSED")


if __name__ == "__main__":
    _run_tests()
