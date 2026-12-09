"""Wan2.1 conventions shared by every Wan-side script (precompute, LiDAR VAE, trainer, generation).

One place for the choices that must agree everywhere:

* **Weights.** The official ``Wan-AI/Wan2.1-T2V-1.3B`` release (``ckpts/wan_models/Wan2.1-T2V-1.3B``,
  overridable by ``$WAN_CKPT_DIR``), loaded into diffusers 0.33.1 classes from a LOCAL config
  (``from_single_file`` would fetch the config from the hub, which fails offline on Karolina).
* **Latent normalisation.** Wan's own: ``z_norm = (mu - latents_mean) / latents_std`` per channel,
  ``mu`` = the posterior MEAN (deterministic, as Wan and our LTX precompute do). A fine-tuned VAE
  keeps the RGB statistics in its config (user decision 2026-10-05, same convention as the LTX
  LiDAR VAE v2), so encode/decode stay a single affine with ``vae.config``'s numbers.
* **Grids.** 57 frames -> 15 latent frames (x4 causal), H x W -> H/8 x W/8 latents -> H/16 x W/16
  tokens (patch 1x2x2). Tokens are packed ``(p_h, p_w, C)`` = 64 dims (``pack_wan_latents``).
* **Unclamped decode.** diffusers' ``AutoencoderKLWan._decode`` clamps to [-1, 1]. The LiDAR VAE's
  validity channel is a raw logit (BCE-with-logits) and must not be clamped, so
  :func:`wan_decode_raw` replays ``_decode`` without the clamp.
* **Circular azimuth.** :func:`patch_wan_vae_circular_width` makes every width padding of the VAE
  circular (range images wrap at 0/360 deg), mirrored by a ``circular_width.json`` marker next to a
  saved checkpoint so a reload re-applies it (same marker name as the LTX LiDAR VAE).
"""
from __future__ import annotations

import json
import os
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wan_dual_branch_patch import pack_wan_latents, unpack_wan_latents  # noqa: F401  (re-export)

REPO_ROOT = Path(__file__).resolve().parents[2]  # vid_gen/
DEFAULT_WAN_CKPT = REPO_ROOT / "ckpts" / "wan_models" / "Wan2.1-T2V-1.3B"
CIRCULAR_MARKER = "circular_width.json"
WAN_TEMPORAL, WAN_SPATIAL, WAN_PATCH = 4, 8, 2


def wan_ckpt_dir(path: Optional[str | Path] = None) -> Path:
    """The official Wan2.1-T2V-1.3B folder: explicit path > $WAN_CKPT_DIR > ``vid_gen/ckpts/...``."""
    p = Path(path or os.environ.get("WAN_CKPT_DIR", DEFAULT_WAN_CKPT))
    if not (p / "Wan2.1_VAE.pth").exists():
        raise FileNotFoundError(f"no Wan2.1 checkpoint at {p} (expected Wan2.1_VAE.pth); set WAN_CKPT_DIR")
    return p


# ---------------------------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------------------------

def wan_latent_frames(num_frames: int) -> int:
    assert (num_frames - 1) % WAN_TEMPORAL == 0, f"Wan needs 4n+1 frames, got {num_frames}"
    return (num_frames - 1) // WAN_TEMPORAL + 1


def wan_token_grid(num_frames: int, height: int, width: int) -> tuple[int, int, int]:
    """Token grid ``(T_lat, H/16, W/16)`` of a ``num_frames x height x width`` clip."""
    s = WAN_SPATIAL * WAN_PATCH
    assert height % s == 0 and width % s == 0, f"{height}x{width} must be multiples of {s}"
    return wan_latent_frames(num_frames), height // s, width // s


# ---------------------------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------------------------

def load_wan_vae(
    vae_dir: Optional[str | Path] = None,
    ckpt_dir: Optional[str | Path] = None,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
):
    """``AutoencoderKLWan``: the official VAE (``vae_dir=None``) or a fine-tuned ``save_pretrained`` dir.

    A fine-tuned dir carrying the ``circular_width.json`` marker gets its circular azimuth padding
    re-applied (the padding is not part of the weights).
    """
    from diffusers import AutoencoderKLWan

    if vae_dir is None:
        from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

        sd = torch.load(wan_ckpt_dir(ckpt_dir) / "Wan2.1_VAE.pth", map_location="cpu", weights_only=True)
        vae = AutoencoderKLWan()
        vae.load_state_dict(convert_wan_vae_to_diffusers(sd), strict=True)
    else:
        vae = AutoencoderKLWan.from_pretrained(str(vae_dir))
        maybe_patch_wan_vae_circular_from_marker(vae, vae_dir)
    return vae.to(device=device, dtype=dtype).eval()


def _latent_stats(vae, ref: torch.Tensor):
    shape = (1, vae.config.z_dim, 1, 1, 1)
    mean = torch.tensor(vae.config.latents_mean, device=ref.device, dtype=torch.float32).view(shape)
    std = torch.tensor(vae.config.latents_std, device=ref.device, dtype=torch.float32).view(shape)
    return mean, std


def wan_encode(vae, x: torch.Tensor) -> torch.Tensor:
    """Pixels ``(B, 3, T, H, W)`` in [-1, 1] -> normalised latents ``(B, 16, T_lat, H/8, W/8)``, fp32."""
    mu = vae.encode(x.to(vae.dtype)).latent_dist.mean.float()
    mean, std = _latent_stats(vae, mu)
    return (mu - mean) / std


def wan_denormalize(vae, z_norm: torch.Tensor) -> torch.Tensor:
    mean, std = _latent_stats(vae, z_norm)
    return z_norm.float() * std + mean


def wan_decode_raw(vae, z: torch.Tensor) -> torch.Tensor:
    """``AutoencoderKLWan._decode`` WITHOUT the final clamp to [-1, 1] (raw, un-normalised ``z``).

    Same chunked causal loop and feature cache as diffusers 0.33.1; only ``torch.clamp`` is dropped,
    so the LiDAR validity logit and range values outside [-1, 1] keep their value and gradient.
    """
    vae.clear_cache()
    x = vae.post_quant_conv(z)
    outs = []
    for i in range(z.shape[2]):
        vae._conv_idx = [0]
        outs.append(vae.decoder(x[:, :, i: i + 1], feat_cache=vae._feat_map, feat_idx=vae._conv_idx))
    vae.clear_cache()
    return torch.cat(outs, dim=2)


def wan_decode(vae, z_norm: torch.Tensor, clamp: bool = True) -> torch.Tensor:
    """Normalised latents -> pixels. ``clamp=True`` is diffusers' decode (RGB); False for LiDAR."""
    z = wan_denormalize(vae, z_norm).to(vae.dtype)
    return vae.decode(z).sample if clamp else wan_decode_raw(vae, z)


# ---------------------------------------------------------------------------------------------
# LiDAR range images (Wan LiDAR VAE, 64 x 1024 = 32 beams repeated x2)
# ---------------------------------------------------------------------------------------------

LIDAR_WAN_HEIGHT = 64   # rows fed to the Wan LiDAR VAE (32 native beams x2, nearest)
LIDAR_EVAL_HEIGHT = 256  # rows of the range images the LiDAR eval consumes (x8, the LTX-era format)


def decode_wan_lidar(vae, tokens: torch.Tensor, grid: tuple[int, int, int], lidar_scale: float = 1.0,
                     binarize_validity: bool = True, out_height: int = LIDAR_EVAL_HEIGHT) -> torch.Tensor:
    """Packed Wan LiDAR tokens ``(L, 64)`` -> range image ``(T, 3, out_height, W)`` (fp32, CPU).

    Same per-channel post-process as the LTX path (``lidar_vae_decode._postprocess_convout``:
    range/intensity clamped to [-1, 1] x ``lidar_scale``, validity = ±1 or the raw logit) on the
    UNCLAMPED decode. The 64 decoded rows are then repeated to ``out_height`` (nearest), so the saved
    ``{stem}_lidar.pt`` keeps the (T, 3, 256, 1024) layout of every existing LiDAR metric: their
    stride-8 row pick (``range_image_to_points``) lands on the first of each beam's two decoded rows,
    exactly what a stride-2 pick would read on the 64-row image.
    """
    from .lidar_vae_decode import _postprocess_convout

    if tokens.dim() == 2:
        tokens = tokens[None]
    z = unpack_wan_latents(tokens.float(), *grid).to(next(vae.parameters()).device)
    with torch.inference_mode():
        raw = wan_decode_raw(vae, wan_denormalize(vae, z).to(vae.dtype))[0].float().cpu()  # (3, T, H, W)
    out = _postprocess_convout(raw, lidar_scale=lidar_scale, binarize_validity=binarize_validity)
    if out_height and out_height != out.shape[-2]:
        assert out_height % out.shape[-2] == 0, (out_height, tuple(out.shape))
        out = out.repeat_interleave(out_height // out.shape[-2], dim=-2)
    return out


# ---------------------------------------------------------------------------------------------
# Circular width (azimuth) padding
# ---------------------------------------------------------------------------------------------

def _wrap_w(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    parts = []
    if left:
        parts.append(x[..., -left:])
    parts.append(x)
    if right:
        parts.append(x[..., :right])
    return torch.cat(parts, dim=-1) if len(parts) > 1 else x


def _causal_conv3d_forward_circ(self, x, cache_x=None):
    """``WanCausalConv3d.forward`` with the WIDTH padding made circular (H stays zero, T causal)."""
    padding = list(self._padding)  # (w_l, w_r, h_t, h_b, t_front, t_back)
    if cache_x is not None and self._padding[4] > 0:
        cache_x = cache_x.to(x.device)
        x = torch.cat([cache_x, x], dim=2)
        padding[4] -= cache_x.shape[2]
    x = _wrap_w(x, padding[0], padding[1])
    padding[0] = padding[1] = 0
    x = F.pad(x, padding)
    return nn.Conv3d.forward(self, x)


class _CircRightPad2d(nn.Module):
    """Replaces ``nn.ZeroPad2d((0, 1, 0, 1))`` of Wan's downsamplers: wrap 1 column, zero 1 row."""

    def forward(self, x):
        return F.pad(_wrap_w(x, 0, 1), (0, 0, 0, 1))


def _conv2d_forward_circ(self, x):
    ph, pw = self._circ_pad
    x = F.pad(_wrap_w(x, pw, pw), (0, 0, ph, ph))
    return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


def patch_wan_vae_circular_width(vae) -> int:
    """Make every width padding of an ``AutoencoderKLWan`` circular, in place. Returns #patched modules.

    Covers the three padding sites of the Wan VAE: ``WanCausalConv3d`` (manual ``F.pad``), the
    ``ZeroPad2d((0, 1, 0, 1))`` before each stride-2 ``Conv2d`` downsampler, and the ``padding=1``
    ``Conv2d`` after each upsampler. Weights and state_dict keys are unchanged. Idempotent.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanResample

    n = 0
    for m in vae.modules():
        if isinstance(m, WanCausalConv3d) and not getattr(m, "_circular_width", False):
            if m._padding[0] > 0:
                m.forward = types.MethodType(_causal_conv3d_forward_circ, m)
                n += 1
            m._circular_width = True
        elif isinstance(m, WanResample) and not getattr(m, "_circular_width", False):
            if m.mode in ("downsample2d", "downsample3d"):
                assert isinstance(m.resample[0], nn.ZeroPad2d) and m.resample[0].padding == (0, 1, 0, 1)
                m.resample[0] = _CircRightPad2d()
                n += 1
            elif m.mode in ("upsample2d", "upsample3d"):
                conv = m.resample[1]
                assert isinstance(conv, nn.Conv2d) and conv.padding == (1, 1)
                conv._circ_pad = conv.padding
                conv.forward = types.MethodType(_conv2d_forward_circ, conv)
                n += 1
            m._circular_width = True
    vae._circular_width = True
    return n


def write_circular_marker(save_dir: str | Path) -> None:
    Path(save_dir, CIRCULAR_MARKER).write_text(json.dumps({"circular_width": True, "backbone": "wan2.1"}))


def maybe_patch_wan_vae_circular_from_marker(vae, vae_dir: str | Path) -> bool:
    marker = Path(vae_dir) / CIRCULAR_MARKER
    if marker.exists() and json.loads(marker.read_text()).get("circular_width", False):
        patch_wan_vae_circular_width(vae)
        return True
    return False


# ---------------------------------------------------------------------------------------------
# CPU gates
# ---------------------------------------------------------------------------------------------

def _run_tests() -> None:
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
                           latents_mean=[0.1, -0.2, 0.3, 0.0], latents_std=[1.5, 0.5, 2.0, 1.0]).eval()
    with torch.no_grad():
        for p in vae.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = torch.rand(1, 3, 9, 32, 64) * 2 - 1

    # (1) unclamped decode == diffusers decode wherever the latter is not clamped
    with torch.no_grad():
        z = wan_encode(vae, x)
        a, b = wan_decode(vae, z, clamp=True), wan_decode(vae, z, clamp=False)
    inside = b.abs() < 1
    assert torch.equal(a[inside], b[inside]) and torch.equal(a, b.clamp(-1, 1))
    print(f"  [ok] raw decode == diffusers decode before its clamp ({(~inside).float().mean():.1%} clamped)")

    # (2) normalisation round trip
    zr = wan_denormalize(vae, z)
    mean, std = _latent_stats(vae, zr)
    assert torch.allclose((zr - mean) / std, z, atol=1e-6)
    print("  [ok] latent normalisation round trip")

    # (3) circular width: a W-roll by the total stride (8 px) rolls the latent by 1 column, exactly
    #     what zero padding cannot do (it breaks at the 0/360 deg seam).
    def roll_err(m):
        with torch.no_grad():
            z0 = m.encode(x).latent_dist.mean
            z1 = m.encode(torch.roll(x, 8, dims=-1)).latent_dist.mean
            d0, d1 = wan_decode_raw(m, z0), wan_decode_raw(m, torch.roll(z0, 1, dims=-1))
        return (torch.roll(z0, 1, dims=-1) - z1).abs().max().item(), (torch.roll(d0, 8, dims=-1) - d1).abs().max().item()

    e_zero = roll_err(vae)
    n = patch_wan_vae_circular_width(vae)
    e_circ = roll_err(vae)
    assert e_circ[0] < 1e-5 and e_circ[1] < 1e-5, e_circ
    assert e_zero[0] > 1e-3, "zero padding should break roll-equivariance (test is vacuous)"
    print(f"  [ok] circular width ({n} modules): roll-equivariant encode {e_circ[0]:.1e} / decode {e_circ[1]:.1e}"
          f" (zero padding: {e_zero[0]:.1e} / {e_zero[1]:.1e})")
    assert patch_wan_vae_circular_width(vae) == 0
    print("  [ok] patch is idempotent")

    # (4) LiDAR decode: unpack -> unclamped decode -> per-channel post-process -> rows repeated x4
    zt = wan_encode(vae, x)                                   # (1, 4, 3, 4, 8)
    toks = pack_wan_latents(zt)[0]                            # (3*2*4, 16)
    lid = decode_wan_lidar(vae, toks, (zt.shape[2], zt.shape[3] // 2, zt.shape[4] // 2), out_height=4 * 32)
    assert lid.shape == (9, 3, 128, 64), tuple(lid.shape)
    assert set(lid[:, 2].unique().tolist()) <= {-1.0, 1.0} and lid[:, :2].abs().max() <= 1.0
    assert torch.equal(lid[:, :, 0::4], lid[:, :, 3::4]), "rows not repeated"
    with torch.no_grad():
        raw = wan_decode_raw(vae, wan_denormalize(vae, zt))[0]
    assert torch.equal(lid[:, 0, 0::4], raw[0].clamp(-1, 1)), "range channel != clamped raw decode"
    print("  [ok] LiDAR decode: (T,3,4H,W), validity +-1, range = clamped raw decode, rows repeated")

    # (5) grids
    assert wan_token_grid(57, 448, 768) == (15, 28, 48) and wan_token_grid(57, 224, 384) == (15, 14, 24)
    assert wan_token_grid(57, 64, 1024) == (15, 4, 64)
    print("  [ok] token grids 768x448 -> 15x28x48, 384x224 -> 15x14x24, LiDAR 64x1024 -> 15x4x64")
    print("ALL WAN UTILS CPU GATES PASSED")


if __name__ == "__main__":
    _run_tests()
