"""Raxel embeddings from nuScenes camera parameters.

Following the Rays-as-Pixels paper (arXiv 2604.09429), a raxel is a per-pixel
3-vector encoding both the ray direction and origin in a chosen reference
frame, by simple componentwise sum:

    raxel = d + o

with

    d = R_rel @ K^{-1} (u + 0.5, v + 0.5, 1) / ‖·‖    (unit ray dir, world)
    o = T_rel[:3, 3]                                  (camera center, world)

The reference (= world) frame for each clip is the ego vehicle pose at frame 0,
so c2w(t) = T_ego0_ego(t) @ T_ego_cam — exactly the camera-to-world matrix
already built in :mod:`joli_pipeline.plucker`. The intrinsic scaling and
``ray_condition``-style pixel grid are also shared with that module.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from .plucker import (
    PluckerCamLookup,
    build_c2w,
    k3x3_to_fxfycxcy,
    pixel_centre_grid,
    scale_intrinsics,
)


class RaxelLatentLookup:
    """In-memory map ``stem -> packed raxel latent`` for raxel conditioning.

    Eagerly loads precomputed raxel latents from a directory (one ``.pt`` per
    clip, schema matching ``scripts/precompute_raxel_latents.py``). Each file
    holds an already-packed ``(L, C)`` tensor in the LTX VAE latent space, so
    the trainer can pass them straight to the patched transformer as
    ``raxel_context`` without any encoder forward.

    Memory: ~700 KB per clip in bf16 (L=2688, C=128). The full nuScenes train
    split fits in a few GB of host RAM.
    """

    def __init__(self, latents_dir: str | Path):
        latents_dir = Path(latents_dir)
        files = sorted(latents_dir.glob("*.pt"))
        assert files, f"no raxel latents found in {latents_dir}"

        self._idx: dict[str, int] = {}
        # (N, L, C) on CPU — moved to device per-batch in get_batch. Preallocated and
        # filled slice-by-slice so the per-clip tensors don't coexist with a stacked
        # copy (halves the load-time RAM peak; the train split is a few GB).
        latents = None
        T_first = H_first = W_first = None
        L_first = C_first = None
        for i, p in enumerate(files):
            d = torch.load(str(p), map_location="cpu", weights_only=True)
            l = d["latents"]
            T, H, W = int(d["num_frames"]), int(d["height"]), int(d["width"])
            if i == 0:
                T_first, H_first, W_first = T, H, W
                L_first, C_first = int(l.shape[0]), int(l.shape[1])
                latents = torch.empty((len(files), L_first, C_first), dtype=l.dtype)
            else:
                assert (T, H, W) == (T_first, H_first, W_first), (
                    f"non-uniform raxel grid in {latents_dir}: {p.name} has "
                    f"(T={T}, H={H}, W={W}) vs ({T_first}, {H_first}, {W_first})"
                )
                assert tuple(l.shape) == (L_first, C_first), (
                    f"non-uniform packed shape in {latents_dir}: {p.name} has "
                    f"{tuple(l.shape)} vs ({L_first}, {C_first})"
                )
                assert l.dtype == latents.dtype, (
                    f"non-uniform dtype in {latents_dir}: {p.name} has {l.dtype} "
                    f"vs {latents.dtype}"
                )
            self._idx[p.stem] = i
            latents[i].copy_(l)

        self.latents = latents
        self.num_clips = len(files)
        self.num_frames = T_first
        self.latent_height = H_first
        self.latent_width = W_first
        self.dim = C_first

    def __contains__(self, stem: str) -> bool:
        return stem in self._idx

    def get_batch(
        self,
        stems: list[str],
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return a ``(B, L, C)`` raxel context tensor for the given stems."""
        try:
            idx = torch.tensor([self._idx[s] for s in stems], dtype=torch.long)
        except KeyError as e:
            raise KeyError(
                f"stem {e.args[0]!r} not found in raxel lookup "
                f"({self.num_clips} clips); is the raxel_latents_dir the same "
                f"split as the dataset?"
            ) from e
        out = self.latents[idx].to(device=device)
        if dtype is not None:
            out = out.to(dtype=dtype)
        return out.contiguous()


def raxel_condition(
    K: torch.Tensor,
    c2w: torch.Tensor,
    H: int,
    W: int,
    d_scale: float = 1.0,
) -> torch.Tensor:
    """Compute per-pixel raxels d_scale * d + o.

    Args:
        K:   (B, V, 4) with [fx, fy, cx, cy] already scaled to (H, W). ``V`` may
             be 1 to broadcast a per-clip intrinsic over the views of ``c2w``.
        c2w: (B, V, 4, 4).
        d_scale: multiplier applied to the unit ray direction before the sum
             ``raxel = d_scale * d + o``. Default 1.0 = original raxel (unit d).
             Up-weighting d gives the direction more magnitude relative to the
             origin (up to ~50 m) so it survives the lossy d+o sum through the
             VAE; pair with a larger ``raxel_scale`` at precompute time.

    Returns:
        raxel: (B, V, H, W, 3), per-pixel d_scale * d + o in the world (= ego_0) frame.
    """
    assert K.ndim == 3 and K.shape[-1] == 4, f"K must be (B,V,4), got {tuple(K.shape)}"
    assert c2w.ndim == 4 and c2w.shape[-2:] == (4, 4), f"c2w must be (B,V,4,4), got {tuple(c2w.shape)}"
    B, V = c2w.shape[:2]
    assert K.shape[0] == B and K.shape[1] in (1, V), (
        f"K {tuple(K.shape)} not broadcastable to c2w {tuple(c2w.shape)}"
    )
    device, dtype = c2w.device, c2w.dtype

    # Cached per (H, W, device, dtype): deterministic, and compute_raxel_for_batch rebuilds it
    # every training step otherwise. See plucker.pixel_centre_grid.
    i, j = pixel_centre_grid(H, W, device, dtype)

    fx, fy, cx, cy = K.chunk(4, dim=-1)  # each (B, V or 1, 1)

    xs = (i - cx) / fx
    ys = (j - cy) / fy
    zs = torch.ones_like(xs)

    directions = torch.stack((xs, ys, zs), dim=-1)  # (B, V or 1, H*W, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)

    rays_d = directions @ c2w[..., :3, :3].transpose(-1, -2)  # broadcasts to (B, V, H*W, 3)
    rays_o = c2w[..., :3, 3][:, :, None]                      # (B, V, 1, 3)
    raxel = d_scale * rays_d + rays_o
    return raxel.reshape(B, V, H, W, 3)


def compute_raxel_for_entry(
    entry_cam: dict,
    height: int = 448,
    width: int = 768,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    d_scale: float = 1.0,
) -> torch.Tensor:
    """Compute raxel embeddings for one clip entry of the camera JSON.

    ``d_scale`` multiplies the unit ray direction before the d + o sum (see
    :func:`raxel_condition`). Default 1.0 = original unit-d raxel.

    Returns:
        raxel: (T, 3, H, W).
    """
    device = torch.device(device) if device is not None else torch.device("cpu")

    K_native = torch.as_tensor(entry_cam["cam_intrinsics"], dtype=dtype, device=device)
    src_h, src_w = entry_cam["src_hw"]
    K_scaled = scale_intrinsics(K_native, (src_h, src_w), (height, width))
    K_fxfycxcy = k3x3_to_fxfycxcy(K_scaled)  # (4,)

    T_ego_cam = torch.as_tensor(entry_cam["T_ego_cam"], dtype=dtype, device=device)
    T_ego0_ego = torch.as_tensor(entry_cam["T_ego0_ego"], dtype=dtype, device=device)  # (T,4,4)
    c2w = build_c2w(T_ego0_ego, T_ego_cam)  # (T, 4, 4)

    K_bv = K_fxfycxcy.reshape(1, 1, 4)  # broadcast over T
    c2w_bv = c2w.unsqueeze(0)  # (1, T, 4, 4)

    raxel = raxel_condition(K_bv, c2w_bv, height, width, d_scale=d_scale)  # (1, T, H, W, 3)
    return raxel[0].permute(0, 3, 1, 2).contiguous()  # (T, 3, H, W)


def compute_raxel_for_batch(
    cam_batch: dict[str, torch.Tensor],
    height: int,
    width: int,
    d_scale: float = 1.0,
) -> torch.Tensor:
    """Vectorised raxel computation for a batched dict (default-collated).

    Same input convention as ``plucker.compute_plucker_for_batch``; the only
    difference is that the per-pixel encoding is the 3-channel sum d + o
    instead of the 6-channel [moment, direction] Plücker encoding.

    Args:
        cam_batch: dict with stacked tensors:
            - ``cam_intrinsics``: ``(B, 3, 3)`` at native source resolution
            - ``src_hw``: ``(B, 2)`` — (src_h, src_w) for each clip
            - ``T_ego_cam``: ``(B, 4, 4)``
            - ``T_ego0_ego``: ``(B, T, 4, 4)``
        height: target pixel height.
        width: target pixel width.

    Returns:
        ``(B, 3, T, H, W)`` per-pixel raxels in the per-clip ego_0 frame.
    """
    K_native = cam_batch["cam_intrinsics"]                   # (B, 3, 3)
    src_hw = cam_batch["src_hw"]                             # (B, 2)
    T_ego_cam = cam_batch["T_ego_cam"]                       # (B, 4, 4)
    T_ego0_ego = cam_batch["T_ego0_ego"]                     # (B, T, 4, 4)

    dtype = K_native.dtype
    B = T_ego0_ego.shape[0]

    sx = (width / src_hw[:, 1].to(dtype)).view(B, 1, 1)
    sy = (height / src_hw[:, 0].to(dtype)).view(B, 1, 1)
    zero = torch.zeros_like(sx)
    one = torch.ones_like(sx)
    S = torch.cat(
        [torch.cat([sx, zero, zero], dim=2),
         torch.cat([zero, sy, zero], dim=2),
         torch.cat([zero, zero, one], dim=2)],
        dim=1,
    )                                                        # (B, 3, 3)
    K_scaled = S @ K_native                                  # (B, 3, 3)
    K_fxfycxcy = k3x3_to_fxfycxcy(K_scaled)                  # (B, 4)

    K_bt = K_fxfycxcy.unsqueeze(1)                           # (B, 1, 4), broadcast over T
    c2w = T_ego0_ego @ T_ego_cam.unsqueeze(1)                # (B, T, 4, 4)

    raxel = raxel_condition(K_bt, c2w, height, width, d_scale=d_scale)  # (B, T, H, W, 3)
    return raxel.permute(0, 4, 1, 2, 3).contiguous()         # (B, 3, T, H, W)


# expose a single symbol named for raxel users; keep a single implementation.
RaxelCamLookup = PluckerCamLookup


def _run_tests(entry_cam: dict, height: int, width: int, d_scale: float = 1.0) -> None:
    T = int(entry_cam["num_frames"])
    raxel = compute_raxel_for_entry(entry_cam, height=height, width=width,
                                    dtype=torch.float64, d_scale=d_scale)

    assert raxel.shape == (T, 3, height, width), (
        f"unexpected shape {tuple(raxel.shape)}, expected {(T, 3, height, width)}"
    )
    assert torch.isfinite(raxel).all(), "raxel contains NaN / inf"
    print(f"shape check          : OK {tuple(raxel.shape)}")

    # rebuild c2w to reconstruct (d, o) and verify the d + o invariant.
    K_native = torch.as_tensor(entry_cam["cam_intrinsics"], dtype=torch.float64)
    src_h, src_w = entry_cam["src_hw"]
    K_scaled = scale_intrinsics(K_native, (src_h, src_w), (height, width))
    T_ego_cam = torch.as_tensor(entry_cam["T_ego_cam"], dtype=torch.float64)
    T_ego0_ego = torch.as_tensor(entry_cam["T_ego0_ego"], dtype=torch.float64)
    c2w = build_c2w(T_ego0_ego, T_ego_cam)                # (T, 4, 4)

    o = c2w[:, :3, 3]                                     # (T, 3)
    o_map = o[:, :, None, None].expand(T, 3, height, width)
    d = raxel - o_map                                     # (T, 3, H, W) = d_scale * unit_d

    # recovered direction has norm == d_scale (unit direction scaled by d_scale).
    d_norm = d.norm(dim=1) / d_scale
    assert torch.allclose(d_norm, torch.ones_like(d_norm), atol=1e-6), (
        f"recovered direction not d_scale-norm: "
        f"min={d_norm.min()}, max={d_norm.max()} (d_scale={d_scale})"
    )
    print(f"‖raxel-o‖ = d_scale  : OK (d_scale={d_scale}, max |‖d‖/d_scale-1| "
          f"= {(d_norm - 1).abs().max():.2e})")

    # center-pixel sanity at frame 0: d ≈ +x_ego.
    h_c, w_c = height // 2, width // 2
    d0 = d[0, :, h_c, w_c]
    d0 = d0 / d0.norm()
    expected_forward = torch.tensor([1.0, 0.0, 0.0], dtype=d0.dtype)
    cos_angle = torch.dot(d0, expected_forward).clamp(-1.0, 1.0).item()
    angle_rad = math.acos(cos_angle)
    assert angle_rad < 0.10, (  # ~5.7°
        f"center-pixel ray at frame 0 not pointing +x_ego: "
        f"dir={d0.tolist()}, angle={angle_rad:.3f} rad"
    )
    print(f"center ray vs +x_ego : OK ({math.degrees(angle_rad):.2f}°)")

    # frame-0 origin sanity: o(0) ≈ T_ego_cam[:3, 3] (the camera mount point).
    o0 = o[0]
    o0_expected = T_ego_cam[:3, 3]
    o0_err = (o0 - o0_expected).abs().max().item()
    assert o0_err < 1e-9, f"o(0) != T_ego_cam[:3,3] (err={o0_err})"
    print(f"frame-0 origin       : OK (o0 = {o0.tolist()})")


def main() -> None:
    default_json = (
        Path("data/nuscenes_clips/val/nuscenes_clips_val_cam.json")
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, default=default_json,
                   help="Path to a nuscenes_clips_*_cam(_subset).json file.")
    p.add_argument("--entry", type=int, default=0, help="Index of the entry to test.")
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--d_scale", type=float, default=1.0,
                   help="Multiplier on the unit ray direction (raxel = d_scale*d + o).")
    args = p.parse_args()

    assert args.json.exists(), f"missing camera JSON: {args.json}"
    with open(args.json) as f:
        entries = json.load(f)
    assert len(entries) > 0, f"empty JSON: {args.json}"
    idx = args.entry
    assert 0 <= idx < len(entries), f"--entry {idx} out of range (n={len(entries)})"
    entry = entries[idx]

    print(f"JSON               : {args.json}")
    print(f"entries            : {len(entries)}")
    print(f"using entry        : [{idx}] {entry['scene_name']}_clip{entry['clip_idx']:03d}")
    print(f"num_frames         : {entry['num_frames']}")
    print(f"src_hw             : {entry['src_hw']}")
    print(f"target (H, W)      : ({args.height}, {args.width})")
    print(f"d_scale            : {args.d_scale}")
    print()

    _run_tests(entry, height=args.height, width=args.width, d_scale=args.d_scale)
    print("\nall checks passed.")


if __name__ == "__main__":
    main()
