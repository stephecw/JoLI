"""Conditional inference for the DUAL-BRANCH RGB+LiDAR LTX model (3 modes).

Two independent LTX branches (RGB + LiDAR range-image), coupled by the inter-modal cross-attn
with UCPE Relative Ray Encoding (patch: ``joli_pipeline.ltx_dual_branch_patch``). This runs a
custom denoising loop over the 3 inference trajectories — each a frozen/generated split that
matches a training regime:

  * ``rgb_from_lidar`` (i2v): clean LiDAR (s_lidar=0 everywhere) + clean first RGB frame
    -> generate the rest of the RGB video.
  * ``joint`` (i2v): clean first RGB frame -> generate the rest of RGB + all LiDAR.
  * ``lidar_from_rgb``: clean full RGB (s_rgb=0 everywhere) -> generate the LiDAR range images.

Per-token ray geometry (``ray_geom_rgb`` / ``ray_geom_lidar``) feeds the inter-modal RRE; raxels
(``raxel_latents_s50``) condition the RGB branch. CFG is text-only by default; two opt-in flags make
the uncond half INTER-MODAL as well — ``--cfg_drop_cross_attn`` (cuts the RGB->LiDAR cross-attn
there; for runs trained with ``conditioning.cfg_uncond_p``) and ``--cfg_lidar_null`` (replaces the
LiDAR latent by the learned ``lidar_null`` there; for any run trained with the default
``modality_drop_mode='null_token'`` + ``lidar_drop_p > 0``). A third, ``--cfg_no_first_frame``,
makes the uncond half drop the i2v ANCHOR instead (the frozen first RGB latent frame is put back on
the noisy trajectory there), so guidance amplifies the first frame as well as the text; it needs a
run trained with ``conditioning.first_frame_conditioning_p < 1`` (both regimes in distribution).
Both branches use the training
rope path (num_frames/h/w + rope_interpolation_scale, video_coords=None) — identical between train
and inference by construction. RGB decodes to mp4; LiDAR decodes to a (T,3,256,1024) range-image
tensor (un-normalised to [-1,1]) for the eval gate (scripts/eval_lidar_range_decoded.py).

In-pipeline PSNR/SSIM (RGB stream vs GT clip) is computed for the RGB-producing modes
(joint / rgb_from_lidar) and written to metrics/<run>_results.txt; disable with --no_psnr_ssim.

Self-check (CPU, no weights):  python generate_val_dual.py --self_check
"""

import argparse
import gc
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import torch
from diffusers.utils import export_to_video

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.inference_geometry import InferenceGeometry
from src.lidar_vae_decode import decode_lidar_range  # noqa: E402
from src.ltx_dual_branch_patch import (  # noqa: E402
    dual_modules_injection_flags,
    dual_modules_lidar_ring_meta,
    dual_modules_rgb_ring_meta,
    dual_modules_rgb_time_radius,
    load_dual_branch_modules,
    patch_transformer_for_dual_branch,
    tie_inter_cam_frozen_base,
    tie_lidar_branch_frozen_base,
)

from ltxv_trainer.ltxv_pipeline import (  # noqa: E402
    LTXConditionPipeline,
    linear_quadratic_schedule,
    retrieve_timesteps,
)
from ltxv_trainer.ltxv_utils import decode_video, get_rope_scale_factors  # noqa: E402

RGB_CH = 128
MODES = ("rgb_from_lidar", "joint", "lidar_from_rgb")


def _frozen_masks(mode, rgb_lat, lidar_lat, B, L_rgb, L_lidar, ff_end, device, dtype,
                  lidar_ff_end=0, n_cams=1, l_cam=None):
    """(rgb_frozen, lidar_frozen, clean_rgb, clean_lidar) for a mode.

    ``lidar_ff_end`` > 0 (ROLLOUT only) additionally freezes the first ``lidar_ff_end``
    LiDAR tokens to ``lidar_lat[:, :lidar_ff_end]`` in ``joint`` mode — i.e. an i2v
    seed on the LiDAR stream too (last range frame of the previous round). 0 (default)
    keeps the trained ``joint`` behaviour (LiDAR fully generated) byte-identical.

    MULTI-CAMERA (``n_cams`` > 1, ``l_cam`` = tokens per camera): the RGB token axis is the
    canonical ``(cam, t, h, w)`` concatenation of the ring's views, so the i2v freeze is NOT the
    first ``ff_end`` tokens — that would freeze the first camera's first ``ff_end/(H*W)`` latent
    frames and leave the five other views entirely un-anchored. ``ff_end`` is the PER-CAMERA
    prefix and the mask is stamped once per camera at ``c*l_cam``, exactly like the trainer's
    ``ff_token[ff_fire, _c * L_cam : _c * L_cam + first_frame_end]``
    (``JointRgbLidarTrainingStrategy.prepare_batch``). At ``n_cams == 1`` this reduces to the
    single contiguous prefix, byte-identical to before.
    """
    # Preconditions stated HERE, per mode. Every branch below dereferences at least one of the two
    # latents, so a None reaches the caller as a TypeError inside torch.where ~40 lines downstream
    # (or as an opaque None subscript), pointing nowhere near the argument that was actually wrong.
    # `joint` is the only mode that tolerates lidar_lat=None -- and only without the rollout LiDAR
    # i2v seed, which the existing assert below covers.
    assert rgb_lat is not None, (
        f"mode={mode!r} needs rgb_lat (frozen RGB conditioning in 'lidar_from_rgb', i2v seed "
        f"otherwise -- read unconditionally even when ff_end == 0)"
    )
    if mode == "rgb_from_lidar":
        assert lidar_lat is not None, (
            "mode='rgb_from_lidar' needs lidar_lat: the LiDAR stream IS the frozen conditioning "
            "the RGB is generated from"
        )

    if l_cam is None:
        l_cam = L_rgb
    assert n_cams >= 1 and n_cams * l_cam == L_rgb, (
        f"multi-cam mask: n_cams*l_cam = {n_cams}*{l_cam} != L_rgb = {L_rgb}")
    assert ff_end <= l_cam, (
        f"i2v prefix ff_end={ff_end} exceeds one camera's token count l_cam={l_cam}")

    rgb_frozen = torch.zeros(B, L_rgb, dtype=torch.bool, device=device)
    lidar_frozen = torch.zeros(B, L_lidar, dtype=torch.bool, device=device)
    clean_rgb = torch.zeros(B, L_rgb, RGB_CH, device=device, dtype=dtype)
    clean_lidar = torch.zeros(B, L_lidar, RGB_CH, device=device, dtype=dtype)

    def _freeze_rgb_i2v():
        """Per-camera i2v prefix (one contiguous slice per view; the whole prefix at n_cams=1)."""
        for c in range(n_cams):
            s = c * l_cam
            rgb_frozen[:, s:s + ff_end] = True
            clean_rgb[:, s:s + ff_end] = rgb_lat[:, s:s + ff_end]

    if mode == "rgb_from_lidar":
        lidar_frozen[:] = True
        clean_lidar = lidar_lat
        _freeze_rgb_i2v()
    elif mode == "joint":
        _freeze_rgb_i2v()
        if lidar_ff_end > 0:
            assert lidar_lat is not None, "rollout LiDAR i2v needs a seeded lidar_lat"
            lidar_frozen[:, :lidar_ff_end] = True
            clean_lidar[:, :lidar_ff_end] = lidar_lat[:, :lidar_ff_end]
    elif mode == "lidar_from_rgb":
        rgb_frozen[:] = True
        clean_rgb = rgb_lat
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return rgb_frozen, lidar_frozen, clean_rgb, clean_lidar


NOISE_SCHEDULES = ("sync", "lidar_lead", "rgb_lead", "annealed", "cascade")

NOISE_SEED_MODES = ("shared", "stem")


def _clip_noise_seed(stem, base_seed, mode):
    """Per-clip seed for the initial FM noise draw.

    ``shared`` (default, legacy): every clip re-seeds with ``base_seed`` -> ALL clips share the
    exact same noise realisation (batch-invariant, but zero prior diversity across the val set;
    a candidate FVD/cd-FVD bias, since the prior can't contribute inter-clip variance and any
    per-noise artefact is correlated across clips).

    ``stem``: seed = stable_hash(stem) XOR base_seed. Still a pure function of (stem, base_seed)
    -> **batch-invariant** (seed doesn't depend on batch position/shard) AND **paired across
    model variants** (same stem -> same noise for every checkpoint we compare), while giving each
    clip its OWN prior realisation. We use a STABLE hash (SHA-1) on purpose: Python's builtin
    ``hash(str)`` is PYTHONHASHSEED-salted -> different per process/run, which would silently break
    both the cross-shard determinism and the cross-variant pairing.
    """
    if mode == "shared":
        return int(base_seed)
    h = int.from_bytes(hashlib.sha1(stem.encode("utf-8")).digest()[:8], "big")
    # keep it a valid positive int64 for torch.Generator.manual_seed across torch versions.
    return (h ^ (int(base_seed) & 0xFFFFFFFFFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF


def _branch_sigma_schedules(master, noise_schedule, delta_lambda=2.0, anneal_u=0.7):
    """Per-branch sigma sequences from the shared master grid, via a log-SNR (lambda) offset.

    ``master`` = the scheduler's sigma grid (T,) descending, master[0]~=1, master[-1]==0 (length N+1).
    We keep one master schedule and give each branch its own grid:

        lambda(t) = 2*log((1-t)/t) = -2*logit(t)  =>  t_m(k) = sigmoid( logit(master_k) - delta_m(k)/2 )

    Convention: delta > 0 => that branch is CLEANER (smaller t, ahead). The baseline (sync) is
    delta_rgb = delta_lidar = 0, which returns the master grid verbatim (no logit/sigmoid round-trip).

    Returns (sig_rgb, sig_lidar, k_star) each length N+1; k_star is the annealed LiDAR->0 step (else None).
    'cascade' returns master for both (its two legs are driven from `master` directly in the loop).
    """
    if noise_schedule not in NOISE_SCHEDULES:
        raise ValueError(f"unknown noise_schedule {noise_schedule!r} (choices: {NOISE_SCHEDULES})")
    device = master.device
    Np1 = master.shape[0]
    N = Np1 - 1
    k = torch.arange(Np1, device=device, dtype=torch.float32)
    u = k / N
    eps = 1e-6
    m_cl = master.clamp(eps, 1.0 - eps)
    logit_master = torch.log(m_cl) - torch.log1p(-m_cl)  # logit(master), finite

    def _apply_delta(delta):
        sig = torch.sigmoid(logit_master - delta / 2.0)
        return torch.where(delta == 0, master, sig)  # exact master where no offset

    k_star = None
    if noise_schedule in ("sync", "cascade"):
        sig_rgb = master.clone()
        sig_lidar = master.clone()
    elif noise_schedule == "lidar_lead":
        taper = torch.sin(math.pi * u)  # 0 at both ends -> branches cross (0,0) together
        sig_rgb = master.clone()
        sig_lidar = _apply_delta(delta_lambda * taper)
    elif noise_schedule == "rgb_lead":
        taper = torch.sin(math.pi * u)
        sig_rgb = _apply_delta(delta_lambda * taper)
        sig_lidar = master.clone()
    elif noise_schedule == "annealed":
        sig_rgb = master.clone()
        k_star = max(1, min(N, int(round(anneal_u * N))))
        # LiDAR traverses the master lambda-curve COMPRESSED into [0, k_star] (reaches 0 at k_star),
        # then stays 0 (frozen) for the tail -> the trained lidar_clean / rgb_from_lidar regime.
        pos = torch.clamp(k * (N / k_star), max=float(N))       # fractional master index
        lo = pos.floor().long().clamp(max=N - 1)
        w = pos - lo.to(torch.float32)
        lg = logit_master[lo] * (1.0 - w) + logit_master[lo + 1] * w
        sig_lidar = torch.sigmoid(lg)
        sig_lidar[k >= k_star] = 0.0
    # Pin exact endpoints (sin(pi) is ~1e-16, not 0; guarantees both branches start at tau_0, land on 0).
    for s in (sig_rgb, sig_lidar):
        s[0] = master[0]
        s[-1] = master[-1]
    return sig_rgb, sig_lidar, k_star


@torch.no_grad()
def generate_dual(
    transformer, scheduler, mode, rgb_lat, lidar_lat, rays_rgb, rays_lidar, raxel_ctx,
    rgb_grid, lidar_grid, fps,
    prompt_embeds, prompt_mask, neg_embeds, neg_mask,
    num_steps, guidance_scale, generator, device, dtype,
    num_cond_latent_frames=1,
    rabeam_ctx=None,
    num_cond_lidar_latent_frames=0,
    rgb_noise=None,
    lidar_noise=None,
    noise_schedule="sync",
    delta_lambda=2.0,
    anneal_u=0.7,
    cfg_drop_cross_attn=False,
    cfg_lidar_null=False,
    cfg_no_first_frame=False,
    num_cameras=1,
    num_cameras_lidar=1,
    lidar_other_views_downsample=1,
):
    """Dual denoising loop. Returns (rgb_final, lidar_final) packed (B, L_*, 128).

    ``num_cameras_lidar`` > 1 = a DEPTH ring on the 2nd branch (``..._joint_rgb_depth_ring6*``): the
    2nd stream carries that many views in ``(cam, t, h, w)`` order; ``lidar_grid`` is the FRONT view's
    grid and, with ``lidar_other_views_downsample`` = f > 1, the other views are on (T, H/f, W/f).
    ``rays_lidar`` follows the same layout. The depth views are fully generated (never frozen).

    ``num_cameras`` > 1 = the 6-camera ring (``..._ring6``): the RGB stream carries that many views
    concatenated on the token axis in the canonical ``(cam, t, h, w)`` order, so
    ``L_rgb = num_cameras * Tr*Hr*Wr`` while ``rgb_grid`` stays the PER-CAMERA grid (that is what the
    patched forward wants — it folds the cameras into the batch dim for everything per-camera).
    ``rays_rgb`` / ``raxel_ctx`` follow the same layout, and the i2v freeze is applied per camera.

    ``num_cond_latent_frames`` = how many leading LATENT frames of the RGB stream are
    frozen (clean, timestep 0) as i2v conditioning. 1 = the standard single-frame i2v the
    model was TRAINED with (latent frame 0 = video frame 0). >1 conditions on the first K
    latent frames (K=2 -> latent frames 0,1 = video frames 0..8) — this is OUT-OF-DISTRIBUTION
    for a model trained with K=1 (used as a capability probe). The LiDAR stream is never frozen
    in ``joint`` mode by default; ``num_cond_lidar_latent_frames=1`` freezes its first frame.

    ``cfg_drop_cross_attn`` makes the CFG's UNCOND half a JOINT uncond (for runs trained with
    ``conditioning.cfg_uncond_p``): on the ``[uncond ; cond]`` batch the RGB branch's inter-modal
    cross-attn towards LiDAR becomes the identity **on the uncond half only**, via
    ``lidar_drop_mask = [True]*B + [False]*B`` (the model must be patched with
    ``modality_drop_mode="cross_attn_identity"``). So ``v_cond`` = cross-attn + caption and
    ``v_uncond`` = no cross-attn + the null caption, and guidance amplifies text AND the LiDAR->RGB
    conditioning at once. Distinct from the GLOBAL ``--drop_rgb_cross_attn``, which cuts the
    cross-attn on BOTH halves (v_cond would lose LiDAR too, leaving text-only guidance).

    ``cfg_lidar_null`` is the LEGACY-DROP sibling of the above, for runs trained with the DEFAULT
    ``modality_drop_mode='null_token'`` + ``conditioning.lidar_drop_p > 0`` (e.g. the baseline
    ``..._vae_v2`` run, lidar_drop_p=0.1). Same ``lidar_drop_mask = [True]*B + [False]*B``, but under
    null-token semantics it replaces the LiDAR INPUT LATENT by the learned ``lidar_null`` on the
    uncond half — so ``v_uncond`` = negative prompt + NO LiDAR AT ALL (the model's own trained
    "LiDAR absent" state), ``v_cond`` = caption + the real LiDAR latent. The guidance direction is
    therefore "text AND LiDAR" vs "neither" — an in-distribution inter-modal CFG that needs no
    dedicated ``cfg_uncond_p`` run.

    ⚠️ Under this drop the LiDAR branch's OWN input is nulled too, and training EXCLUDED those
    samples from ``loss_lidar`` (``lidar_loss_drop = batch.lidar_drop_mask``) -> ``v_uncond_lidar``
    was never supervised and is not a function of the noisy LiDAR latent. Guiding the LiDAR stream
    with it would extrapolate away from an arbitrary field, so **the guidance is applied to the RGB
    stream only** and the LiDAR stream takes ``v_cond`` verbatim (effective LiDAR guidance = 1.0).
    Consequently the flag is meaningless in ``lidar_from_rgb`` (LiDAR is the only generated stream)
    and rejected there.

    ``cfg_no_first_frame`` guides the i2v ANCHOR instead of a modality. On the ``[uncond ; cond]``
    batch the cond half keeps the trained i2v setup (the first ``num_cond_latent_frames`` RGB latent
    frames clean and at timestep 0), while on the uncond half those same tokens are put back on the
    noisy trajectory: value ``(1 - s) * x0 + s * eps`` with the SAME per-clip ``rgb_noise`` that seeded
    the run, and timestep ``s`` instead of 0. That is bit-for-bit the trainer's regime when
    ``first_frame_conditioning_p`` does not fire (``JointRgbLidarTrainingStrategy.prepare_batch``:
    ``s_rgb = where(ff_token, 0, s_rgb)`` then ``noisy_rgb = (1-s) x0 + s eps``), so ``v_uncond`` stays
    in distribution for any run trained with ``first_frame_conditioning_p < 1`` (0.5 for the
    ``..._pai_ncore_mix_*`` family). ``v_uncond`` = negative prompt + NO first frame, ``v_cond`` =
    caption + the anchor, so guidance amplifies text AND the anchor. Both streams are guided (unlike
    ``cfg_lidar_null``, the uncond velocity here IS supervised: the no-i2v regime contributes to both
    ``loss_rgb`` and ``loss_lidar``). Rejected in ``lidar_from_rgb``, where the whole RGB stream is the
    conditioning and ``rgb_frozen`` is not the i2v prefix. Orthogonal to the two flags above.

    """
    Tr, Hr, Wr = rgb_grid
    Tl, Hl, Wl = lidar_grid
    B = prompt_embeds.shape[0]
    n_cams = int(num_cameras)
    rgb_only = getattr(transformer, "_dual_rgb_only", False)
    assert n_cams >= 1, f"num_cameras must be >= 1 (got {n_cams})"
    L_cam = Tr * Hr * Wr
    n_cams_l, f_l = int(num_cameras_lidar), int(lidar_other_views_downsample)
    L_rgb = n_cams * L_cam
    L_lidar = Tl * Hl * Wl + (n_cams_l - 1) * Tl * (Hl // f_l) * (Wl // f_l)
    assert rgb_lat is None or rgb_lat.shape[1] == L_rgb, (
        f"rgb_lat has {None if rgb_lat is None else rgb_lat.shape[1]} tokens != n_cams*T*H*W = "
        f"{n_cams}*{Tr}*{Hr}*{Wr} = {L_rgb} — is rgb_grid the PER-CAMERA grid?")
    assert 1 <= num_cond_latent_frames <= Tr, (
        f"num_cond_latent_frames={num_cond_latent_frames} out of range [1, {Tr}] (latent frames)")
    if num_cond_latent_frames > 1:
        print(f"[cond] OOD: conditioning on the first {num_cond_latent_frames} LATENT frames "
              f"(ff_end={num_cond_latent_frames * Hr * Wr}/{L_cam} tokens per camera); "
              f"model was trained with 1 (i2v).")
    ff_end = num_cond_latent_frames * Hr * Wr
    lidar_ff_end = num_cond_lidar_latent_frames * Hl * Wl
    if num_cond_lidar_latent_frames > 0:
        assert mode == "joint", "LiDAR i2v seeding (rollout) is only defined in joint mode"
    if noise_schedule != "sync":
        assert mode == "joint", (
            f"noise_schedule={noise_schedule!r} (async RGB/LiDAR timesteps) is only defined in joint "
            f"mode; the other modes freeze one modality so a per-branch lead is a no-op or ill-posed")

    rgb_frozen, lidar_frozen, clean_rgb, clean_lidar = _frozen_masks(
        mode, rgb_lat, lidar_lat, B, L_rgb, L_lidar, ff_end, device, dtype,
        lidar_ff_end=lidar_ff_end, n_cams=n_cams, l_cam=L_cam,
    )

    # Noise: callers may pass a pre-built per-clip-seeded noise (so a batched run is INVARIANT to
    # batch_size and bit-identical to the per-clip path); else draw it here (back-compat).
    if rgb_noise is None:
        rgb_noise = torch.randn(B, L_rgb, RGB_CH, generator=generator, device=device, dtype=dtype)
    if lidar_noise is None:
        lidar_noise = torch.randn(B, L_lidar, RGB_CH, generator=generator, device=device, dtype=dtype)
    # Bind the moved tensors: `cfg_no_first_frame` re-noises the i2v prefix from the SAME eps at
    # every step, so the noise must stay reachable (and on-device) after the initial draw.
    rgb_noise = rgb_noise.to(device, dtype)
    lidar_noise = lidar_noise.to(device, dtype)
    rgb = torch.where(rgb_frozen[..., None], clean_rgb, rgb_noise)
    lidar = torch.where(lidar_frozen[..., None], clean_lidar, lidar_noise)

    sigmas = linear_quadratic_schedule(num_steps)
    # ONE scheduler only holds the master sigma grid; both branches step MANUALLY (Euler) with their
    # own per-branch sigma sequences (see _branch_sigma_schedules). The manual update reduces to the
    # old FlowMatchEuler per-token step bit-for-bit when the two branches share the master (sync).
    timesteps, _ = retrieve_timesteps(scheduler, num_steps, device, timesteps=sigmas * 1000)
    master = scheduler.sigmas.to(device=device, dtype=torch.float32)  # (N+1,), descending, ends at 0
    # Guard: the scheduler must act as shift=1 on this grid, else `master` != the provided timesteps
    # and the log-SNR reparametrisation is off (LTX default shift=1).
    assert torch.allclose(master[:-1], timesteps.to(master) / 1000.0, atol=1e-5), (
        "scheduler shift != identity: master sigma grid diverges from the linear_quadratic timesteps")
    N = num_steps
    sig_rgb, sig_lidar, k_star = _branch_sigma_schedules(master, noise_schedule, delta_lambda, anneal_u)

    rope_rgb = get_rope_scale_factors(fps)
    rope_lidar = get_rope_scale_factors(fps)
    do_cfg = guidance_scale is not None and guidance_scale > 1.0

    # Per-clip conditioning is loop-invariant: build the CFG duplicates ONCE, not per step.
    # Besides saving the copies, this keeps the ray tensors' IDENTITY stable across the
    # denoising loop, which is what lets the transformer cache the RRE / ray-RoPE tables built
    # from them (src.ray_encoding.cached_geom_fns keys on the ray tensor + holds it alive, so a
    # per-step `torch.cat` would allocate a fresh tensor and miss every time).
    # neg_* are encoded once (batch 1); broadcast to B so the CFG concat is 2B (matching the 2B
    # latents), not 1+B — else at batch_size>1 the text batch != latent batch => the text
    # cross-attn reshape fails (works at B=1 only by the 1+1==2 coincidence).
    if cfg_drop_cross_attn and not do_cfg:
        raise ValueError(
            "cfg_drop_cross_attn needs CFG enabled (guidance_scale > 1): it only gates the UNCOND "
            "half of the [uncond ; cond] batch, which does not exist without CFG."
        )
    if cfg_lidar_null:
        if cfg_drop_cross_attn:
            raise ValueError(
                "cfg_lidar_null and cfg_drop_cross_attn both drive lidar_drop_mask but under opposite "
                "semantics (null_token vs cross_attn_identity) — pick one."
            )
        if not do_cfg:
            raise ValueError(
                "cfg_lidar_null needs CFG enabled (guidance_scale > 1): it only gates the UNCOND "
                "half of the [uncond ; cond] batch, which does not exist without CFG."
            )
        if mode == "lidar_from_rgb":
            raise ValueError(
                "cfg_lidar_null is undefined in lidar_from_rgb: LiDAR is the ONLY generated stream "
                "there, and its uncond velocity (LiDAR input nulled, never supervised) cannot guide "
                "it — the mode would silently degrade to guidance_scale=1. Use joint or rgb_from_lidar."
            )
    if cfg_no_first_frame:
        if not do_cfg:
            raise ValueError(
                "cfg_no_first_frame needs CFG enabled (guidance_scale > 1): it only gates the UNCOND "
                "half of the [uncond ; cond] batch, which does not exist without CFG."
            )
        if mode == "lidar_from_rgb":
            raise ValueError(
                "cfg_no_first_frame is undefined in lidar_from_rgb: there the WHOLE RGB stream is the "
                "clean conditioning (rgb_frozen is all True, not the i2v prefix), so dropping it on the "
                "uncond half would strip every RGB token, not a first-frame anchor. Use joint or "
                "rgb_from_lidar."
            )
    if do_cfg:
        cfg_ehs = torch.cat([neg_embeds.expand(B, -1, -1), prompt_embeds], 0)
        cfg_eam = torch.cat([neg_mask.expand(B, -1), prompt_mask], 0)
        cfg_rr = torch.cat([rays_rgb, rays_rgb], 0)
        cfg_rl = torch.cat([rays_lidar, rays_lidar], 0)
        cfg_rx = torch.cat([raxel_ctx, raxel_ctx], 0) if raxel_ctx is not None else None
        cfg_rb = torch.cat([rabeam_ctx, rabeam_ctx], 0) if rabeam_ctx is not None else None
        # Joint uncond: True on the uncond half only. Under modality_drop_mode='cross_attn_identity'
        # (cfg_drop_cross_attn) the RGB branch's cross-attn towards LiDAR is the identity there; under
        # the default 'null_token' (cfg_lidar_null) the LiDAR input latent becomes the learned
        # lidar_null there. Untouched on the cond half either way. Loop-invariant, so build it once
        # like the rest of the CFG duplicates.
        cfg_ldm = (
            torch.cat([torch.ones(B, dtype=torch.bool, device=device),
                       torch.zeros(B, dtype=torch.bool, device=device)], 0)
            if (cfg_drop_cross_attn or cfg_lidar_null) else None
        )

    # (B, L) float multiplier: 1.0 on live tokens, 0.0 on frozen ones. `keep * (s*1000)` is
    # exactly `full((B,L), s*1000).masked_fill(frozen, 0.0)` — 1.0*x == x and 0.0*x == 0.0 for
    # the finite s*1000 in [0, 1000] — but with ONE allocation + one kernel instead of two, and
    # the masks are loop-invariant across the 50 denoising steps. Keyed on the mask object's id
    # (holding a strong ref) so the cascade's leg-2 rebinding of `lidar_frozen` gets a new entry.
    _keep_cache: dict[int, tuple] = {}

    def _keep(frozen):
        hit = _keep_cache.get(id(frozen))
        if hit is None:
            hit = (frozen, (~frozen).to(torch.float32))
            _keep_cache[id(frozen)] = hit
        return hit[1]

    def _euler_step(rgb, lidar, s_r, s_r_next, s_l, s_l_next, do_rgb=True, do_lidar=True):
        """One dual forward + per-branch flow-matching Euler update at scalar sigmas (s_r, s_l).

        Frozen tokens carry timestep 0 (masked) and are pinned back to their clean value; a branch
        with do_*=False is left untouched (used by the cascade legs and the annealed LiDAR tail).
        Matches the old sched.step sign: x <- x + (s_next - s_cur) * v (model passes v, we add).
        """
        s_rgb = _keep(rgb_frozen) * (float(s_r) * 1000.0)
        s_lidar = _keep(lidar_frozen) * (float(s_l) * 1000.0)
        if do_cfg:
            # step-varying: the latents and the two timestep grids. Everything else is the
            # loop-invariant conditioning duplicated once above.
            hl = torch.cat([lidar, lidar], 0)
            sl = torch.cat([s_lidar, s_lidar], 0)
            if cfg_no_first_frame:
                # Uncond half = the trainer's "first_frame_conditioning did not fire" regime: the
                # anchor tokens rejoin the noisy trajectory at THIS branch's sigma, from the same eps
                # that seeded the clip, and carry the real timestep instead of the frozen 0.
                rgb_u = torch.where(
                    rgb_frozen[..., None],
                    (1.0 - float(s_r)) * clean_rgb + float(s_r) * rgb_noise,
                    rgb,
                )
                hr = torch.cat([rgb_u, rgb], 0)
                sr = torch.cat([torch.full_like(s_rgb, float(s_r) * 1000.0), s_rgb], 0)
            else:
                hr = torch.cat([rgb, rgb], 0)
                sr = torch.cat([s_rgb, s_rgb], 0)
            ehs, eam = cfg_ehs, cfg_eam
            rr, rl, rx, rb = cfg_rr, cfg_rl, cfg_rx, cfg_rb
        else:
            hr, hl, ehs, eam, sr, sl, rr, rl, rx = (
                rgb, lidar, prompt_embeds, prompt_mask, s_rgb, s_lidar, rays_rgb, rays_lidar, raxel_ctx
            )
            rb = rabeam_ctx

        attention_kwargs = {}
        # The drop mask is passed ONLY when the joint-uncond CFG is on, so every other run's forward
        # call stays byte-identical to before (the forward ignores the drop mode when the masks are None).
        if do_cfg and cfg_ldm is not None:
            attention_kwargs = {**attention_kwargs, "lidar_drop_mask": cfg_ldm}
        # num_cameras is passed ONLY for the ring (dual-branch): the single-branch forward has no
        # such parameter, so every 1-camera call — dual or single — stays byte-identical to before.
        if n_cams > 1:
            attention_kwargs = {**attention_kwargs, "num_cameras": n_cams}
        if n_cams_l > 1:
            attention_kwargs = {**attention_kwargs, "num_cameras_lidar": n_cams_l}
        v_rgb, v_lidar = transformer(
            hidden_states_rgb=hr, hidden_states_lidar=hl,
            encoder_hidden_states=ehs, encoder_attention_mask=eam,
            timestep_rgb=sr, timestep_lidar=sl,
            rays_rgb=rr, rays_lidar=rl, raxel_context=rx, rabeam_context=rb,
            num_frames=Tr, height=Hr, width=Wr,
            lidar_num_frames=Tl, lidar_height=Hl, lidar_width=Wl,
            rope_interpolation_scale=rope_rgb, lidar_rope_interpolation_scale=rope_lidar,
            return_dict=False, **attention_kwargs,
        )
        if do_cfg:
            vu_r, vc_r = v_rgb.chunk(2)
            vu_l, vc_l = v_lidar.chunk(2)
            v_rgb = vu_r + guidance_scale * (vc_r - vu_r)
            # cfg_lidar_null: the uncond half fed the LiDAR branch its learned null latent, and
            # training never supervised that output (dropped samples are excluded from loss_lidar)
            # -> vu_l is an arbitrary, state-independent field. Guide RGB only; the LiDAR stream
            # takes the conditional velocity verbatim (effective LiDAR guidance = 1.0).
            if not rgb_only:
                v_lidar = vc_l if cfg_lidar_null else vu_l + guidance_scale * (vc_l - vu_l)

        if do_rgb:
            rgb_d = rgb.float() + (float(s_r_next) - float(s_r)) * v_rgb.float()
            rgb = torch.where(rgb_frozen[..., None], clean_rgb, rgb_d)
        if do_lidar and not rgb_only:
            lidar_d = lidar.float() + (float(s_l_next) - float(s_l)) * v_lidar.float()
            lidar = torch.where(lidar_frozen[..., None], clean_lidar, lidar_d)
        return rgb, lidar

    if noise_schedule == "cascade":
        # ── Cascade LiDAR-first (full 2N). Leg 1: denoise LiDAR on the master grid while the RGB
        # non-anchor tokens stay at pure noise (t_rgb=1); the i2v frame-0 anchor stays clean (rgb_frozen).
        for k in range(N):
            rgb, lidar = _euler_step(rgb, lidar, 1.0, 1.0, float(master[k]), float(master[k + 1]),
                                     do_rgb=False, do_lidar=True)
        # LiDAR is now clean -> freeze it for leg 2 (the trained rgb_from_lidar regime).
        lidar_frozen = torch.ones(B, L_lidar, dtype=torch.bool, device=device)
        clean_lidar = lidar
        # Leg 2: reset RGB to the SAME per-clip noise (paired with the other modes), anchor kept clean;
        # denoise RGB on the master grid conditioned on the clean, frozen LiDAR.
        rgb = torch.where(rgb_frozen[..., None], clean_rgb, rgb_noise.to(device, dtype))
        for k in range(N):
            rgb, lidar = _euler_step(rgb, lidar, float(master[k]), float(master[k + 1]), 0.0, 0.0,
                                     do_rgb=True, do_lidar=False)
        return rgb, lidar

    # ── Single-loop schedules: sync / lidar_lead / rgb_lead / annealed ──
    for k in range(N):
        if k_star is not None and k == k_star:
            # annealed: LiDAR has reached sigma 0 -> freeze it clean; the tail is the lidar_clean regime.
            lidar_frozen = torch.ones(B, L_lidar, dtype=torch.bool, device=device)
            clean_lidar = lidar
        rgb, lidar = _euler_step(
            rgb, lidar,
            float(sig_rgb[k]), float(sig_rgb[k + 1]),
            float(sig_lidar[k]), float(sig_lidar[k + 1]),
        )
    return rgb, lidar


def _assert_lora_fully_matched(transformer, lora_path):
    """Every LoRA tensor in the checkpoint must have landed on a module of the patched transformer.

    diffusers' ``load_lora_adapter`` does not raise on adapter keys it cannot place — it only *logs*
    them. That is how a 6-camera checkpoint used to "load" into a 1-camera patch: the ~384
    ``inter_cam_attn`` LoRA tensors were dropped with a log line nobody reads, and generation ran a
    model whose inter-camera pass had never been trained. Counting A/B pairs on both sides turns
    that into a hard stop. Purely additive: a matching load leaves the run untouched.
    """
    from safetensors.torch import load_file  # noqa: PLC0415

    p = Path(lora_path)
    if p.is_dir():
        cands = sorted(p.glob("*.safetensors"))
        if not cands:
            print(f"[lora-gate] no .safetensors under {p} — skipping the coverage check.")
            return
        p = cands[0]
    if p.suffix != ".safetensors":
        print(f"[lora-gate] {p.name} is not a safetensors file — skipping the coverage check.")
        return
    n_file = sum(1 for k in load_file(str(p)) if ".lora_A." in k or ".lora_B." in k)
    n_model = sum(1 for n, _ in transformer.named_parameters() if ".lora_A." in n or ".lora_B." in n)
    if n_model < n_file:
        raise SystemExit(
            f"LoRA coverage: the checkpoint holds {n_file} lora_A/lora_B tensors but only {n_model} "
            f"landed on the transformer -> {n_file - n_model} were SILENTLY DROPPED by diffusers.\n"
            "Almost always a patch/checkpoint mismatch: a multi-camera run loaded without "
            "--num_cameras (the inter_cam_attn adapters have nowhere to go), or the wrong "
            "target_modules / rank. Generation would run a partially un-adapted model.")
    print(f"[lora-gate] {n_file} checkpoint LoRA tensors, {n_model} on the model — all matched.")


def build_pipeline(args, device, dtype):
    from ltxv_trainer.model_loader import load_ltxv_components

    print(f"Loading components ({args.model_source}) in {args.dtype}...")
    comps = load_ltxv_components(model_source=args.model_source, transformer_dtype=dtype, vae_dtype=dtype)

    # Derive the ada-conditioning streams from the CHECKPOINT itself (not a run-name string): the
    # rabeam-only run has no proj_raxel_ada, so we must patch with exactly the modules it carries
    # (raxel and/or rabeam) before load_dual_branch_modules. --no_raxel can still force raxel off.
    flags = dual_modules_injection_flags(args.dual_modules_path)
    inject_raxel = flags["raxel"] and not args.no_raxel
    inject_rabeam = flags["rabeam"]
    # QK-norm / ReZero gate are self-describing (extra tensors in each inter_cross_attn): the strict
    # load requires the module be rebuilt with exactly the flags the checkpoint carries.
    qk_norm = flags.get("qk_norm", False)
    cross_attn_gate = flags.get("gate", False)
    if flags.get("lg_rope"):
        raise ValueError("This checkpoint is incompatible with the released JoLI architecture.")
    inter_cam_ckpt = flags.get("inter_cam", False)
    n_cams = int(getattr(args, "num_cameras", 1) or 1)
    # The DEPTH ring (..._joint_rgb_depth_ring6): the 2nd branch carries six views. Generation for
    # it is not wired yet (loading the six views' rays, the per-view depth decode through the
    # dedicated depth VAE, the (cam, t, h, w) token contract on the 2nd branch). Refuse up front rather
    # than let load_dual_branch_modules fail after the whole pipeline is built — and never let such
    # a checkpoint run as a 1-view model.
    # The DEPTH ring's structure is recorded in the checkpoint (number of views, ring neighbours,
    # front-local cross-attn, side-view downsample): patch with exactly that. Depth is generated but
    # NOT decoded (--no_lidar_output, checked in main): its per-view decode is not wired.
    # The RGB ring's own structure is recorded the same way: number of views, how far along the ring
    # the inter-camera attention reaches, whether the inter-modal cross-attn is restricted to each
    # camera's azimuth sector, and the camera ORDER. None of those are weights, so patching with
    # anything else would silently read a different set of tokens than training did.
    ring_r = dual_modules_rgb_ring_meta(args.dual_modules_path) if inter_cam_ckpt else None
    nb_r, sector_r, cams_ckpt = (None, False, None)
    cams_arg = tuple(c.strip() for c in str(args.cameras).split(",") if c.strip())
    if ring_r is not None:
        n_ck, nb_r, sector_r, cams_ckpt = ring_r
        if n_ck != n_cams:
            raise SystemExit(
                f"{args.dual_modules_path} was trained on {n_ck} cameras but --num_cameras={n_cams}.")
        if cams_ckpt is not None and cams_arg != cams_ckpt:
            raise SystemExit(
                f"--cameras {list(cams_arg)} != the run's camera order {list(cams_ckpt)}. That "
                "order indexes the ring's neighbours and the azimuth-sector table: a different one "
                "pairs each camera with the wrong part of the world, silently.")
        print(f"[auto] RGB-RING checkpoint: {n_ck} views, inter-camera neighbours="
              f"{'all' if nb_r is None else nb_r}, camera-sector cross-attn={sector_r}, "
              f"cameras={list(cams_ckpt) if cams_ckpt else 'not recorded (pre-2026-09-18 run)'}")
    ring_l = dual_modules_lidar_ring_meta(args.dual_modules_path) if flags.get("inter_cam_lidar", False) else None
    n_cams_l, nb_l, front_local_l, down_l = ring_l if ring_l is not None else (1, None, False, 1)
    if ring_l is not None:
        if n_cams > 1:
            raise SystemExit("an RGB ring (--num_cameras > 1) with a depth ring is not a trained configuration.")
        print(f"[auto] DEPTH-RING checkpoint: {n_cams_l} depth views, inter-camera neighbours="
              f"{'all' if nb_l is None else nb_l}, front-local cross-attn={front_local_l}, "
              f"side-view downsample={down_l}")
    if inter_cam_ckpt and n_cams < 2:
        raise SystemExit(
            f"{args.dual_modules_path} is a MULTI-CAMERA (ring) checkpoint — it carries the "
            "per-block inter_cam_gate of the inter-camera self-attention — but --num_cameras="
            f"{n_cams}. Patching with one camera would drop the whole inter-camera pass AND every "
            "LoRA tensor trained on it, and still produce a plausible CAM_FRONT video.\n"
            "Pass --num_cameras 6 --cameras front,left,backleft,back,backright,right (the run's "
            "data.cameras order) and point the four RGB dirs at the nuscenes_clips_ring precompute.")
    if n_cams > 1 and not inter_cam_ckpt:
        raise SystemExit(
            f"--num_cameras={n_cams} but {args.dual_modules_path} has NO inter_cam_gate: it is a "
            "1-camera dual checkpoint. The inter-camera self-attn would be freshly warm-started "
            "from attn1 with an untrained (zero) gate — a no-op pass on 6x the tokens, not the "
            "ring model. Drop --num_cameras.")
    print(f"Dual-modules checkpoint carries: raxel={flags['raxel']}, rabeam={flags['rabeam']}, "
          f"qk_norm={qk_norm}, cross_attn_gate={cross_attn_gate}, "
          f"inter_cam={inter_cam_ckpt} "
          f"-> inject_raxel={inject_raxel}, inject_rabeam={inject_rabeam}, num_cameras={n_cams}")
    if inject_rabeam and not args.rabeam_latents_dir:
        raise SystemExit(
            "the dual-modules checkpoint was trained with rabeam (LiDAR-branch conditioning) but "
            "--rabeam_latents_dir was not given. Pass the rabeam latents dir (e.g. rabeam_latents_vae_v2)."
        )
    if args.rabeam_latents_dir and not inject_rabeam:
        print("WARNING: --rabeam_latents_dir given but the checkpoint has no rabeam modules -> ignored.")
    patch_transformer_for_dual_branch(
        comps.transformer, rre_geom_dim=args.rre_geom_dim,
        inject_raxel=inject_raxel, raxel_dim=args.raxel_dim, raxel_shared_dim=args.raxel_shared_dim,
        inject_rabeam=inject_rabeam, rabeam_dim=args.raxel_dim, rabeam_shared_dim=args.raxel_shared_dim,
        cross_attn_rope=args.cross_attn_rope,
        cross_attn_ray_rope=args.cross_attn_ray_rope,
        ray_rope_theta_dir=args.ray_rope_theta_dir,
        drop_rgb_cross_attn=args.drop_rgb_cross_attn,
        modality_drop_mode="cross_attn_identity" if args.cfg_drop_cross_attn else "null_token",
        qk_norm=qk_norm,
        cross_attn_gate=cross_attn_gate,
        num_cameras=n_cams,
        inter_cam_rre_geom_dim=args.inter_cam_rre_geom_dim,
        rgb_inter_cam_neighbors=nb_r,
        rgb_inter_cam_time_radius=dual_modules_rgb_time_radius(args.dual_modules_path),
        camera_sector_cross_attn=sector_r,
        cameras=cams_arg if n_cams > 1 else None,
        lidar_latent_width=args.lidar_latent_width,
        num_cameras_lidar=n_cams_l,
        lidar_inter_cam_neighbors=nb_l,
        lidar_cross_attn_front_local_time=front_local_l,
        lidar_other_views_downsample=down_l,
    )
    if args.drop_rgb_cross_attn:
        print("DROP_RGB_CROSS_ATTN: RGB-branch inter-modal cross-attn = identity (RGB does NOT read "
              "LiDAR); LiDAR branch still reads RGB. LOAD-BEARING — must match training.")
    if args.cfg_drop_cross_attn:
        print("CFG_DROP_CROSS_ATTN: joint unconditional CFG — on the [uncond ; cond] batch the RGB "
              "branch's cross-attn towards LiDAR is the identity on the UNCOND half only "
              "(modality_drop_mode='cross_attn_identity'). Meant for runs trained with "
              "conditioning.cfg_uncond_p; pair it with the training null caption "
              "(--negative_prompt '' for cfg_uncond_prompt: '').")
    comps.transformer._gen_inject_rabeam = inject_rabeam
    # RGB-only ablation: the RGB->LiDAR inter-modal cross-attn is the identity and the LiDAR branch is
    # skipped (RGB fully decoupled). The LiDAR-branch weights are still loaded but never executed.
    comps.transformer._dual_rgb_only = getattr(args, "rgb_only", False)
    if comps.transformer._dual_rgb_only:
        print("RGB-ONLY: inter-modal RGB->LiDAR cross-attn = identity, LiDAR branch skipped.")
    comps.transformer.to(device=device, dtype=dtype)
    pipe = LTXConditionPipeline(
        scheduler=comps.scheduler, vae=comps.vae,
        text_encoder=comps.text_encoder, tokenizer=comps.tokenizer, transformer=comps.transformer,
    )
    pipe.to(device)
    if args.lora_path:
        print(f"Loading LoRA: {args.lora_path}")
        # Split the path into (directory, file name) instead of handing the whole path over.
        # diffusers only guesses the file name when it is not told one, and its guesser
        # (_best_guess_weight_name) raises "When using the offline mode, you must specify a
        # `weight_name`" the moment HF_HUB_OFFLINE is set -- BEFORE the branch that would have
        # recognised a plain local file and returned. So on an air-gapped compute node (Karolina,
        # where HF_HUB_OFFLINE=1 is mandatory) passing an absolute .safetensors path was refused.
        # Naming the file skips the guesser entirely and resolves to the same file either way.
        _lora = Path(args.lora_path)
        pipe.load_lora_weights(str(_lora.parent), weight_name=_lora.name)
        _assert_lora_fully_matched(pipe.transformer, args.lora_path)
    print(f"Loading dual-branch modules: {args.dual_modules_path}")
    load_dual_branch_modules(pipe.transformer, args.dual_modules_path)
    # Inference ablation only: validate/load the trained architecture before overriding it.
    radius_override = getattr(args, "rgb_inter_cam_time_radius", None)
    if radius_override is not None:
        trained_radius = pipe.transformer._dual_rgb_inter_cam_time_radius
        pipe.transformer._dual_rgb_inter_cam_time_radius = radius_override
        print(f"[intercam inference override] latent-time radius {trained_radius} -> "
              f"{radius_override}; camera neighbours and temporal RRE unchanged.")
    if getattr(args, "cfg_lidar_null", False):
        # lidar_null IS the unconditional signal here -> a checkpoint trained without lidar_drop_p
        # kept it at its zero init, and v_uncond would be an out-of-distribution "all-zero LiDAR
        # latent" rather than the model's learnt "LiDAR absent" state. Print the norm so the log
        # alone settles it (the baseline vae_v2 30k ckpt: ||lidar_null|| ~ 0.055, non-zero = trained).
        _ln = pipe.transformer.lidar_null.detach().float()
        print(f"[cfg_lidar_null] ||lidar_null|| = {_ln.norm().item():.5f} "
              f"(absmax {_ln.abs().max().item():.5f}, {_ln.numel()} ch)")
        if _ln.norm().item() == 0.0:
            raise SystemExit(
                "--cfg_lidar_null but lidar_null is EXACTLY zero -> this checkpoint never trained it "
                "(conditioning.lidar_drop_p = 0, or modality_drop_mode='cross_attn_identity' which "
                "leaves it frozen). The uncond pass would be out of distribution.")
    pipe.transformer.to(device=device, dtype=dtype)
    # Tie the LiDAR branch's frozen base to the RGB branch -> one ~2B base copy instead of two
    # (~3.8 GB saved). Must be the LAST step: after the final .to(device, dtype) above. Outputs are
    # bit-identical (pure aliasing of read-only frozen weights). Pairs with vae.enable_tiling() for
    # the dual-branch inference OOM (see errors.md).
    if not args.no_tie_frozen_base:
        freed = tie_lidar_branch_frozen_base(pipe.transformer)
        print(f"Tied LiDAR-branch frozen base to RGB: freed ~{freed / 1e9:.2f} GB of weights.")
        # Same deal for the ring's inter-camera attention: its base is a frozen warm-start copy of
        # each block's attn1 (only the LoRA deltas + the gate were trained), so aliasing it is
        # bit-identical and frees ~0.88 GB at 2B. No-op when the model is not multi-camera. Must
        # come after the final .to(device, dtype), like the LiDAR tie above.
        freed_cam = tie_inter_cam_frozen_base(pipe.transformer)
        if freed_cam:
            print(f"Tied inter-camera frozen base to attn1: freed ~{freed_cam / 1e9:.2f} GB.")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def encode_negative_prompt(tokenizer, text_encoder, negative_prompt, device, dtype, max_len=256):
    with torch.no_grad():
        inp = tokenizer(negative_prompt, padding="max_length", max_length=max_len, truncation=True,
                        add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        out = text_encoder(inp.input_ids.to(device), attention_mask=inp.attention_mask.to(device))
        return out.last_hidden_state.detach().to(dtype), inp.attention_mask.to(device).bool().detach()


def _load_pt(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--lora_path", type=str, default=None)
    p.add_argument("--dual_modules_path", type=str, required=True)
    p.add_argument("--rre_geom_dim", type=int, default=None)
    p.add_argument("--rgb_inter_cam_time_radius", type=int, default=None,
                   help="Inference-only RGB ring temporal radius override after checkpoint loading. "
                        "Default: trained radius. Use 7 to cover all 8 latent times of a 57-frame clip.")
    p.add_argument("--num_cameras", type=int, default=1,
                   help="6-CAMERA RING (..._ring6 runs): generate this many views jointly. The RGB "
                        "sources (--latents_dir / --ray_geom_rgb_dir / --raxel_latents_dir / "
                        "--conditions_dir) must then be the nuscenes_clips_ring precompute, whose "
                        "files are camera-suffixed (<stem>_<cam>.pt). Must match the checkpoint's "
                        "inter_cam flag (checked both ways) and the run's model.num_cameras.")
    p.add_argument("--cameras", type=str, default="front,left,backleft,back,backright,right",
                   help="Comma-separated camera order for --num_cameras > 1 (and the depth views' order of a "
                        "DEPTH-ring checkpoint, checked against its ray files). LOAD-BEARING: it fixes "
                        "the (cam, t, h, w) token order the inter-camera attention was trained on, "
                        "so it MUST equal the run config's data.cameras. The default is the ring "
                        "order used by every ..._ring6 run.")
    p.add_argument("--lidar_latent_width", type=int, default=32,
                   help="Width (azimuth columns) of the LiDAR latent grid, needed to rebuild the "
                        "camera azimuth-sector table of a ring trained with camera_sector_cross_attn: "
                        "32 for the v2 range-image latents (8x8x32). Must equal the run's "
                        "model.lidar_latent_width; the forward asserts it against the real batch.")
    p.add_argument("--inter_cam_rre_geom_dim", type=int, default=None,
                   help="Geometry channels of the inter-CAMERA RRE. None = the training default "
                        "(head_dim//2), which is what every ring run used — only set it if the run "
                        "config overrode model.inter_cam_rre_geom_dim.")
    p.add_argument("--cross_attn_rope", action="store_true",
                   help="model trained with native LTX 3D RoPE in the inter-modal cross-attn instead "
                        "of UCPE RRE (RRE ablation); ray geometry is still loaded but unused")
    p.add_argument("--cross_attn_ray_rope", action="store_true",
                   help="model trained with Plan-A ray-direction RoPE (m=4) in the inter-modal "
                        "cross-attn instead of UCPE RRE; uses ray directions + latent frame index "
                        "(mutually exclusive with --cross_attn_rope)")
    p.add_argument("--ray_rope_theta_dir", type=float, default=10000.0,
                   help="direction-axis RoPE bank base for --cross_attn_ray_rope (default 10000 = the "
                        "LTX time bank)")
    p.add_argument("--drop_rgb_cross_attn", action="store_true",
                   help="model trained with the RGB-branch inter-modal cross-attn DROPPED (identity): "
                        "RGB does not read LiDAR, LiDAR still reads RGB. LOAD-BEARING (same weights "
                        "either way -> silent mismatch if omitted). Distinct from --rgb_only (which also "
                        "skips the whole LiDAR branch).")
    p.add_argument("--cfg_drop_cross_attn", action=argparse.BooleanOptionalAction, default=None,
                   help="JOINT unconditional CFG, for runs trained with conditioning.cfg_uncond_p: on the "
                        "[uncond ; cond] CFG batch, the RGB branch's inter-modal cross-attn towards LiDAR "
                        "becomes the identity on the UNCOND HALF ONLY (lidar_drop_mask=[True]*B+[False]*B "
                        "with modality_drop_mode='cross_attn_identity'). v_cond keeps cross-attn + caption, "
                        "v_uncond has neither -> guidance amplifies text AND the LiDAR->RGB conditioning. "
                        "Pass the training null caption too: --negative_prompt '' when the run's "
                        "cfg_uncond_prompt is ''. Needs --guidance_scale > 1; dual or single branch (on "
                        "the single branch the cut is the RGB->LiDAR direction of the shared cross-attn); "
                        "mutually exclusive with --drop_rgb_cross_attn / --rgb_only (which cut the "
                        "cross-attn on BOTH halves, leaving text-only guidance).")
    p.add_argument("--cfg_lidar_null", action="store_true",
                   help="INTER-MODAL CFG via the LEARNED LiDAR NULL TOKEN, for runs trained with the "
                        "default modality_drop_mode='null_token' + conditioning.lidar_drop_p > 0 (e.g. the "
                        "baseline ..._vae_v2 run, lidar_drop_p=0.1) — no dedicated cfg_uncond_p run needed. "
                        "On the [uncond ; cond] batch the UNCOND HALF gets lidar_drop_mask=True, so its "
                        "LiDAR input latent is replaced by the learned `lidar_null`: v_uncond = negative "
                        "prompt + NO LiDAR, v_cond = caption + the real LiDAR latent -> guidance amplifies "
                        "text AND the LiDAR conditioning at once. The RGB stream ONLY is guided (the uncond "
                        "LiDAR velocity was never supervised — dropped samples are excluded from "
                        "loss_lidar), so the LiDAR stream runs at effective guidance 1.0. Needs "
                        "--guidance_scale > 1; modes joint / rgb_from_lidar; mutually exclusive with "
                        "--cfg_drop_cross_attn / --drop_rgb_cross_attn / --rgb_only.")
    p.add_argument("--cfg_no_first_frame", action=argparse.BooleanOptionalAction, default=None,
                   help="CFG ON THE i2v ANCHOR: on the [uncond ; cond] batch the UNCOND HALF does not "
                        "get the frozen first RGB latent frame — those tokens are put back on the noisy "
                        "trajectory there ((1-s)*x0 + s*eps with the run's own noise, timestep s instead "
                        "of 0), which is exactly the training regime where first_frame_conditioning_p "
                        "does not fire. v_uncond = negative prompt + NO first frame, v_cond = caption + "
                        "the anchor -> guidance amplifies the text AND the first frame. Both streams are "
                        "guided (the uncond velocity IS supervised here, unlike --cfg_lidar_null). "
                        "REQUIRES a run trained with conditioning.first_frame_conditioning_p < 1 "
                        "(0.5 in the ..._pai_ncore_mix_* family) — at 1.0 the uncond pass is out of "
                        "distribution. Needs --guidance_scale > 1; modes joint / rgb_from_lidar. "
                        "Orthogonal to --cfg_drop_cross_attn / --cfg_lidar_null.")
    p.add_argument("--raxel_dim", type=int, default=128)
    p.add_argument("--raxel_shared_dim", type=int, default=768)
    p.add_argument("--no_raxel", action="store_true", help="model trained without RGB raxel conditioning")
    p.add_argument("--rgb_only", action="store_true",
                   help="RGB-only ablation: replace the inter-modal RGB->LiDAR cross-attn by the identity "
                        "and skip the LiDAR branch entirely (RGB stream fully decoupled). Forces "
                        "--no_lidar_output. Use to measure the LiDAR coupling's contribution to RGB quality.")
    p.add_argument("--no_tie_frozen_base", action="store_true",
                   help="disable tying the LiDAR branch's frozen base to RGB (keeps 2 copies, ~2x base VRAM)")
    p.add_argument("--lidar_vae_dir", type=str, default=None,
                   help="Decode the LiDAR stream with a DEDICATED VAE loaded from this checkpoint vae/ dir "
                        "(the RGB stream keeps the frozen RGB VAE). REQUIRED when the model was trained on "
                        "v2-VAE LiDAR latents (lidar_range_latents_vae_v2) — decoding them with the frozen RGB "
                        "VAE is a latent-space mismatch = broken LiDAR. A v2 circular-conv checkpoint is "
                        "re-patched from its circular_width.json marker. Unset => both streams use pipe.vae.")
    p.add_argument("--latents_dir", type=str, required=True)
    p.add_argument("--lidar_latents_dir", type=str, required=True)
    p.add_argument("--sensor_geometry", choices=["auto", "native", "opendv", "nuscenes"], default="auto",
                   help="Generation-only ray correction for PAI checkpoints; native reproduces historical geometry.")
    p.add_argument("--ray_geom_rgb_dir", type=str, required=True)
    p.add_argument("--ray_geom_lidar_dir", type=str, required=True)
    p.add_argument("--raxel_latents_dir", type=str, default=None)
    p.add_argument("--rabeam_latents_dir", type=str, default=None,
                   help="Dir of per-clip rabeam latents (LiDAR-branch ada conditioning). REQUIRED iff the "
                        "dual-modules checkpoint was trained with rabeam (auto-detected). E.g. rabeam_latents_vae_v2.")
    p.add_argument("--conditions_dir", type=str, required=True)
    p.add_argument("--dataset_json", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--stems", nargs="*", default=None,
                   help="explicit clip stems to generate (e.g. scene-0003_clip000); default = all of "
                        "--dataset_json. Use it for a hand-picked qualitative subset — unlike "
                        "--num_samples (first N) it is not tied to the dataset order.")
    p.add_argument("--stems_file", type=str, default=None,
                   help="Same as --stems but read from a FILE, one stem per line ('#' comments and "
                        "blank lines ignored). Prefer it over --stems for cluster submissions: a "
                        "space-separated list has to survive the shell quoting of `cluster jobs add` "
                        "-> sh -c -> bash word-split -> argparse, and a layer that eats the quotes "
                        "silently truncates the list to its FIRST stem (observed 2026-08-04: a "
                        "job that reported a clean '1/1 ok' on an 8-stem request). A file crosses "
                        "none of those layers. Mutually exclusive with --stems.")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=1.5)
    p.add_argument("--noise_schedule", choices=NOISE_SCHEDULES, default="sync",
                   help="Async RGB/LiDAR inference schedule (joint mode only). Keeps one master grid; "
                        "each branch queries its own grid via a log-SNR offset t_m=sigmoid(logit(tau)-delta_m/2). "
                        "'sync' (default) = the baseline diagonal (delta=0, reproduces the old loop). "
                        "'lidar_lead'/'rgb_lead' = a small sin-tapered lead of one modality (--delta_lambda). "
                        "'annealed' = near-diagonal then drive t_lidar->0 at --anneal_u and freeze it (lidar_clean "
                        "tail). 'cascade' = LiDAR fully denoised first (RGB at pure noise, anchor clean), then RGB "
                        "conditioned on clean LiDAR (NFE=2N; leg-1 is OOD).")
    p.add_argument("--delta_lambda", type=float, default=2.0,
                   help="log-SNR offset magnitude (nats) for lidar_lead/rgb_lead, applied as delta*sin(pi*u).")
    p.add_argument("--anneal_u", type=float, default=0.7,
                   help="annealed transition point u*=k*/N where t_lidar reaches 0 (then RGB-only tail).")
    p.add_argument("--num_conditioning_latent_frames", type=int, default=1,
                   help="How many leading LATENT frames of the RGB stream to freeze as clean i2v "
                        "conditioning. 1 = the single-frame i2v the model was trained with. 2 conditions "
                        "on latent frames 0,1 (= video frames 0..8) — OUT-OF-DISTRIBUTION for a K=1-trained "
                        "model (capability probe). The LiDAR stream is unaffected (fully generated in joint).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise_seed_mode", choices=NOISE_SEED_MODES, default="shared",
                   help="How to seed the per-clip initial FM noise. 'shared' (default, legacy) re-seeds "
                        "every clip with --seed => all clips share ONE noise realisation (batch-invariant "
                        "but no prior diversity; a candidate FVD/cd-FVD bias). 'stem' derives a stable "
                        "per-clip seed = sha1(stem) XOR --seed => each clip gets its OWN noise while staying "
                        "batch-invariant AND paired across model variants (same stem -> same noise everywhere).")
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--fps_out", type=int, default=24)
    p.add_argument("--model_source", type=str, default="LTXV_2B_0.9.6_DEV")
    p.add_argument("--negative_prompt", type=str,
                   default="worst quality, inconsistent motion, blurry, jittery, distorted",
                   help="CFG negative branch. The default is the LTX-style quality negative prompt. Pass "
                        "an EMPTY string ('') for the textbook unconditional branch (T5 on '' = just the "
                        "EOS token), i.e. eps_u = the true null-text prediction instead of a "
                        "'bad-video' prediction. LOAD-BEARING for the metrics: it changes every CFG step, "
                        "so it must write to a DISTINCT output dir (jobs/generate_val_dual.sh "
                        "--empty_negative tags the run _emptyneg).")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--no_psnr_ssim", action="store_true",
                   help="Skip in-pipeline PSNR/SSIM (RGB stream vs GT clip).")
    p.add_argument("--lidar_conditioning_dir", type=Path, default=None,
                   help="Joint mode: freeze only the first LiDAR latent frame from single-scan encodings.")
    p.add_argument("--lidar_output_indices_json", type=Path, default=None,
                   help="JSON mapping each stem to the decoded LiDAR frame index (int) or increasing "
                        "indices (list) to save.")
    p.add_argument("--lidar_frame0_only", action="store_true",
                   help="Generate and decode the full clip, then save only LiDAR frame 0.")
    p.add_argument("--no_rgb_output", action="store_true",
                   help="Keep joint denoising, but skip RGB VAE decode, video export and PSNR/SSIM.")
    p.add_argument("--no_lidar_output", action="store_true",
                   help="In joint mode, skip decoding+saving the LiDAR stream ({stem}_lidar.pt, ~179 MB/clip) "
                        "— the RGB stream is unaffected. Use when only RGB metrics are needed: saves ~226 GB over "
                        "the val set + the per-clip VAE decode time, and removes the dedicated --lidar_vae_dir "
                        "requirement (the LiDAR latents are then read ONCE, only for their grid dims).")
    p.add_argument("--metrics_output_txt", type=str, default=None,
                   help="Where to write the PSNR/SSIM summary block. Default: "
                        "<repo>/metrics/<output_dir.name>_results.txt (shared with the FVD block).")
    p.add_argument("--clips_dir", type=str, default=None,
                   help="Dir holding the GT mp4s named by media_path. Default: dataset_json's dir.")
    p.add_argument("--clip_classes_json", type=str,
                   default=str(REPO_ROOT / "data" / "clip_classes.json"),
                   help="For the turns/other PSNR/SSIM subgroup breakdown.")
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--batch_size", type=int, default=1,
                   help="Number of clips generated per forward (>=1). All val clips share the grid, so "
                        "they stack cleanly; per-clip noise is seeded so the result is INVARIANT to "
                        "batch_size. Raise it to use spare VRAM (decode stays 1-clip-at-a-time). Lower it "
                        "on OOM.")
    args = p.parse_args()
    if args.cfg_no_first_frame is None:
        args.cfg_no_first_frame = args.mode == "joint" and args.guidance_scale > 1
    if args.cfg_drop_cross_attn is None:
        args.cfg_drop_cross_attn = (args.mode == "joint" and args.guidance_scale > 1 and not args.rgb_only
                                    and not args.drop_rgb_cross_attn and not args.cfg_lidar_null)
    if args.rgb_inter_cam_time_radius is not None:
        if args.rgb_inter_cam_time_radius < 0 or args.num_cameras <= 1:
            p.error("--rgb_inter_cam_time_radius requires a dual RGB ring and a nonnegative radius")
    output_indices = None
    if args.lidar_output_indices_json:
        if args.lidar_frame0_only or args.no_lidar_output or args.rgb_only or args.mode == "rgb_from_lidar":
            p.error("Selected LiDAR output needs generated LiDAR and excludes --lidar_frame0_only")
        output_indices = json.loads(args.lidar_output_indices_json.read_text())
        if not isinstance(output_indices, dict):
            p.error("LiDAR output indices must map stems to frame indices")
        # A bare int keeps the historical single-scan format; lists keep several scans per clip.
        output_indices = {k: [v] if type(v) is int else v for k, v in output_indices.items()}
        if any(not isinstance(v, list) or not v or any(type(i) is not int or not 0 <= i < 57 for i in v)
               or v != sorted(set(v)) for v in output_indices.values()):
            p.error("LiDAR output indices must be integers in [0, 56], strictly increasing per stem")
    if args.lidar_conditioning_dir and (args.mode != "joint" or args.rgb_only):
        p.error("First-frame LiDAR conditioning requires coupled joint generation")
    if args.rgb_only:
        args.no_lidar_output = True  # the LiDAR branch is skipped -> nothing to decode/save
    if args.no_rgb_output:
        args.no_psnr_ssim = True
        if args.no_lidar_output or args.mode == "rgb_from_lidar":
            p.error("--no_rgb_output requires a generated LiDAR output")
    if args.lidar_frame0_only and (args.no_lidar_output or args.mode == "rgb_from_lidar"):
        p.error("--lidar_frame0_only requires a generated LiDAR output")
    if args.cfg_drop_cross_attn:
        # The joint uncond gates the cross-attn PER HALF of the CFG batch; the two global cuts would
        # remove it from v_cond as well (guidance would reduce to text-only) -> refuse them rather
        # than mislead. The single branch is fine: build_pipeline patches it in the same
        # cross_attn_identity mode, where lidar_drop_mask cuts the RGB->LiDAR direction of its shared
        # cross-attn instead of nulling the LiDAR latent.
        if args.drop_rgb_cross_attn or args.rgb_only:
            raise SystemExit(
                "--cfg_drop_cross_attn is mutually exclusive with --drop_rgb_cross_attn / --rgb_only: "
                "those cut the RGB->LiDAR cross-attn on BOTH CFG halves, so v_cond would lose the LiDAR "
                "conditioning too and the guidance would be text-only.")
        if args.guidance_scale is None or args.guidance_scale <= 1.0:
            raise SystemExit(
                f"--cfg_drop_cross_attn needs CFG on (--guidance_scale > 1, got {args.guidance_scale}): "
                "it only gates the uncond half of the CFG batch.")
        # The uncond caption must be the one the run saw on its dropped samples: the run's
        # cfg_uncond_prompt ('' by default) when it trained with cfg_uncond_drop_text, and a NORMAL
        # caption when it did not (cfg_uncond_drop_text=false -> keep the usual negative prompt).
        # The script cannot read the training config, so state the rule rather than guess.
        print(f"[cfg_drop_cross_attn] uncond caption = {args.negative_prompt!r}. It MUST match what "
              "the run saw on its dropped samples: cfg_uncond_prompt (''  -> pass --negative_prompt "
              "'') if it trained with cfg_uncond_drop_text, or a real caption (the default negative "
              "prompt) if it trained with cfg_uncond_drop_text: false.")
    if args.cfg_lidar_null:
        # Same per-half gating as --cfg_drop_cross_attn, so the same two global cuts are incompatible:
        # they would null/cut the LiDAR on BOTH halves and leave a text-only guidance direction.
        if args.cfg_drop_cross_attn:
            raise SystemExit(
                "--cfg_lidar_null and --cfg_drop_cross_attn both drive lidar_drop_mask but under "
                "opposite semantics: null_token (the LiDAR latent becomes lidar_null) vs "
                "cross_attn_identity (the latent stays real, the RGB->LiDAR cross-attn is cut). "
                "Pick the one the run was TRAINED with.")
        if args.drop_rgb_cross_attn or args.rgb_only:
            raise SystemExit(
                "--cfg_lidar_null is mutually exclusive with --drop_rgb_cross_attn / --rgb_only: "
                "those already sever the RGB branch from LiDAR on BOTH CFG halves, so v_cond would "
                "have no LiDAR conditioning left to amplify.")
        if args.mode == "lidar_from_rgb":
            raise SystemExit(
                "--cfg_lidar_null is undefined in --mode lidar_from_rgb: LiDAR is the only generated "
                "stream there and its uncond velocity cannot guide it (see generate_dual docstring). "
                "Use --mode joint or rgb_from_lidar.")
        if args.guidance_scale is None or args.guidance_scale <= 1.0:
            raise SystemExit(
                f"--cfg_lidar_null needs CFG on (--guidance_scale > 1, got {args.guidance_scale}): "
                "it only gates the uncond half of the CFG batch.")
        print(f"[cfg_lidar_null] v_uncond = {args.negative_prompt!r} + lidar_null (learned 'LiDAR "
              "absent' latent); v_cond = caption + real LiDAR. Guidance on the RGB stream ONLY "
              "(LiDAR runs at effective guidance 1.0). REQUIRES a run trained with "
              "modality_drop_mode='null_token' AND conditioning.lidar_drop_p > 0 — otherwise "
              "lidar_null is an untrained zero vector and v_uncond is out of distribution.")

    if args.cfg_no_first_frame:
        if args.mode == "lidar_from_rgb":
            raise SystemExit(
                "--cfg_no_first_frame is undefined in --mode lidar_from_rgb: the whole RGB stream is the "
                "clean conditioning there, not an i2v anchor. Use --mode joint or rgb_from_lidar.")
        if args.guidance_scale is None or args.guidance_scale <= 1.0:
            raise SystemExit(
                f"--cfg_no_first_frame needs CFG on (--guidance_scale > 1, got {args.guidance_scale}): "
                "it only gates the uncond half of the CFG batch.")
        print(f"[cfg_no_first_frame] v_uncond = {args.negative_prompt!r} + NO i2v anchor (the first "
              f"{args.num_conditioning_latent_frames} RGB latent frame(s) re-noised to the current "
              "sigma there); v_cond = caption + the clean anchor. Guidance amplifies text AND the first "
              "frame, on BOTH streams. REQUIRES a run trained with "
              "conditioning.first_frame_conditioning_p < 1 — otherwise the uncond pass never occurred "
              "in training and is out of distribution.")

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    device = torch.device("cuda")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"[shard {args.shard_id}/{args.num_shards}]"

    # --- camera ring -------------------------------------------------------------------------
    # n_cams > 1: one SAMPLE is one clip seen by all views. Stems are the BASE clip stems
    # (scene-0003_clip000) and every RGB source is read camera-suffixed (<base>_<cam>.pt), in the
    # --cameras order — which must be the run's data.cameras, since that order IS the (cam,t,h,w)
    # token layout the inter-camera attention was trained on.
    n_cams = int(args.num_cameras)
    cameras = tuple(c.strip() for c in args.cameras.split(",") if c.strip()) if n_cams > 1 else ()
    if n_cams > 1:
        if len(cameras) != n_cams:
            raise SystemExit(
                f"--num_cameras={n_cams} but --cameras lists {len(cameras)} views: {list(cameras)}")
        if len(set(cameras)) != n_cams:
            raise SystemExit(f"--cameras has duplicates: {list(cameras)}")
        if args.num_conditioning_latent_frames > 1:
            print("[cond] multi-camera: the i2v freeze covers the first "
                  f"{args.num_conditioning_latent_frames} latent frames of EVERY camera.")
        print(f"MULTI-CAMERA ring: {n_cams} views in order {list(cameras)} "
              "(must match the run config's data.cameras).")

    with open(args.dataset_json) as f:
        dataset = json.load(f)
    # The ring dataset.json lists ONE ENTRY PER CAMERA (<base>_<cam>.mp4, 6x1348 for nuScenes val).
    # Keep the anchor camera's entries and key on the base stem: the ring shares a single caption by
    # construction (the non-front condition files are symlinks to the front one), so one entry per
    # clip is the whole sample. dataset_front.json (already 1-per-clip) works unchanged.
    if n_cams > 1:
        suf = f"_{cameras[0]}"
        anchored = [e for e in dataset if Path(e["media_path"]).stem.endswith(suf)]
        if not anchored:
            raise SystemExit(
                f"{args.dataset_json} has no entry whose media_path ends with '{suf}.mp4' — it does "
                f"not look like a ring dataset json for camera order {list(cameras)}.")
        for e in anchored:
            e["_stem"] = Path(e["media_path"]).stem[: -len(suf)]
        dataset = anchored
    else:
        for e in dataset:
            e["_stem"] = Path(e["media_path"]).stem
    # --stems / --stems_file keep an EXPLICIT subset (qualitative inspection: a handful of
    # hand-picked clips instead of the first N). Applied BEFORE --num_samples/sharding, and fail-loud
    # on a stem that is not in the dataset — a silent drop would look like a clip the model failed to
    # generate. The requested count is ECHOED: a submission layer that eats the quoting of a
    # space-separated --stems truncates it to one stem, and the run then reports a perfectly clean
    # "1/1 ok" (observed 2026-08-04). One printed number turns that into an obvious mismatch.
    want_stems = args.stems
    if args.stems_file:
        if want_stems:
            raise SystemExit("pass either --stems or --stems_file, not both.")
        sf = Path(args.stems_file)
        if not sf.is_file():
            raise SystemExit(f"--stems_file not found: {sf}")
        want_stems = [ln.split("#", 1)[0].strip() for ln in sf.read_text().splitlines()]
        want_stems = [s for s in want_stems if s]
        if not want_stems:
            raise SystemExit(f"--stems_file {sf} holds no stem (only blanks/comments).")
        print(f"--stems_file {sf}: {len(want_stems)} stem(s) requested.")
    if want_stems:
        want = list(dict.fromkeys(want_stems))
        print(f"Explicit subset: {len(want)} unique stem(s) requested -> {want[:8]}"
              f"{' ...' if len(want) > 8 else ''}")
        by_stem = {e["_stem"]: e for e in dataset}
        missing = [s for s in want if s not in by_stem]
        if missing:
            raise SystemExit(
                f"--stems not in {args.dataset_json}: {missing}"
                + (" (multi-camera: pass BASE stems like scene-0003_clip000, without the _<cam> "
                   "suffix)" if n_cams > 1 else ""))
        dataset = [by_stem[s] for s in want]
    if args.num_samples is not None:
        dataset = dataset[: args.num_samples]
    stems = [e["_stem"] for i, e in enumerate(dataset) if i % args.num_shards == args.shard_id]

    if output_indices is not None:
        missing = set(stems) - output_indices.keys()
        if missing:
            p.error(f"Missing output indices for {len(missing)} selected clips")
    geometry = InferenceGeometry(args, stems)
    pipe = build_pipeline(args, device, dtype)

    # LiDAR decode VAE: default to the frozen RGB VAE (pipe.vae). If a dedicated VAE is given
    # (--lidar_vae_dir, e.g. the fine-tuned v2 circular LiDAR VAE), the LiDAR stream decodes with
    # IT while the RGB stream keeps pipe.vae — the v2 LiDAR latents live in their own latent space,
    # so decoding them with the frozen RGB VAE would be a mismatch (broken LiDAR, see errors.md).
    # Skip the LiDAR side-output entirely in joint mode when only RGB metrics are wanted (saves
    # ~179 MB/clip on disk + the VAE decode, and makes the dedicated LiDAR VAE unnecessary).
    skip_lidar_out = args.no_lidar_output and args.mode == "joint"
    # DEPTH ring on the 2nd branch (read from the checkpoint by build_pipeline): the depth views are
    # generated from noise alongside the RGB, which reads them at every block; only their geometry is
    # an input (--ray_geom_lidar_dir = one bare-stem file per clip holding the views' rays
    # concatenated, scripts/build_depth_ring_val_rays.py). The front depth view is on the camera grid,
    # so the 2nd-branch grid is the RGB grid and no depth latent is read.
    n_cams_l = int(getattr(pipe.transformer, "_dual_num_cameras_lidar", 1))
    f_l = int(getattr(pipe.transformer, "_dual_lidar_other_views_downsample", 1))
    depth_ring = n_cams_l > 1
    if depth_ring and args.lidar_conditioning_dir:
        p.error("Single-scan LiDAR conditioning does not support a depth ring")
    ring_cams_l = [c.strip() for c in args.cameras.split(",") if c.strip()]
    if depth_ring:
        if not skip_lidar_out:
            raise SystemExit(
                "a DEPTH-RING model is generated in --mode joint with --no_lidar_output only: the depth "
                "views are drawn from noise and not decoded (their per-view decode through the dedicated "
                "depth VAE, and the depth-conditioned modes, are not wired).")
        if len(ring_cams_l) != n_cams_l:
            raise SystemExit(f"--cameras lists {len(ring_cams_l)} views but the checkpoint has {n_cams_l} depth views.")
        print(f"DEPTH RING: {n_cams_l} depth views {ring_cams_l} generated jointly (not saved); rays from "
              f"{args.ray_geom_lidar_dir}; side-view downsample {f_l}.")
    lidar_vae = pipe.vae
    if args.lidar_vae_dir is not None and not skip_lidar_out:
        from diffusers import AutoencoderKLLTXVideo  # noqa: PLC0415
        from src.ltx_circular_conv import maybe_patch_vae_circular_from_marker  # noqa: PLC0415
        print(f"Loading dedicated LiDAR VAE from {args.lidar_vae_dir} in {args.dtype}...")
        lidar_vae = AutoencoderKLLTXVideo.from_pretrained(
            args.lidar_vae_dir, torch_dtype=dtype
        ).to(device).eval()
        # v2 (circular azimuth conv) is code-level, not in the weights: re-apply from the marker.
        maybe_patch_vae_circular_from_marker(lidar_vae, args.lidar_vae_dir)

    neg_embeds, neg_mask = encode_negative_prompt(pipe.tokenizer, pipe.text_encoder, args.negative_prompt, device, dtype)
    # Log the CFG negative branch verbatim: '' (the true unconditional / null-text branch) vs the default
    # quality negative prompt is invisible in the outputs but changes every guided step — print it so a
    # run's log alone says which variant produced the metrics. n_kept = non-pad T5 tokens ('' => 1 = EOS).
    print(f"CFG negative branch: {args.negative_prompt!r} "
          f"({'EMPTY -> true unconditional' if args.negative_prompt == '' else 'quality negative prompt'}, "
          f"{int(neg_mask.sum().item())} non-pad token(s))")
    pipe.text_encoder.to("cpu"); gc.collect(); torch.cuda.empty_cache()

    latents_dir = Path(args.latents_dir)
    lidar_dir = Path(args.lidar_latents_dir)
    # The per-clip LiDAR .pt is only opened when its payload is actually used: "latents"
    # (rgb_from_lidar) or the "lidar_scale" meta (when the LiDAR stream is decoded+saved).
    # In joint --no_lidar_output / --rgb_only neither applies and the file would be read for
    # its grid dims alone — those are fixed by the range-image geometry and identical for every
    # clip ((8,8,32) on all 1348 val clips of every lidar_range_latents* dir), so they are read
    # once and reused (see lidar_grid_cache) => ~1347 fewer NFS torch.loads at ~120 ms each.
    need_lidar_pt = (args.mode == "rgb_from_lidar"
                     or (args.mode in ("lidar_from_rgb", "joint") and not skip_lidar_out))
    rg_rgb_dir = Path(args.ray_geom_rgb_dir)
    rg_lidar_dir = Path(args.ray_geom_lidar_dir)
    raxel_dir = Path(args.raxel_latents_dir) if args.raxel_latents_dir else None
    rabeam_dir = (Path(args.rabeam_latents_dir)
                  if (args.rabeam_latents_dir and getattr(pipe.transformer, "_gen_inject_rabeam", False))
                  else None)
    cond_dir = Path(args.conditions_dir)
    errors = []

    # In-pipeline PSNR/SSIM on the generated RGB stream vs the GT clip (only modes
    # that produce RGB). Mirrors generate_val_raxel.py and writes/refreshes the
    # in-pipeline block in the shared <run>_results.txt (FID/FVD blocks preserved).
    # The LiDAR axis is scored separately by compute_lidar_bev_metrics.sh.
    acc = None
    want_psnr = (not args.no_psnr_ssim) and args.mode in ("joint", "rgb_from_lidar")
    if want_psnr:
        from PIL import Image
        from _psnr_ssim import PSNRSSIMAccumulator
        clips_dir = Path(args.clips_dir) if args.clips_dir else Path(args.dataset_json).parent
        # Multi-camera: score EVERY view against its own GT, keyed <base>_<cam> (the ring's own
        # media_path naming). ⚠️ nuscenes_clips_ring is mp4-LESS by design (clips are materialised
        # into tmpfs, encoded and deleted — see jobs/build_multicam_dataset.sh), so the GT files
        # only exist if they were re-materialised first with scripts/materialize_clip_mp4s.py.
        # Without them, pass --no_psnr_ssim. Note the per-camera stems do not match
        # _psnr_ssim._STEM_RE, so the turns/other subgroup breakdown degrades to ungrouped —
        # the overall PSNR/SSIM is unaffected.
        if n_cams > 1:
            gt_by_stem = {f"{e['_stem']}_{c}": clips_dir / f"{e['_stem']}_{c}.mp4"
                          for e in dataset for c in cameras}
        else:
            gt_by_stem = {e["_stem"]: clips_dir / e["media_path"] for e in dataset}
        shard_suffix = f"_shard{args.shard_id}" if args.num_shards > 1 else ""
        if args.metrics_output_txt:
            results_path = Path(args.metrics_output_txt)
            if shard_suffix:
                results_path = results_path.with_name(
                    results_path.stem + shard_suffix + results_path.suffix)
        else:
            results_path = REPO_ROOT / "metrics" / f"{out_dir.name}_results{shard_suffix}.txt"

    # Generation runs in CLIP BATCHES of args.batch_size (>=1). All val clips share the same grid,
    # so we stack B clips and call generate_dual once (the dual forward is batch-capable). Per-clip
    # noise is seeded with args.seed so the result is INVARIANT to batch_size (and bit-identical to
    # the old per-clip path). Decode/save are per-element (decode stays 1-clip-at-a-time => its VAE
    # peak does NOT grow with the batch; only the denoise forward scales with B).
    bs = max(1, int(args.batch_size))
    lidar_grid_cache = None  # grid dims of the LiDAR latents; read once when need_lidar_pt is False

    def _rgb_outputs(stem):
        """The mp4(s) this stem produces: one per camera on the ring, one otherwise."""
        if n_cams > 1:
            return [out_dir / f"{stem}_{c}_generated.mp4" for c in cameras]
        return [out_dir / f"{stem}_generated.mp4"]

    def _filter_todo(batch_stems):
        todo = []
        for stem in batch_stems:
            # A ring clip is only done when ALL its views are on disk (a kill between two decodes
            # would otherwise let --skip_existing declare a half-generated clip finished).
            mp4 = args.no_rgb_output or all(p.exists() for p in _rgb_outputs(stem))
            lidar_pt = out_dir / f"{stem}_lidar.pt"
            if args.mode == "lidar_from_rgb":
                done = lidar_pt.exists()
            elif args.mode == "joint":
                # The mp4 is written ~100 lines before the _lidar.pt, so a kill/timeout in
                # between leaves an mp4-without-LiDAR. Requiring only the mp4 would let
                # --skip_existing treat such a clip as finished -> silent hole in the LiDAR
                # eval. Require BOTH artefacts (or just the mp4 when the LiDAR side-output
                # is intentionally skipped via --no_lidar_output). With --no_rgb_output,
                # only the LiDAR artifact is required; no RGB video will be written.
                done = mp4 and (skip_lidar_out or lidar_pt.exists())
            else:  # rgb_from_lidar — no LiDAR output at all
                done = mp4
            if not (args.skip_existing and done and geometry.matches(out_dir, stem)):
                todo.append(stem)
        return todo

    for bstart in range(0, len(stems), bs):
        todo = _filter_todo(stems[bstart:bstart + bs])
        if not todo:
            continue
        # A geometry sidecar is a completion marker: invalidate it before replacing outputs.
        for stem in todo:
            (out_dir / f"{stem}_geometry.json").unlink(missing_ok=True)
        saved_stems = set()  # stems fully written this batch — spared if a LATER stem throws
        try:
            pe_l, pm_l, rgblat_l, lidlat_l, raysr_l, raysl_l, raxel_l, rabeam_l = ([] for _ in range(8))
            rgbnoise_l, lidnoise_l = [], []
            rgb_grid = lidar_grid = None
            lidar_scale_by_stem = {}
            for stem in todo:
                # One caption for the whole ring (the dataset's decision; the non-anchor condition
                # files are symlinks to the anchor's) -> read the anchor camera's file only.
                cond = _load_pt(cond_dir / (f"{stem}_{cameras[0]}.pt" if n_cams > 1 else f"{stem}.pt"))
                pe_l.append(cond["prompt_embeds"].to(device, dtype))
                pm_l.append(cond["prompt_attention_mask"].to(device))
                if n_cams > 1:
                    # Canonical (cam, t, h, w): concatenating the per-camera payloads on the token
                    # axis in --cameras order IS the (n_cams, L_cam, C) -> (n_cams*L_cam, C) reshape
                    # the trainer's _flatten_cams performs. g_rgb stays the PER-CAMERA grid.
                    d_cams = [_load_pt(latents_dir / f"{stem}_{c}.pt") for c in cameras]
                    g_rgb = (d_cams[0]["num_frames"], d_cams[0]["height"], d_cams[0]["width"])
                    for c, d in zip(cameras, d_cams):
                        g_c = (d["num_frames"], d["height"], d["width"])
                        assert g_c == g_rgb, (
                            f"{stem}: camera {c} has latent grid {g_c} != {cameras[0]}'s {g_rgb}; "
                            "the ring must share one latent grid across views")
                    d_rgb = {"latents": torch.cat([d["latents"] for d in d_cams], 0)}
                    del d_cams
                else:
                    d_rgb = _load_pt(latents_dir / f"{stem}.pt")
                    g_rgb = (d_rgb["num_frames"], d_rgb["height"], d_rgb["width"])
                if depth_ring:
                    g_lidar = g_rgb        # the front depth view shares the RGB (camera) grid
                else:
                    if need_lidar_pt or lidar_grid_cache is None:
                        d_lidar = _load_pt(lidar_dir / f"{stem}.pt")
                        lidar_grid_cache = (d_lidar["num_frames"], d_lidar["height"], d_lidar["width"])
                    g_lidar = lidar_grid_cache
                if rgb_grid is None:
                    rgb_grid, lidar_grid = g_rgb, g_lidar
                assert g_rgb == rgb_grid and g_lidar == lidar_grid, (
                    f"batched generation needs a uniform grid; {stem} has {g_rgb}/{g_lidar} "
                    f"!= {rgb_grid}/{lidar_grid} (lower --batch_size or group by shape)")
                rgblat_l.append(d_rgb["latents"].to(device, dtype))
                if args.mode == "rgb_from_lidar":
                    lidlat_l.append(d_lidar["latents"].to(device, dtype))
                elif args.lidar_conditioning_dir:
                    seed = _load_pt(args.lidar_conditioning_dir / f"{stem}.pt")
                    if seed.get("stem") != stem or seed.get("source_frame_indices") != [0]:
                        raise ValueError(f"{stem}: conditioning must identify one real frame 0")
                    if float(seed.get("lidar_scale", 0)) != 1.0:
                        raise ValueError(f"{stem}: expected v2 conditioning scale 1")
                    tl, hl, wl = g_lidar
                    first = seed["latents"]
                    if first.shape != (hl * wl, RGB_CH) or not torch.isfinite(first).all():
                        raise ValueError(f"{stem}: invalid single-frame LiDAR latent")
                    clean = torch.zeros(tl * hl * wl, RGB_CH, device=device, dtype=dtype)
                    clean[:hl * wl] = first.to(device, dtype)
                    lidlat_l.append(clean)
                if need_lidar_pt:
                    lidar_scale_by_stem[stem] = float(d_lidar.get("lidar_scale", 1.0))
                # RGB-side per-token sources follow the latents' (cam, t, h, w) layout; the LiDAR
                # side is one 360° sensor -> bare stem, never stacked.
                def _rgb_src(d, key, _stem=stem):
                    if n_cams > 1:
                        return torch.cat([_load_pt(d / f"{_stem}_{c}.pt")[key] for c in cameras], 0)
                    return _load_pt(d / f"{_stem}.pt")[key]

                rgb_rays = _rgb_src(rg_rgb_dir, "rays")
                rec_rl = _load_pt(rg_lidar_dir / f"{stem}.pt")
                if depth_ring:
                    _t, _h, _w = g_lidar
                    _exp = _t * _h * _w + (n_cams_l - 1) * _t * (_h // f_l) * (_w // f_l)
                    assert rec_rl["rays"].shape[0] == _exp and list(rec_rl.get("cameras", [])) == ring_cams_l, (
                        f"{stem}: depth-ring rays have {rec_rl['rays'].shape[0]} tokens / cameras "
                        f"{rec_rl.get('cameras')}, expected {_exp} / {ring_cams_l} (downsample {f_l}) -- "
                        "rebuild them with scripts/build_depth_ring_val_rays.py")
                rgb_rays, lidar_rays = geometry.rays(stem, rgb_rays, rec_rl["rays"], g_rgb, g_lidar)
                raysr_l.append(rgb_rays.to(device, torch.float32))
                raysl_l.append(lidar_rays.to(device, torch.float32))
                if raxel_dir is not None:
                    raxel_l.append(_rgb_src(raxel_dir, "latents").to(device, dtype))
                if rabeam_dir is not None:
                    rabeam_l.append(_load_pt(rabeam_dir / f"{stem}.pt")["latents"].to(device, dtype))
                # per-clip noise seeded from (stem, args.seed) per --noise_seed_mode (RGB draw then
                # LiDAR draw, matching the old per-clip generator order) -> batch-invariant. 'shared'
                # reproduces the old bit-identical all-clips-share-one-noise behaviour; 'stem' gives
                # each clip its own realisation while staying paired across model variants.
                Tr, Hr, Wr = rgb_grid
                Tl, Hl, Wl = lidar_grid
                clip_seed = _clip_noise_seed(stem, args.seed, args.noise_seed_mode)
                gseed = torch.Generator(device=device).manual_seed(clip_seed)
                # Multi-cam: ONE draw over the full (cam, t, h, w) axis — the six views get
                # different noise, as they must (they are different images of one scene).
                rgbnoise_l.append(torch.randn(n_cams * Tr * Hr * Wr, RGB_CH,
                                              generator=gseed, device=device, dtype=dtype))
                L_l_tot = Tl * Hl * Wl + (n_cams_l - 1) * Tl * (Hl // f_l) * (Wl // f_l)
                lidnoise_l.append(torch.randn(L_l_tot, RGB_CH, generator=gseed, device=device, dtype=dtype))

            prompt_embeds = torch.stack(pe_l)
            prompt_mask = torch.stack(pm_l)
            rgb_lat = torch.stack(rgblat_l)
            lidar_lat = torch.stack(lidlat_l) if lidlat_l else None
            rays_rgb = torch.stack(raysr_l)
            rays_lidar = torch.stack(raysl_l)
            raxel_ctx = torch.stack(raxel_l) if raxel_dir is not None else None
            rabeam_ctx = torch.stack(rabeam_l) if rabeam_dir is not None else None
            rgb_noise = torch.stack(rgbnoise_l)
            lidar_noise = torch.stack(lidnoise_l)

            gen = torch.Generator(device=device).manual_seed(args.seed)
            with torch.autocast(device.type, dtype=dtype):
                rgb_final, lidar_final = generate_dual(
                    pipe.transformer, pipe.scheduler, args.mode, rgb_lat, lidar_lat,
                    rays_rgb, rays_lidar, raxel_ctx, rgb_grid, lidar_grid, args.fps,
                    prompt_embeds, prompt_mask, neg_embeds, neg_mask,
                    args.num_inference_steps, args.guidance_scale, gen, device, dtype,
                    num_cond_latent_frames=args.num_conditioning_latent_frames,
                    num_cond_lidar_latent_frames=int(args.lidar_conditioning_dir is not None),
                    rabeam_ctx=rabeam_ctx, rgb_noise=rgb_noise, lidar_noise=lidar_noise,
                    noise_schedule=args.noise_schedule, delta_lambda=args.delta_lambda,
                    anneal_u=args.anneal_u,
                    cfg_drop_cross_attn=args.cfg_drop_cross_attn,
                    cfg_lidar_null=args.cfg_lidar_null,
                    cfg_no_first_frame=args.cfg_no_first_frame,
                    num_cameras=n_cams,
                    num_cameras_lidar=n_cams_l,
                    lidar_other_views_downsample=f_l,
                )

            if not args.no_rgb_output or lidar_vae is pipe.vae:
                pipe.vae.to(device)
            if lidar_vae is not pipe.vae:
                lidar_vae.to(device)
            for j, stem in enumerate(todo):
                lid_out = out_dir / f"{stem}_lidar.pt"
                with torch.no_grad():
                    if args.mode in ("rgb_from_lidar", "joint") and not args.no_rgb_output:
                        Tr, Hr, Wr = rgb_grid
                        L_cam = Tr * Hr * Wr
                        # One decode per view: the token axis is the (cam, t, h, w) concatenation, so
                        # camera c owns [c*L_cam, (c+1)*L_cam). Decoding stays 1 stream at a time, so
                        # the VAE peak does NOT grow with the ring (only the denoise forward did).
                        for c_i, out_stem in enumerate(
                                [f"{stem}_{c}" for c in cameras] if n_cams > 1 else [stem]):
                            vid_out = out_dir / f"{out_stem}_generated.mp4"
                            lat_c = rgb_final[j][c_i * L_cam:(c_i + 1) * L_cam]
                            video = decode_video(pipe.vae, lat_c, Tr, Hr, Wr,
                                                 patch_size=1, patch_size_t=1)[0]
                            # export_to_video expects FLOAT [0,1] numpy frames and multiplies them by
                            # 255 itself; passing pre-scaled uint8 makes it compute (x*255)%256 = a
                            # photographic NEGATIVE. Keep frames float [0,1] (clamp guards 1.0->255).
                            frames = video.permute(1, 2, 3, 0).float().clamp(0, 1).cpu().numpy()
                            export_to_video(list(frames), str(vid_out), fps=args.fps_out)
                            if want_psnr:
                                if acc is None:  # lazily built once the pixel size is known
                                    acc = PSNRSSIMAccumulator(
                                        target_width=int(video.shape[3]), target_height=int(video.shape[2]),
                                        device=device, run_name=out_dir.name, gen_dir=out_dir,
                                        results_path=results_path,
                                        clip_classes_json=(Path(args.clip_classes_json)
                                                           if args.clip_classes_json else None),
                                        split=args.split,
                                    )
                                pil = [Image.fromarray((fr * 255.0).round().clip(0, 255).astype("uint8"))
                                       for fr in frames]
                                acc.update([out_stem], [pil], [gt_by_stem.get(out_stem)])
                            del video, frames
                    if args.mode in ("lidar_from_rgb", "joint") and not skip_lidar_out:
                        Tl, Hl, Wl = lidar_grid
                        # Dedicated LiDAR decode: RAW decoder output — range/intensity clamped to [-1,1]
                        # (kept as-is, incl. the noise on empty cells), validity binarised to {-1,+1}
                        # (GT mask convention; the >0 selection is unchanged). Masking the invalid-cell
                        # noise is the VISUALISER's job, not baked into the saved tensor. lidar_scale = meta.
                        rng = decode_lidar_range(lidar_vae, lidar_final[j], Tl, Hl, Wl,
                                                 lidar_scale=1.0, device=device,
                                                 binarize_validity=True)  # (T,3,256,1024)
                        frame_indices = [0] if args.lidar_frame0_only else list(range(rng.shape[0]))
                        if output_indices is not None:
                            frame_indices = output_indices[stem]
                        if args.lidar_frame0_only or output_indices is not None:
                            rng = rng[frame_indices].clone()  # only selected frames own storage
                        lidar_tmp = lid_out.with_suffix(".pt.tmp")
                        torch.save({"range_image": rng.contiguous().cpu(),
                                    "frame_indices": frame_indices,
                                    "lidar_scale": lidar_scale_by_stem[stem], "stem": stem}, lidar_tmp)
                        lidar_tmp.replace(lid_out)
                        del rng
                geometry.save(out_dir, stem)
                saved_stems.add(stem)
                print(f"{tag} {stem}: done.")
            # Free per-batch VRAM: the un-no_grad'd VAE decode graph + allocator fragmentation
            # otherwise grow each iteration and OOM a long shard after a few clips (seen on H100).
            del rgb_final, lidar_final
            gc.collect(); torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            failed = [s for s in todo if s not in saved_stems]  # don't blame already-saved clips
            for stem in failed:
                errors.append(f"{stem}: {e}")
            print(f"{tag} [ERROR] batch {failed[:3]}{'...' if len(failed) > 3 else ''}: {e}\n"
                  f"{traceback.format_exc(limit=2)}")
            gc.collect(); torch.cuda.empty_cache()

    if acc is not None:
        acc.finalize()
    if errors:
        (out_dir / f"errors_dual_shard{args.shard_id}.txt").write_text("\n".join(errors))
    print(f"{tag} Done. {len(stems) - len(errors)}/{len(stems)} ok. Output: {out_dir}")
    # Fail loudly: a shard that dropped clips (e.g. OOM on 40%) would otherwise exit 0 and let the
    # eval compute FVD/traj on a silent subset — metrics not comparable across runs. Non-zero exit
    # propagates through generate_val_dual.sh so eval_dual_pipeline.sh aborts instead.
    if errors:
        print(f"{tag} [FATAL] {len(errors)}/{len(stems)} clips failed — see "
              f"errors_dual_shard{args.shard_id}.txt", file=sys.stderr)
        sys.exit(1)


def _self_check():
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models.transformers.transformer_ltx import LTXVideoTransformer3DModel

    # ── Per-clip noise seeding (--noise_seed_mode) ───────────────────────────────────────────────
    # shared: every stem -> base_seed (all clips share ONE noise). stem: stable, distinct, positive
    # int64, and NOT process-salted (must reproduce across runs for cross-variant pairing).
    stems_demo = ["scene0001_0", "scene0001_1", "scene0916_42", "n008-2018-08-01"]
    for s in stems_demo:
        assert _clip_noise_seed(s, 42, "shared") == 42, "shared mode: seed must be base_seed"
        v = _clip_noise_seed(s, 42, "stem")
        assert v == _clip_noise_seed(s, 42, "stem"), f"stem seed not deterministic for {s}"
        assert 0 <= v < (1 << 63), f"stem seed out of int64 range for {s}"
        _g = torch.Generator().manual_seed(v)  # must be accepted by torch
    stem_seeds = {_clip_noise_seed(s, 42, "stem") for s in stems_demo}
    assert len(stem_seeds) == len(stems_demo), "stem seeds collide across distinct stems"
    # base_seed actually mixes in (a different --seed -> a different per-stem seed).
    assert _clip_noise_seed(stems_demo[0], 42, "stem") != _clip_noise_seed(stems_demo[0], 7, "stem"), \
        "stem seed ignores base_seed"
    # the two draws (RGB then LiDAR) on one generator differ per stem in stem mode, identical in shared.
    def _draw(seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(4, 3, generator=g)
    a = _draw(_clip_noise_seed(stems_demo[0], 42, "stem"))
    b = _draw(_clip_noise_seed(stems_demo[1], 42, "stem"))
    assert not torch.allclose(a, b), "stem mode: distinct stems got identical noise"
    c0 = _draw(_clip_noise_seed(stems_demo[0], 42, "shared"))
    c1 = _draw(_clip_noise_seed(stems_demo[1], 42, "shared"))
    assert torch.allclose(c0, c1), "shared mode: clips must share the same noise"
    print("  noise_seed_mode: stem seeds stable+distinct+int64 / shared reproduces legacy OK")

    torch.manual_seed(0)
    CAP = 16
    Tr, Hr, Wr = 2, 3, 4
    Tl, Hl, Wl = 2, 2, 4
    L_rgb, L_lidar, B = Tr * Hr * Wr, Tl * Hl * Wl, 2
    sched = FlowMatchEulerDiscreteScheduler()

    rgb_lat = torch.randn(B, L_rgb, RGB_CH)
    lidar_lat = torch.randn(B, L_lidar, RGB_CH)
    rays_rgb = torch.randn(B, L_rgb, 6)
    rays_lidar = torch.randn(B, L_lidar, 6)
    raxel_ctx = torch.randn(B, L_rgb, RGB_CH)
    pe = torch.randn(B, 5, CAP)
    pm = torch.ones(B, 5, dtype=torch.bool)

    # ── _frozen_masks preconditions ──────────────────────────────────────────────────────────────
    # A missing latent must fail HERE with a mode-specific message, not 40 lines later as a TypeError
    # inside torch.where. The one legitimate None (joint without the rollout LiDAR i2v seed) must
    # keep working — that is what the async-noise-schedule check below passes.
    _mask_args = (B, L_rgb, L_lidar, Hr * Wr, torch.device("cpu"), torch.float32)
    for _mode, _rgb, _lid, _want in [
        ("rgb_from_lidar", rgb_lat, None, "needs lidar_lat"),
        ("rgb_from_lidar", None, lidar_lat, "needs rgb_lat"),
        ("joint", None, lidar_lat, "needs rgb_lat"),
        ("lidar_from_rgb", None, lidar_lat, "needs rgb_lat"),
    ]:
        try:
            _frozen_masks(_mode, _rgb, _lid, *_mask_args)
            raise AssertionError(f"{_mode}: missing latent not caught")
        except AssertionError as _e:
            assert _want in str(_e), f"{_mode}: unhelpful message {_e!r}"
    # joint + lidar_lat=None is LEGAL without the rollout seed, and illegal with it.
    _frozen_masks("joint", rgb_lat, None, *_mask_args)
    try:
        _frozen_masks("joint", rgb_lat, None, *_mask_args, lidar_ff_end=Hl * Wl)
        raise AssertionError("joint rollout: missing lidar_lat not caught")
    except AssertionError as _e:
        assert "rollout" in str(_e), f"unhelpful rollout message {_e!r}"
    print("  _frozen_masks preconditions: missing latents rejected per mode "
          "(joint w/o rollout still accepts lidar_lat=None) OK")

    # cover all three inter-modal positional encodings: UCPE RRE (default), native 3D RoPE, ray-RoPE.
    pe_modes = [("rre", {}), ("rope", {"cross_attn_rope": True}), ("ray_rope", {"cross_attn_ray_rope": True})]
    for pe_name, pe_kw in pe_modes:
        torch.manual_seed(0)
        model = LTXVideoTransformer3DModel(
            in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
            num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
            num_layers=2, caption_channels=CAP,
        ).eval()
        patch_transformer_for_dual_branch(
            model, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24, **pe_kw)
        for mode in MODES:
            gen = torch.Generator().manual_seed(1)
            rf, lf, crgb, clid = _frozen_masks(mode, rgb_lat, lidar_lat, B, L_rgb, L_lidar, Hr * Wr,
                                               torch.device("cpu"), torch.float32)
            rgb_f, lid_f = generate_dual(
                model, sched, mode, rgb_lat, lidar_lat, rays_rgb, rays_lidar, raxel_ctx,
                (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
                num_steps=3, guidance_scale=2.0, generator=gen, device=torch.device("cpu"), dtype=torch.float32,
            )
            assert rgb_f.shape == (B, L_rgb, RGB_CH) and lid_f.shape == (B, L_lidar, RGB_CH)
            assert torch.isfinite(rgb_f).all() and torch.isfinite(lid_f).all()
            if rf.any():
                assert torch.allclose(rgb_f[rf], crgb[rf], atol=1e-4), f"[{pe_name}] {mode}: RGB frozen drifted"
            if lf.any():
                assert torch.allclose(lid_f[lf], clid[lf], atol=1e-4), f"[{pe_name}] {mode}: LiDAR frozen drifted"
            print(f"  [{pe_name}] {mode}: frozen parts constant OK (rgb_frozen={int(rf.sum())} lidar_frozen={int(lf.sum())})")

    # Rollout (joint i2v on BOTH streams): num_cond_lidar_latent_frames=1 must additionally freeze the
    # first LiDAR latent frame to the seeded lidar_lat, on top of the RGB frame-0 freeze. Reuse the last
    # patched RRE model (pe_name loop leaves `model` as ray_rope; rebuild a plain RRE one for clarity).
    torch.manual_seed(0)
    rmodel = LTXVideoTransformer3DModel(
        in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=CAP,
    ).eval()
    patch_transformer_for_dual_branch(rmodel, inject_raxel=True, raxel_dim=RGB_CH,
                                      raxel_hidden_dim=32, raxel_shared_dim=24)
    lidar_ff = Hl * Wl
    rf, lf, crgb, clid = _frozen_masks("joint", rgb_lat, lidar_lat, B, L_rgb, L_lidar, Hr * Wr,
                                       torch.device("cpu"), torch.float32, lidar_ff_end=lidar_ff)
    assert lf[:, :lidar_ff].all() and not lf[:, lidar_ff:].any(), "rollout: LiDAR frame-0 mask wrong"
    g = torch.Generator().manual_seed(3)
    rgb_f, lid_f = generate_dual(
        rmodel, sched, "joint", rgb_lat, lidar_lat, rays_rgb, rays_lidar, raxel_ctx,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
        num_steps=3, guidance_scale=2.0, generator=g, device=torch.device("cpu"), dtype=torch.float32,
        num_cond_lidar_latent_frames=1)
    assert torch.allclose(lid_f[:, :lidar_ff], lidar_lat[:, :lidar_ff], atol=1e-4), "rollout: LiDAR seed drifted"
    assert torch.allclose(rgb_f[:, :Hr * Wr], rgb_lat[:, :Hr * Wr], atol=1e-4), "rollout: RGB seed drifted"
    print(f"  rollout: joint i2v freezes RGB+LiDAR frame-0 OK (lidar_frozen={int(lf.sum())})")

    # Batch-invariance: generation is batched (args.batch_size clips/forward) with per-clip noise, so
    # generate_dual(B>1)[i] MUST equal generate_dual(B=1) for clip i (no cross-clip coupling). Use
    # DISTINCT per-clip noise so a coupling bug would diverge, and a **batch-1 negative prompt** (as
    # the real code encodes it once) + CFG on, so the neg->2B broadcast in the CFG concat is exercised
    # (a batch-B neg would hide the 1+B-vs-2B batch mismatch bug).
    torch.manual_seed(0)
    neg_e = torch.randn(1, 5, CAP)
    neg_m = torch.ones(1, 5, dtype=torch.bool)
    rgb_noise_b = torch.randn(B, L_rgb, RGB_CH)
    lid_noise_b = torch.randn(B, L_lidar, RGB_CH)
    rgb_b, lid_b = generate_dual(
        rmodel, sched, "joint", rgb_lat, None, rays_rgb, rays_lidar, raxel_ctx,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, neg_e, neg_m,
        num_steps=3, guidance_scale=2.0, generator=torch.Generator().manual_seed(0),
        device=torch.device("cpu"), dtype=torch.float32, rgb_noise=rgb_noise_b, lidar_noise=lid_noise_b)
    for i in range(B):
        rgb_i, lid_i = generate_dual(
            rmodel, sched, "joint", rgb_lat[i:i + 1], None, rays_rgb[i:i + 1], rays_lidar[i:i + 1],
            raxel_ctx[i:i + 1], (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe[i:i + 1], pm[i:i + 1], neg_e, neg_m,
            num_steps=3, guidance_scale=2.0, generator=torch.Generator().manual_seed(0),
            device=torch.device("cpu"), dtype=torch.float32,
            rgb_noise=rgb_noise_b[i:i + 1], lidar_noise=lid_noise_b[i:i + 1])
        assert torch.allclose(rgb_b[i:i + 1], rgb_i, atol=1e-5), f"batch-invariance broken: RGB clip {i}"
        assert torch.allclose(lid_b[i:i + 1], lid_i, atol=1e-5), f"batch-invariance broken: LiDAR clip {i}"
    print(f"  batch-invariance: generate_dual(B={B})[i] == generate_dual(B=1) per clip (batch-1 neg + CFG) : OK")

    # RGB-only ablation: with _dual_rgb_only the RGB stream is decoupled from LiDAR, so the generated
    # RGB must be invariant to the LiDAR input. Open the inter-modal cross-attn (so coupling WOULD
    # matter if active), then run rgb_from_lidar (clean LiDAR input) with two different LiDAR tensors.
    torch.manual_seed(0)
    model = LTXVideoTransformer3DModel(
        in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=CAP,
    ).eval()
    patch_transformer_for_dual_branch(model, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24)
    with torch.no_grad():
        for blk in list(model.transformer_blocks) + list(model.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
    model._dual_rgb_only = True
    rgb_only_neg = torch.randn_like(pe)

    def _run_rgb(lidar_in, guidance=2.0):
        g = torch.Generator().manual_seed(7)
        rf_out, _lf = generate_dual(
            model, sched, "rgb_from_lidar", rgb_lat, lidar_in, rays_rgb, rays_lidar, raxel_ctx,
            (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, rgb_only_neg, pm,
            num_steps=3, guidance_scale=guidance, generator=g, device=torch.device("cpu"), dtype=torch.float32)
        return rf_out

    r_a = _run_rgb(lidar_lat)
    r_b = _run_rgb(torch.randn(B, L_lidar, RGB_CH))
    assert torch.isfinite(r_a).all(), "rgb_only: non-finite RGB output"
    assert torch.allclose(r_a, r_b, atol=1e-6), "rgb_only: generated RGB not invariant to LiDAR input"
    r_unguided = _run_rgb(lidar_lat, guidance=1.0)
    assert not torch.allclose(r_a, r_unguided, atol=1e-5), "rgb_only: text guidance changed nothing"
    assert torch.equal(r_a[:, :Hr * Wr], rgb_lat[:, :Hr * Wr]), "rgb_only: i2v anchor changed"
    print("  rgb_only: generated RGB invariant to LiDAR input, text CFG active, anchor preserved OK")

    # ── Joint unconditional CFG (--cfg_drop_cross_attn) ─────────────────────────────────────────
    # The cut must land on the UNCOND HALF ONLY of the [uncond ; cond] batch (same order as the text
    # concat), never on both. A spy records the lidar_drop_mask each forward receives; the semantics of
    # that mask (RGB blind to LiDAR for the masked samples) are gated in ltx_dual_branch_patch.
    torch.manual_seed(0)
    cmodel = LTXVideoTransformer3DModel(
        in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=CAP,
    ).eval()
    patch_transformer_for_dual_branch(
        cmodel, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24,
        modality_drop_mode="cross_attn_identity")
    with torch.no_grad():  # open the zero-init inter-modal cross-attn so cutting it is observable
        for blk in list(cmodel.transformer_blocks) + list(cmodel.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)

    class _Spy:
        """Records the lidar_drop_mask of every forward, then delegates."""

        def __init__(self, m):
            self.m, self.masks = m, []

        def __call__(self, **kw):
            self.masks.append(kw.get("lidar_drop_mask"))
            return self.m(**kw)

    def _run_cfg(lidar_in, drop, spy=None):
        m = spy if spy is not None else cmodel
        return generate_dual(
            m, sched, "rgb_from_lidar", rgb_lat, lidar_in, rays_rgb, rays_lidar, raxel_ctx,
            (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, neg_e, neg_m,
            num_steps=3, guidance_scale=2.0, generator=torch.Generator().manual_seed(5),
            device=torch.device("cpu"), dtype=torch.float32, cfg_drop_cross_attn=drop)[0]

    spy_off, spy_on = _Spy(cmodel), _Spy(cmodel)
    off = _run_cfg(lidar_lat, False, spy_off)
    on = _run_cfg(lidar_lat, True, spy_on)
    assert all(m is None for m in spy_off.masks), "flag off must not pass lidar_drop_mask at all"
    want = torch.cat([torch.ones(B, dtype=torch.bool), torch.zeros(B, dtype=torch.bool)])
    assert spy_on.masks and all(torch.equal(m, want) for m in spy_on.masks), \
        "cfg_drop_cross_attn mask must be [True]*B + [False]*B (uncond half first, as the text concat)"
    assert not torch.allclose(off, on, atol=1e-5), "cfg_drop_cross_attn changed nothing"
    # v_cond keeps the cross-attn: the guided result must STILL depend on the LiDAR input (the global
    # --drop_rgb_cross_attn / --rgb_only cuts would make it invariant instead).
    on_b = _run_cfg(torch.randn(B, L_lidar, RGB_CH), True)
    assert not torch.allclose(on, on_b, atol=1e-5), \
        "cfg_drop_cross_attn: output invariant to LiDAR -> the cond half lost its cross-attn too"
    # ...and without CFG the flag is meaningless -> loud failure, never a silent no-op.
    try:
        generate_dual(cmodel, sched, "rgb_from_lidar", rgb_lat, lidar_lat, rays_rgb, rays_lidar,
                      raxel_ctx, (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, neg_e, neg_m,
                      num_steps=2, guidance_scale=1.0, generator=torch.Generator().manual_seed(5),
                      device=torch.device("cpu"), dtype=torch.float32, cfg_drop_cross_attn=True)
    except ValueError:
        pass
    else:
        raise AssertionError("cfg_drop_cross_attn without CFG must raise")
    print("  cfg_drop_cross_attn: mask = uncond half only, output changes, cond half still reads "
          "LiDAR, no-CFG raises : OK")

    # ── Inter-modal CFG via the learned LiDAR null token (--cfg_lidar_null) ─────────────────────
    # Same [True]*B+[False]*B mask, but on a model patched with the DEFAULT null_token drop, so the
    # uncond half's LiDAR INPUT becomes lidar_null. Four properties are load-bearing:
    #   (a) the mask reaches the forward and is uncond-half-only (never both, never the cond half);
    #   (b) the guided output actually changes vs plain text-CFG;
    #   (c) v_cond keeps the real LiDAR -> the result still depends on the LiDAR input;
    #   (d) the LiDAR stream is NOT guided (its uncond velocity is unsupervised) -> in joint mode the
    #       generated LiDAR must equal a run whose guidance touches RGB only.
    torch.manual_seed(0)
    nmodel = LTXVideoTransformer3DModel(
        in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=CAP,
    ).eval()
    patch_transformer_for_dual_branch(  # default modality_drop_mode='null_token'
        nmodel, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24)
    with torch.no_grad():  # open the zero-init cross-attn + give lidar_null a trained-like value
        for blk in list(nmodel.transformer_blocks) + list(nmodel.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
        nmodel.lidar_null.normal_(0, 0.05)

    def _run_null(lidar_in, null_cfg, mode="rgb_from_lidar", spy=None, gs=2.0):
        m = spy if spy is not None else nmodel
        return generate_dual(
            m, sched, mode, rgb_lat, lidar_in, rays_rgb, rays_lidar, raxel_ctx,
            (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, neg_e, neg_m,
            num_steps=3, guidance_scale=gs, generator=torch.Generator().manual_seed(5),
            device=torch.device("cpu"), dtype=torch.float32, cfg_lidar_null=null_cfg)

    spy_n_off, spy_n_on = _Spy(nmodel), _Spy(nmodel)
    n_off = _run_null(lidar_lat, False, spy=spy_n_off)[0]
    n_on = _run_null(lidar_lat, True, spy=spy_n_on)[0]
    assert all(m is None for m in spy_n_off.masks), "cfg_lidar_null off must not pass lidar_drop_mask"
    assert spy_n_on.masks and all(torch.equal(m, want) for m in spy_n_on.masks), \
        "cfg_lidar_null mask must be [True]*B + [False]*B (uncond half first, as the text concat)"
    assert not torch.allclose(n_off, n_on, atol=1e-5), "cfg_lidar_null changed nothing"
    n_on_b = _run_null(torch.randn(B, L_lidar, RGB_CH), True)[0]
    assert not torch.allclose(n_on, n_on_b, atol=1e-5), \
        "cfg_lidar_null: output invariant to LiDAR -> the cond half lost its real LiDAR latent too"
    # (d) joint mode: the LiDAR stream must be un-guided. Re-derive it with guidance_scale=1 applied
    # to LiDAR only — equivalently, the LiDAR output must NOT move when guidance_scale changes while
    # the RGB-side uncond is held fixed. Cheapest exact check: the generated LiDAR of a
    # cfg_lidar_null run at gs=2 and at gs=5 differ ONLY through the RGB coupling, so instead assert
    # the code path directly — v_lidar is taken from the cond half verbatim.
    import inspect as _inspect  # noqa: PLC0415
    _src = _inspect.getsource(generate_dual)
    assert "v_lidar = vc_l if cfg_lidar_null else" in _src, \
        "cfg_lidar_null must take the LiDAR velocity from the COND half verbatim (no guidance)"
    j_on = _run_null(lidar_lat, True, mode="joint")
    assert torch.isfinite(j_on[0]).all() and torch.isfinite(j_on[1]).all(), "cfg_lidar_null joint: non-finite"
    # ...and the three refusals: no CFG, lidar_from_rgb, and combined with cfg_drop_cross_attn.
    for _kw, _why in (
        ({"guidance_scale": 1.0}, "without CFG"),
        ({"mode": "lidar_from_rgb"}, "in lidar_from_rgb"),
        ({"cfg_drop_cross_attn": True}, "together with cfg_drop_cross_attn"),
    ):
        _call = dict(mode="rgb_from_lidar", guidance_scale=2.0)
        _call.update(_kw)
        try:
            generate_dual(nmodel, sched, _call.pop("mode"), rgb_lat, lidar_lat, rays_rgb, rays_lidar,
                          raxel_ctx, (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, neg_e, neg_m,
                          num_steps=2, generator=torch.Generator().manual_seed(5),
                          device=torch.device("cpu"), dtype=torch.float32, cfg_lidar_null=True, **_call)
        except ValueError:
            pass
        else:
            raise AssertionError(f"cfg_lidar_null {_why} must raise")
    print("  cfg_lidar_null: mask = uncond half only, output changes, cond half keeps the real LiDAR, "
          "LiDAR stream un-guided, 3 refusals : OK")

    # ── CFG on the i2v anchor (--cfg_no_first_frame) ────────────────────────────────────────────
    # The uncond half must lose the anchor and ONLY the anchor. Checked on what the forward actually
    # receives, step by step: (a) the CFG batch is [uncond ; cond]; (b) the cond half keeps the clean
    # anchor at timestep 0; (c) the uncond half's anchor carries the live timestep and a re-noised
    # latent; (d) everything outside the anchor is shared. Plus: the output changes, the OUTPUT anchor
    # is still the clean conditioning frame (the freeze/pin is untouched), and the two refusals fire.
    class _SpyRGB:
        """Records (hidden_states_rgb, timestep_rgb) of every forward, then delegates."""

        def __init__(self, m):
            self.m, self.calls = m, []

        def __call__(self, **kw):
            self.calls.append((kw["hidden_states_rgb"].detach().clone(),
                               kw["timestep_rgb"].detach().clone()))
            return self.m(**kw)

    def _run_noff(no_ff, mode="joint", gs=2.0, spy=None, steps=3):
        m = spy if spy is not None else nmodel
        return generate_dual(
            m, sched, mode, rgb_lat, lidar_lat, rays_rgb, rays_lidar, raxel_ctx,
            (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, neg_e, neg_m,
            num_steps=steps, guidance_scale=gs, generator=torch.Generator().manual_seed(5),
            device=torch.device("cpu"), dtype=torch.float32, cfg_no_first_frame=no_ff)

    ff = Hr * Wr   # i2v anchor = the first latent frame (num_cond_latent_frames=1, single camera)
    spy_ff = _SpyRGB(nmodel)
    ff_on = _run_noff(True, spy=spy_ff)
    ff_off = _run_noff(False)
    assert spy_ff.calls, "cfg_no_first_frame: the spy recorded no forward"
    for _h, _t in spy_ff.calls:
        assert _h.shape[0] == 2 * B and _t.shape[0] == 2 * B, "cfg_no_first_frame: CFG batch must be 2B"
        s_live = _t[B:, ff:].max()   # this step's live-token timestep (frozen tokens carry 0)
        assert torch.equal(_t[B:, :ff], torch.zeros_like(_t[B:, :ff])), \
            "cfg_no_first_frame: the COND half must keep the anchor frozen at timestep 0"
        assert torch.allclose(_t[:B, :ff], s_live.expand_as(_t[:B, :ff])), \
            "cfg_no_first_frame: the UNCOND half's anchor must carry the live timestep, not 0"
        assert torch.equal(_t[:B, ff:], _t[B:, ff:]), \
            "cfg_no_first_frame: only the anchor timesteps may differ between the two halves"
        assert torch.equal(_h[:B, ff:], _h[B:, ff:]), \
            "cfg_no_first_frame: the two halves must share the latent outside the anchor"
        assert not torch.allclose(_h[:B, :ff], _h[B:, :ff], atol=1e-5), \
            "cfg_no_first_frame: the uncond anchor must be re-noised, not the clean latent"
        assert torch.allclose(_h[B:, :ff], rgb_lat[:, :ff], atol=1e-5), \
            "cfg_no_first_frame: the cond half's anchor must stay the clean conditioning latent"
    assert not torch.allclose(ff_on[0], ff_off[0], atol=1e-5), "cfg_no_first_frame changed nothing"
    assert torch.allclose(ff_on[0][:, :ff], rgb_lat[:, :ff], atol=1e-4), \
        "cfg_no_first_frame: the OUTPUT anchor must still be the clean conditioning frame"
    assert torch.isfinite(ff_on[0]).all() and torch.isfinite(ff_on[1]).all(), \
        "cfg_no_first_frame: non-finite output"
    for _kw, _why in (({"gs": 1.0}, "without CFG"), ({"mode": "lidar_from_rgb"}, "in lidar_from_rgb")):
        try:
            _run_noff(True, steps=2, **_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"cfg_no_first_frame {_why} must raise")
    print("  cfg_no_first_frame: anchor dropped on the uncond half only (latent AND timestep), cond "
          "half clean, output changes, frozen pin intact, 2 refusals : OK")

    # ── Async noise-schedule checks ─────────────────────────────────────────────────────────────
    # (A) The sync manual-Euler update reduces to the OLD FlowMatchEuler per-token step bit-for-bit,
    #     for an arbitrary velocity — proving the loop refactor is a no-op for the baseline.
    refsched = FlowMatchEulerDiscreteScheduler()
    _sig = linear_quadratic_schedule(5)
    _ts, _ = retrieve_timesteps(refsched, 5, torch.device("cpu"), timesteps=_sig * 1000)
    _M = refsched.sigmas.float()
    _x0 = torch.randn(B, L_rgb, RGB_CH)
    for k in range(5):
        v = torch.randn(B, L_rgb, RGB_CH)
        ref = refsched.step(-v, _ts[k], _x0, per_token_timesteps=_ts[k].expand(B).unsqueeze(-1),
                            return_dict=False)[0]
        man = _x0.float() + (float(_M[k + 1]) - float(_M[k])) * v.float()
        assert torch.allclose(ref, man, atol=1e-5), f"sync Euler != FlowMatchEuler.step at k={k}"
    print("  noise_sched: sync manual Euler == FlowMatchEuler.step (numeric) OK")

    # (B) Per-branch schedule arrays: endpoints, the delta>0=>cleaner convention, and the annealed profile.
    s8 = FlowMatchEulerDiscreteScheduler()
    retrieve_timesteps(s8, 8, torch.device("cpu"), timesteps=linear_quadratic_schedule(8) * 1000)
    M = s8.sigmas.float()
    for ns in NOISE_SCHEDULES:
        sr, sl, ks = _branch_sigma_schedules(M, ns, delta_lambda=2.0, anneal_u=0.7)
        assert torch.allclose(sr[0], M[0]) and torch.allclose(sl[0], M[0]), f"{ns}: start != tau_0"
        assert float(sr[-1]) == 0.0 and float(sl[-1]) == 0.0, f"{ns}: end != 0"
        if ns in ("sync", "cascade"):
            assert torch.equal(sr, M) and torch.equal(sl, M), f"{ns}: should be the master grid"
        if ns == "lidar_lead":  # delta_lidar>0 => LiDAR cleaner (smaller sigma) throughout, strict inside
            assert (sl <= sr + 1e-6).all() and (sl < sr - 1e-6).any(), "lidar_lead: LiDAR not ahead"
        if ns == "rgb_lead":
            assert (sr <= sl + 1e-6).all() and (sr < sl - 1e-6).any(), "rgb_lead: RGB not ahead"
        if ns == "annealed":
            assert ks is not None and float(sl[ks]) == 0.0, "annealed: LiDAR != 0 at k*"
            assert (sl[ks:] == 0).all(), "annealed: LiDAR not frozen-0 after k*"
            assert (sl[1:ks] <= M[1:ks] + 1e-6).all(), "annealed: LiDAR should lead the master pre-k*"
    print("  noise_sched: per-branch schedule arrays (endpoints / lead / annealed) OK")

    # (C) End-to-end on the plain-RRE model: every joint schedule runs finite, keeps the frame-0 anchor,
    #     and is driven ONLY by the passed-in per-clip noise (paired design) — independent of `generator`.
    #     Open the inter-modal cross-attn (warm-start is zero-init => RGB decoupled) so a LiDAR-only
    #     schedule change actually propagates into RGB, making the "differs from sync" check meaningful.
    with torch.no_grad():
        for blk in list(rmodel.transformer_blocks) + list(rmodel.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
    rf_j, _lf_j, crgb_j, _clid_j = _frozen_masks("joint", rgb_lat, None, B, L_rgb, L_lidar, Hr * Wr,
                                                 torch.device("cpu"), torch.float32)
    rn, ln = torch.randn(B, L_rgb, RGB_CH), torch.randn(B, L_lidar, RGB_CH)
    outs = {}
    for ns in NOISE_SCHEDULES:
        kw = dict(num_steps=4, guidance_scale=2.0, device=torch.device("cpu"), dtype=torch.float32,
                  rgb_noise=rn, lidar_noise=ln, noise_schedule=ns)
        r1, l1 = generate_dual(rmodel, sched, "joint", rgb_lat, None, rays_rgb, rays_lidar, raxel_ctx,
                               (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
                               generator=torch.Generator().manual_seed(11), **kw)
        assert torch.isfinite(r1).all() and torch.isfinite(l1).all(), f"{ns}: non-finite output"
        assert torch.allclose(r1[rf_j], crgb_j[rf_j], atol=1e-4), f"{ns}: frame-0 RGB anchor drifted"
        # noise shared: a DIFFERENT generator gives the SAME result (start is rn/ln, not the generator).
        r2, _l2 = generate_dual(rmodel, sched, "joint", rgb_lat, None, rays_rgb, rays_lidar, raxel_ctx,
                                (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
                                generator=torch.Generator().manual_seed(999), **kw)
        assert torch.allclose(r1, r2, atol=1e-6), f"{ns}: output depends on generator (noise not shared)"
        outs[ns] = r1
    # the structurally-distinct schedules must actually move RGB away from the sync baseline.
    for ns in ("annealed", "cascade"):
        assert not torch.allclose(outs[ns], outs["sync"], atol=1e-4), f"{ns}: identical to sync?!"
    print("  noise_sched: joint schedules finite + anchor kept + noise-shared (gen-independent) OK")

    # ── MULTI-CAMERA ring (--num_cameras > 1) ────────────────────────────────────────────────────
    # The whole 6-view path is a token-layout contract: the RGB axis is the (cam, t, h, w)
    # concatenation of the per-camera payloads, rgb_grid stays the PER-CAMERA grid, the i2v freeze is
    # stamped once per view, and the decode slices view c back out at [c*L_cam, (c+1)*L_cam). Every
    # gate below pins one link of that chain — each failure mode here is SILENT at runtime (a
    # plausible video from a mis-assembled tensor), which is exactly why they are asserted.
    NC = 3
    L_cam = Tr * Hr * Wr
    L_rgb_mc = NC * L_cam

    # (1) Concatenating per-camera payloads on the token axis == the trainer's _flatten_cams
    #     ((B, n_cams, L_cam, C) -> (B, n_cams*L_cam, C)), and slicing view c back out is its exact
    #     inverse — the operation the 6-stream decode performs.
    per_cam = [torch.randn(B, L_cam, RGB_CH) for _ in range(NC)]
    flat = torch.cat(per_cam, dim=1)
    stacked = torch.stack(per_cam, dim=1)                       # what MultiCamPrecomputedDataset builds
    assert torch.equal(flat, stacked.reshape(B, NC * L_cam, RGB_CH)), \
        "multi-cam: token-axis concat != (n_cams, L_cam, C) flatten — (cam,t,h,w) order broken"
    for c in range(NC):
        assert torch.equal(flat[:, c * L_cam:(c + 1) * L_cam], per_cam[c]), \
            f"multi-cam: decode slice for camera {c} does not return that camera's payload"
    print(f"  multi-cam: (cam,t,h,w) concat == _flatten_cams, decode slice is its inverse OK (n_cams={NC})")

    # (2) i2v freeze: the mask must be latent frame 0 of EVERY view, not the first ff_end tokens of
    #     the whole ring (which would anchor only camera 0 and leave five views un-conditioned).
    rgb_lat_mc = torch.randn(B, L_rgb_mc, RGB_CH)
    ff = Hr * Wr
    rf_mc, lf_mc, crgb_mc, _ = _frozen_masks(
        "joint", rgb_lat_mc, lidar_lat, B, L_rgb_mc, L_lidar, ff,
        torch.device("cpu"), torch.float32, n_cams=NC, l_cam=L_cam)
    assert int(rf_mc.sum()) == B * NC * ff, \
        f"multi-cam i2v: froze {int(rf_mc.sum())} tokens, expected {B * NC * ff} (one frame per view)"
    for c in range(NC):
        s = c * L_cam
        assert rf_mc[:, s:s + ff].all(), f"multi-cam i2v: camera {c} frame 0 not frozen"
        assert not rf_mc[:, s + ff:s + L_cam].any(), f"multi-cam i2v: camera {c} froze past frame 0"
        assert torch.equal(crgb_mc[:, s:s + ff], rgb_lat_mc[:, s:s + ff]), \
            f"multi-cam i2v: camera {c} clean anchor is not its own latent"
    assert not lf_mc.any(), "multi-cam joint: LiDAR must stay fully generated"
    # n_cams=1 reduces EXACTLY to the legacy contiguous prefix (no behaviour change for every
    # 1-camera run that already exists).
    rf1, _, crgb1, _ = _frozen_masks("joint", rgb_lat, lidar_lat, B, L_rgb, L_lidar, ff,
                                     torch.device("cpu"), torch.float32)
    rf1b, _, crgb1b, _ = _frozen_masks("joint", rgb_lat, lidar_lat, B, L_rgb, L_lidar, ff,
                                       torch.device("cpu"), torch.float32, n_cams=1, l_cam=L_rgb)
    assert torch.equal(rf1, rf1b) and torch.equal(crgb1, crgb1b), \
        "n_cams=1 must be byte-identical to the legacy single-camera mask"
    # An i2v prefix wider than one camera is a caller bug, not a silent wrap into the next view.
    try:
        _frozen_masks("joint", rgb_lat_mc, lidar_lat, B, L_rgb_mc, L_lidar, L_cam + 1,
                      torch.device("cpu"), torch.float32, n_cams=NC, l_cam=L_cam)
        raise AssertionError("multi-cam: ff_end > l_cam not caught")
    except AssertionError as _e:
        assert "exceeds one camera" in str(_e), f"unhelpful ff_end message {_e!r}"
    print(f"  multi-cam i2v: frame 0 of each of the {NC} views frozen to its own latent, "
          "n_cams=1 identical to legacy OK")

    # (3) End-to-end denoise on a multi-camera-patched model: shapes, finiteness, frozen anchors, and
    #     the fact that generate_dual actually reaches the inter-camera pass (the gate exists).
    torch.manual_seed(0)
    mmodel = LTXVideoTransformer3DModel(
        in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=CAP,
    ).eval()
    patch_transformer_for_dual_branch(
        mmodel, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24,
        num_cameras=NC)
    assert all(hasattr(b, "inter_cam_gate") for b in mmodel.transformer_blocks), \
        "multi-cam patch did not install inter_cam_gate on every RGB block"
    assert not any(hasattr(b, "inter_cam_attn") for b in mmodel.lidar_branch.transformer_blocks), \
        "inter_cam_attn leaked onto the LiDAR branch (dead params => DDP/DeepSpeed crash)"
    rays_rgb_mc = torch.randn(B, L_rgb_mc, 6)
    raxel_mc = torch.randn(B, L_rgb_mc, RGB_CH)
    for mode in MODES:
        gen = torch.Generator().manual_seed(1)
        rf, lf, crgb, clid = _frozen_masks(mode, rgb_lat_mc, lidar_lat, B, L_rgb_mc, L_lidar, ff,
                                           torch.device("cpu"), torch.float32,
                                           n_cams=NC, l_cam=L_cam)
        rgb_f, lid_f = generate_dual(
            mmodel, sched, mode, rgb_lat_mc, lidar_lat, rays_rgb_mc, rays_lidar, raxel_mc,
            (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
            num_steps=3, guidance_scale=2.0, generator=gen, device=torch.device("cpu"),
            dtype=torch.float32, num_cameras=NC)
        assert rgb_f.shape == (B, L_rgb_mc, RGB_CH), f"multi-cam {mode}: RGB shape {rgb_f.shape}"
        assert lid_f.shape == (B, L_lidar, RGB_CH), f"multi-cam {mode}: LiDAR shape {lid_f.shape}"
        assert torch.isfinite(rgb_f).all() and torch.isfinite(lid_f).all()
        if rf.any():
            assert torch.allclose(rgb_f[rf], crgb[rf], atol=1e-4), f"multi-cam {mode}: RGB frozen drifted"
        if lf.any():
            assert torch.allclose(lid_f[lf], clid[lf], atol=1e-4), f"multi-cam {mode}: LiDAR frozen drifted"
        print(f"  [multi-cam/{mode}]: L_rgb={L_rgb_mc} finite + frozen anchors constant OK")

    # (4) The views are genuinely coupled: opening the inter-camera gate must change the output.
    #     With the zero-init gate the pass is the exact identity (that IS the warm-start guarantee),
    #     so a run whose gate never trained would silently be 6 independent single-view generations.
    gen_kw = dict(num_steps=3, guidance_scale=2.0, device=torch.device("cpu"),
                  dtype=torch.float32, num_cameras=NC)
    base_rgb, _ = generate_dual(
        mmodel, sched, "joint", rgb_lat_mc, None, rays_rgb_mc, rays_lidar, raxel_mc,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
        generator=torch.Generator().manual_seed(5), **gen_kw)
    with torch.no_grad():
        for blk in mmodel.transformer_blocks:
            blk.inter_cam_gate.bias.fill_(0.7)     # open the ReZero gate
    open_rgb, _ = generate_dual(
        mmodel, sched, "joint", rgb_lat_mc, None, rays_rgb_mc, rays_lidar, raxel_mc,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
        generator=torch.Generator().manual_seed(5), **gen_kw)
    assert not torch.allclose(base_rgb, open_rgb, atol=1e-5), \
        "inter-camera pass has no effect — the 6 views are being generated independently"
    print("  multi-cam: opening inter_cam_gate changes the output (the views are coupled) OK")

    # (5) DEPTH ring on the 2nd branch (..._joint_rgb_depth_ring6*): front RGB alone, NL depth views
    #     generated jointly. For the uniform ring and for the front-local + half-resolution variant:
    #     shapes, finiteness, the RGB i2v anchor kept, and the depth views actually feeding the RGB
    #     (opening the depth inter-camera gates changes the generated RGB).
    NL = 3
    Td, Hd, Wd = 2, 2, 4                           # depth front grid == the RGB grid (camera grid)
    for front_local, down in ((False, 1), (True, 2)):
        torch.manual_seed(0)
        dmodel = LTXVideoTransformer3DModel(
            in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
            num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
            num_layers=2, caption_channels=CAP,
        ).eval()
        patch_transformer_for_dual_branch(
            dmodel, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24,
            num_cameras_lidar=NL, lidar_inter_cam_neighbors=1,
            lidar_cross_attn_front_local_time=front_local, lidar_other_views_downsample=down)
        with torch.no_grad():
            for blk in list(dmodel.transformer_blocks) + list(dmodel.lidar_branch.transformer_blocks):
                blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
        L_r = Td * Hd * Wd
        L_d = L_r + (NL - 1) * Td * (Hd // down) * (Wd // down)
        rgb_lat_d = torch.randn(B, L_r, RGB_CH)
        rays_r_d = torch.randn(B, L_r, 6)
        rays_d = torch.randn(B, L_d, 6)
        raxel_d = torch.randn(B, L_r, RGB_CH)
        kw = dict(num_steps=3, guidance_scale=2.0, device=torch.device("cpu"), dtype=torch.float32,
                  num_cameras_lidar=NL, lidar_other_views_downsample=down)
        rgb_f, dep_f = generate_dual(
            dmodel, sched, "joint", rgb_lat_d, None, rays_r_d, rays_d, raxel_d,
            (Td, Hd, Wd), (Td, Hd, Wd), 12.0, pe, pm, pe, pm,
            generator=torch.Generator().manual_seed(5), **kw)
        assert rgb_f.shape == (B, L_r, RGB_CH) and dep_f.shape == (B, L_d, RGB_CH), \
            f"depth ring: shapes {tuple(rgb_f.shape)} / {tuple(dep_f.shape)}"
        assert torch.isfinite(rgb_f).all() and torch.isfinite(dep_f).all()
        assert torch.equal(rgb_f[:, :Hd * Wd], rgb_lat_d[:, :Hd * Wd]), "depth ring: RGB i2v anchor not kept"
        with torch.no_grad():
            for blk in dmodel.lidar_branch.transformer_blocks:
                blk.inter_cam_gate.bias.fill_(0.7)
        rgb_o, _ = generate_dual(
            dmodel, sched, "joint", rgb_lat_d, None, rays_r_d, rays_d, raxel_d,
            (Td, Hd, Wd), (Td, Hd, Wd), 12.0, pe, pm, pe, pm,
            generator=torch.Generator().manual_seed(5), **kw)
        assert not torch.allclose(rgb_f, rgb_o, atol=1e-5), "depth ring: the depth views do not reach the RGB"
        print(f"  depth ring (front_local={front_local}, downsample={down}): L_depth={L_d}, shapes + "
              "finite + RGB anchor kept, depth inter-cam gate reaches the RGB OK")

    # (6) The RGB ring with a LOCAL geometry (..._ring6_local): the six views, the inter-camera
    #     attention limited to the ring neighbours, and the inter-modal cross-attn limited to each
    #     camera's azimuth sector. End to end: shapes, finiteness, the per-view i2v anchors, and the
    #     fact that generation reproduces exactly what the checkpoint says it was trained with.
    from joli_pipeline.camera_sectors import RING_CAMERAS as _SELFCHECK_CAMS

    NR = 6
    torch.manual_seed(0)
    lmodel = LTXVideoTransformer3DModel(
        in_channels=RGB_CH, out_channels=RGB_CH, patch_size=1, patch_size_t=1,
        num_attention_heads=4, attention_head_dim=8, cross_attention_dim=32,
        num_layers=2, caption_channels=CAP,
    ).eval()
    patch_transformer_for_dual_branch(
        lmodel, inject_raxel=True, raxel_dim=RGB_CH, raxel_hidden_dim=32, raxel_shared_dim=24,
        num_cameras=NR, rgb_inter_cam_neighbors=1, camera_sector_cross_attn=True,
        cameras=_SELFCHECK_CAMS, lidar_latent_width=Wl, modality_drop_mode="cross_attn_identity")
    with torch.no_grad():
        for blk in list(lmodel.transformer_blocks) + list(lmodel.lidar_branch.transformer_blocks):
            blk.inter_cross_attn.to_out.weight.normal_(0, 0.05)
    L_rgb_lr = NR * L_cam
    rgb_lat_lr = torch.randn(B, L_rgb_lr, RGB_CH)
    rays_rgb_lr = torch.randn(B, L_rgb_lr, 6)
    raxel_lr = torch.randn(B, L_rgb_lr, RGB_CH)
    kw_lr = dict(num_steps=3, guidance_scale=2.0, device=torch.device("cpu"), dtype=torch.float32,
                 num_cameras=NR)
    rf_lr, _, crgb_lr, _ = _frozen_masks("joint", rgb_lat_lr, lidar_lat, B, L_rgb_lr, L_lidar, ff,
                                         torch.device("cpu"), torch.float32, n_cams=NR, l_cam=L_cam)
    rgb_lr, lid_lr = generate_dual(
        lmodel, sched, "joint", rgb_lat_lr, lidar_lat, rays_rgb_lr, rays_lidar, raxel_lr,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
        generator=torch.Generator().manual_seed(5), **kw_lr)
    assert rgb_lr.shape == (B, L_rgb_lr, RGB_CH) and lid_lr.shape == (B, L_lidar, RGB_CH)
    assert torch.isfinite(rgb_lr).all() and torch.isfinite(lid_lr).all()
    assert torch.allclose(rgb_lr[rf_lr], crgb_lr[rf_lr], atol=1e-4), "local ring: frozen anchors drifted"
    rgb_seeded, lid_seeded = generate_dual(
        lmodel, sched, "joint", rgb_lat_lr, lidar_lat, rays_rgb_lr, rays_lidar, raxel_lr,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
        generator=torch.Generator().manual_seed(5), num_cond_lidar_latent_frames=1,
        cfg_drop_cross_attn=True, **kw_lr)
    assert torch.allclose(lid_seeded[:, :Hl * Wl], lidar_lat[:, :Hl * Wl], atol=1e-4)
    assert torch.allclose(rgb_seeded[rf_lr], crgb_lr[rf_lr], atol=1e-4)
    assert torch.isfinite(lid_seeded).all() and torch.isfinite(rgb_seeded).all()
    # The restrictions must actually be in force: the same weights run unrestricted differ.
    lmodel._dual_rgb_inter_cam_neighbors = None
    lmodel._dual_camera_sector_cross_attn = False
    rgb_dense, _ = generate_dual(
        lmodel, sched, "joint", rgb_lat_lr, lidar_lat, rays_rgb_lr, rays_lidar, raxel_lr,
        (Tr, Hr, Wr), (Tl, Hl, Wl), 12.0, pe, pm, pe, pm,
        generator=torch.Generator().manual_seed(5), **kw_lr)
    assert not torch.allclose(rgb_lr, rgb_dense, atol=1e-5), \
        "local ring: restricting the attention changed nothing at generation time"
    print(f"  local ring (6 views, neighbours=1, camera sectors): L_rgb={L_rgb_lr}, finite + per-view "
          "anchors kept, and the restrictions reach the generated output OK")

    print("SELF-CHECK OK")


if __name__ == "__main__":
    if "--self_check" in sys.argv:
        _self_check()
    else:
        main()
