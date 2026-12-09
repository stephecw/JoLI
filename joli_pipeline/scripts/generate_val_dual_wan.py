"""Generate the nuScenes val clips with the Wan2.1-1.3B dual-branch RGB+LiDAR model (joint mode).

Wan counterpart of ``generate_val_dual.py`` for the ``..._cfg_cadrop`` recipe, kept lean on purpose
(one mode, one schedule): joint generation, i2v from the first RGB frame -> RGB video + LiDAR range
images. Same sampler as the LTX evaluation so only the backbone differs:

* ``linear_quadratic_schedule(50)`` sigmas (LTX shift 1), manual flow-matching Euler on both branches
  in lockstep (``noise_schedule='sync'``): ``x <- x + (s_next - s) * v``;
* i2v: the latent frame 0 of the RGB stream is the GT clip's (``latents_dir``), kept clean (t = 0) and
  re-pinned after every step; the LiDAR stream starts from pure noise;
* CFG on both streams, ``v = v_u + gs (v_c - v_u)``, batch ``[uncond ; cond]``: the cond half reads
  the clip caption, the uncond half the NEGATIVE prompt (umT5, ``conditions_umt5_special/negative.pt``)
  and, with ``--cfg_drop_cross_attn`` (default: the cfg_cadrop recipe), the RGB branch's inter-modal
  cross-attention towards LiDAR cut (``lidar_drop_mask``) — exactly the state trained;
* noise: ``--noise_seed_mode`` as in the LTX script (``shared`` = one realisation for every clip).

Outputs, identical in layout to the LTX script so the rest of ``eval_dual_pipeline.sh`` runs unchanged
(``--skip_generation``): ``<out_dir>/{stem}_generated.mp4`` (12 fps, float frames), ``{stem}_lidar.pt``
``{range_image (57, 3, 256, 1024), frame_indices, lidar_scale, stem}`` (validity binarised to +-1; the
64 decoded rows repeated x4, see ``wan_utils.decode_wan_lidar``), and the in-pipeline PSNR/SSIM block in
``metrics/<out_dir name>_results.txt``.

The model is cast ENTIRELY to bf16, as DeepSpeed's bf16 engine trained it (the diffusers fp32-kept
modules were bf16 at training time).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import time
import traceback
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT.parent / "LTX-Video-Trainer" / "src"))
from src.wan_dual_branch_patch import (  # noqa: E402
    build_wan_transformer, load_wan_dual_modules, patch_wan_for_dual_branch, tie_lidar_branch_frozen_base,
    unpack_wan_latents, wan_rgb_only_forward,
)

VAL_PRE = Path("data/nuscenes_clips/val/.precomputed")
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "ffn.net.2"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", default=None, help="training output_dir (checkpoints/ inside)")
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--lora_path", default=None)
    p.add_argument("--dual_modules_path", default=None)
    p.add_argument("--wan_ckpt", default=None, help="official Wan2.1-T2V-1.3B folder")
    p.add_argument("--lidar_vae_dir", default=None, help="fine-tuned Wan LiDAR VAE (save_pretrained dir)")
    p.add_argument("--precomputed", default=str(VAL_PRE))
    p.add_argument("--latents_dir", default="latents_wan_768x448")
    p.add_argument("--conditions_dir", default="conditions_umt5")
    p.add_argument("--raxel_dir", default="raxel_latents_wan_s50_768x448")
    p.add_argument("--ray_rgb_dir", default="ray_geom_rgb_wan_768x448")
    p.add_argument("--ray_lidar_dir", default="ray_geom_lidar_wan")
    p.add_argument("--negative_embeds", default=None, help="default <precomputed>/conditions_umt5_special/negative.pt")
    p.add_argument("--guidance_scale", type=float, default=1.5)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise_seed_mode", choices=["shared", "stem"], default="shared")
    p.add_argument("--cfg_drop_cross_attn", action=argparse.BooleanOptionalAction, default=None,
                   help="uncond half = RGB->LiDAR cross-attn cut (cfg_cadrop recipe). --no-cfg_drop_cross_attn = text-only CFG")
    p.add_argument("--cfg_no_first_frame", action=argparse.BooleanOptionalAction, default=None,
                   help="Re-noise the i2v anchor only on the uncond CFG half; requires guidance > 1 and training with first_frame_conditioning_p < 1")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--stems", nargs="*", default=None)
    p.add_argument("--fps_out", type=int, default=12)
    p.add_argument("--rgb_only", action="store_true", help="RGB branch only, no inter-modal attention; implies no LiDAR output")
    p.add_argument("--no_lidar_output", action="store_true")
    p.add_argument("--no_rgb_output", action="store_true", help="Keep joint denoising; skip RGB decode and metrics")
    p.add_argument("--no_psnr_ssim", action="store_true")
    p.add_argument("--clips_dir", default=None, help="GT mp4 dir for PSNR/SSIM (default: <precomputed>/..)")
    p.add_argument("--clip_classes_json", default=None)
    p.add_argument("--split", default="val")
    p.add_argument("--no_tie_frozen_base", action="store_true")
    p.add_argument("--self_check", action="store_true", help="CPU check with a tiny random model, then exit")
    args = p.parse_args(argv)
    if args.cfg_drop_cross_attn is None:
        args.cfg_drop_cross_attn = not args.rgb_only and args.guidance_scale > 1
    if args.cfg_no_first_frame is None:
        args.cfg_no_first_frame = args.guidance_scale > 1
    return args


def clip_noise_seed(stem: str, base_seed: int, mode: str) -> int:
    """Same function as ``generate_val_dual._clip_noise_seed`` (copied to avoid its LTX imports)."""
    if mode == "shared":
        return int(base_seed)
    h = int.from_bytes(hashlib.sha1(stem.encode("utf-8")).digest()[:8], "big")
    return (h ^ (int(base_seed) & 0xFFFFFFFFFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF


def master_sigmas(num_steps: int) -> torch.Tensor:
    """The LTX evaluation grid: linear_quadratic sigmas + a final 0 (FlowMatchEuler at shift 1)."""
    from ltxv_trainer.ltxv_pipeline import linear_quadratic_schedule

    return torch.cat([linear_quadratic_schedule(num_steps).float(), torch.zeros(1)])


# ------------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------------

def load_lora_into(transformer, lora_path: str | Path) -> int:
    """Load a trainer LoRA file (``transformer.``-prefixed peft keys) into an adapted model. Strict on
    the LoRA side: every lora_A/lora_B of the model must be filled, no unexpected key."""
    from safetensors.torch import load_file

    sd = load_file(str(lora_path))
    mapped = {}
    for k, v in sd.items():
        k = k.removeprefix("transformer.").removeprefix("module.")
        k = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        mapped[k] = v
    model_lora = {n for n, _ in transformer.named_parameters() if "lora_" in n}
    unexpected = sorted(set(mapped) - set(dict(transformer.named_parameters())))
    missing = sorted(model_lora - set(mapped))
    if unexpected or missing:
        raise KeyError(f"{lora_path}: unexpected {unexpected[:3]} (+{max(0, len(unexpected) - 3)}), "
                       f"missing {missing[:3]} (+{max(0, len(missing) - 3)})")
    transformer.load_state_dict(mapped, strict=False)
    return len(mapped)


def lora_rank_alpha(lora_path, run_dir):
    """Rank from the weights; alpha from the run's saved training_config.yaml (default = rank)."""
    from safetensors import safe_open

    with safe_open(str(lora_path), "pt") as f:
        k = next(k for k in f.keys() if "lora_A" in k)
        rank = int(f.get_slice(k).get_shape()[0])
    alpha, targets = rank, LORA_TARGETS
    cfg = Path(run_dir) / "training_config.yaml" if run_dir else None
    if cfg is not None and cfg.exists():
        import yaml

        class _Loader(yaml.SafeLoader):  # the trainer dumps tuples as !!python/tuple: read them as lists
            pass
        _Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda ld, node: ld.construct_sequence(node))
        # other python objects (e.g. the LtxvModelVersion enum of model_source): not needed here -> None
        _Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda ld, suffix, node: None)
        lo = (yaml.load(cfg.read_text(), Loader=_Loader) or {}).get("lora") or {}
        alpha, targets = lo.get("alpha", rank), lo.get("target_modules", targets)
        assert lo.get("rank", rank) == rank, f"rank {lo.get('rank')} in {cfg} != {rank} in {lora_path}"
    return rank, alpha, targets


def build_model(wan_ckpt, lora_path, dual_path, run_dir, device, tie=True, config_overrides=None,
                raxel_kwargs=None, *, _random_init_for_test=False):
    from peft import LoraConfig

    if not _random_init_for_test:
        from src.wan_utils import wan_ckpt_dir

        wan_ckpt = wan_ckpt_dir(wan_ckpt)
        if not (wan_ckpt / "diffusion_pytorch_model.safetensors").is_file():
            raise FileNotFoundError(f"Wan transformer weights missing in {wan_ckpt}")
    tr = build_wan_transformer(wan_ckpt, config_overrides=config_overrides, dtype=torch.bfloat16)
    patch_wan_for_dual_branch(tr, gradient_checkpointing=False, **(raxel_kwargs or {}))
    rank, alpha, targets = lora_rank_alpha(lora_path, run_dir)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets,
                              exclude_modules=r".*inter_cross_attn.*", init_lora_weights=True))
    n_lora = load_lora_into(tr, lora_path)
    n_dual = load_wan_dual_modules(tr, dual_path)
    tr = tr.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    if tie:
        tie_lidar_branch_frozen_base(tr)
    print(f"[model] Wan2.1 dual: LoRA r{rank}/a{alpha} {n_lora} tensors, dual modules {n_dual} tensors "
          f"({dual_path}), bf16 on {device}", flush=True)
    return tr


# ------------------------------------------------------------------------------------------------
# Sampler
# ------------------------------------------------------------------------------------------------

@torch.no_grad()
def generate_joint(tr, clean_rgb, prompt, neg, rays_r, rays_l, raxel, grid_r, grid_l, noise_r, noise_l,
                   master, guidance_scale, cfg_drop_cross_attn, autocast=True, rgb_only=False,
                   cfg_no_first_frame=False):
    """Joint i2v sampler. Inputs are batched ``(B, L, C)`` on the model device. Returns (rgb, lidar)."""
    B = clean_rgb.shape[0]
    T_r, h_r, w_r = grid_r
    T_l = grid_l[0]
    dev = clean_rgb.device
    frozen = torch.zeros(B, clean_rgb.shape[1], dtype=torch.bool, device=dev)
    frozen[:, : h_r * w_r] = True                                   # latent frame 0 = the GT first frame
    rgb = torch.where(frozen[..., None], clean_rgb.float(), noise_r.float())
    lidar = noise_l.float()
    do_cfg = guidance_scale is not None and guidance_scale > 1.0
    if cfg_no_first_frame and not do_cfg:
        raise ValueError("cfg_no_first_frame requires guidance_scale > 1")
    if do_cfg:  # loop-invariant CFG duplicates, built once
        ehs = torch.cat([neg.expand(B, -1, -1), prompt], 0)
        rr, rl, rx = torch.cat([rays_r, rays_r]), torch.cat([rays_l, rays_l]), torch.cat([raxel, raxel])
        ldm = (torch.cat([torch.ones(B, dtype=torch.bool, device=dev), torch.zeros(B, dtype=torch.bool, device=dev)])
               if cfg_drop_cross_attn else None)
    else:
        ehs, rr, rl, rx, ldm = prompt, rays_r, rays_l, raxel, None
    n = 2 if do_cfg else 1
    for k in range(len(master) - 1):
        s, s_next = float(master[k]), float(master[k + 1])
        t_r = torch.full((B * n, T_r), s * 1000.0, device=dev)
        t_r[:, 0] = 0.0                                              # the clean i2v frame
        t_l = torch.full((B * n, T_l), s * 1000.0, device=dev)
        hr = torch.cat([rgb, rgb]) if do_cfg else rgb
        if cfg_no_first_frame:
            # Same no-i2v training regime as LTX: noisy anchor and live timestep
            # on the negative half; the conditional/output anchor stays clean.
            rgb_u = torch.where(frozen[..., None],
                                (1.0 - s) * clean_rgb.float() + s * noise_r.float(), rgb)
            hr = torch.cat([rgb_u, rgb])
            t_r[:B, 0] = s * 1000.0
        hl = torch.cat([lidar, lidar]) if do_cfg else lidar
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=autocast and dev.type == "cuda"):
            if rgb_only:
                v_r = wan_rgb_only_forward(tr, hr, ehs, t_r, grid_r, rx)
                v_l = torch.zeros_like(hl)
            else:
                v_r, v_l = tr(hr, hl, ehs, t_r, t_l, rr, rl, grid_r, grid_l, raxel_context=rx, lidar_drop_mask=ldm)
        v_r, v_l = v_r.float(), v_l.float()
        if do_cfg:
            vu_r, vc_r = v_r.chunk(2)
            vu_l, vc_l = v_l.chunk(2)
            v_r = vu_r + guidance_scale * (vc_r - vu_r)
            v_l = vu_l + guidance_scale * (vc_l - vu_l)
        rgb = torch.where(frozen[..., None], clean_rgb.float(), rgb + (s_next - s) * v_r)
        lidar = lidar + (s_next - s) * v_l
    return rgb, lidar


# ------------------------------------------------------------------------------------------------

def _load(pre: Path, sub: str, stem: str):
    return torch.load(pre / sub / f"{stem}.pt", map_location="cpu", weights_only=True)


def main(argv=None):
    args = parse_args(argv)
    if args.self_check:
        return self_check()
    if args.cfg_no_first_frame and args.guidance_scale <= 1.0:
        raise ValueError("--cfg_no_first_frame requires --guidance_scale > 1")
    if args.rgb_only:
        args.no_lidar_output = True
    if args.no_rgb_output:
        if args.no_lidar_output:
            raise ValueError("At least one output modality is required")
        args.no_psnr_ssim = True
    from diffusers.utils import export_to_video
    from PIL import Image

    from src.wan_utils import decode_wan_lidar, load_wan_vae, wan_decode

    pre = Path(args.precomputed)
    lora_path = args.lora_path or f"{args.run_dir}/checkpoints/lora_weights_step_{args.step:05d}.safetensors"
    dual_path = args.dual_modules_path or f"{args.run_dir}/checkpoints/dual_branch_modules_step_{args.step:05d}.safetensors"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"[wan-gen {args.shard_id}/{args.num_shards}]"

    # `--stems` given but empty (e.g. a `$STEMS` that expanded to nothing) must not fall back to the whole val
    if args.stems is not None and not args.stems:
        sys.exit(f"{tag} --stems was passed with no stem: refusing to fall back to every clip")
    stems = args.stems or sorted(p.stem for p in (pre / args.latents_dir).glob("*.pt") if not p.stem.endswith("_fliph"))
    stems = stems[args.shard_id::args.num_shards]
    if args.limit:
        stems = stems[: args.limit]
    if args.skip_existing:
        stems = [s for s in stems if not ((args.no_rgb_output or (out_dir / f"{s}_generated.mp4").exists())
                                         and (args.no_lidar_output or (out_dir / f"{s}_lidar.pt").exists()))]
    print(f"{tag} {len(stems)} clips -> {out_dir} (gs {args.guidance_scale}, {args.num_inference_steps} steps, "
          f"cfg_drop_cross_attn {args.cfg_drop_cross_attn}, cfg_no_first_frame {args.cfg_no_first_frame}, "
          f"noise {args.noise_seed_mode})", flush=True)
    if not stems:
        return

    tr = build_model(args.wan_ckpt, lora_path, dual_path, args.run_dir, device, tie=not args.no_tie_frozen_base)
    vae = None if args.no_rgb_output else load_wan_vae(None, ckpt_dir=args.wan_ckpt, dtype=torch.float32, device=device)
    lidar_vae = None
    if not args.no_lidar_output:
        assert args.lidar_vae_dir, "--lidar_vae_dir (the fine-tuned Wan LiDAR VAE) is required unless --no_lidar_output"
        lidar_vae = load_wan_vae(args.lidar_vae_dir, ckpt_dir=args.wan_ckpt, dtype=torch.float32, device=device)
        assert getattr(lidar_vae, "_circular_width", False), f"{args.lidar_vae_dir}: no circular_width marker"
    neg = torch.load(args.negative_embeds or pre / f"{args.conditions_dir}_special" / "negative.pt",
                     map_location="cpu", weights_only=True)
    print(f"{tag} negative prompt: {neg.get('prompt', '?')!r} ({neg['seq_len']} tokens)", flush=True)
    neg = neg["prompt_embeds"][None].to(device, torch.bfloat16)
    master = master_sigmas(args.num_inference_steps)

    acc = None
    if not args.no_psnr_ssim:
        from _psnr_ssim import PSNRSSIMAccumulator

        clips_dir = Path(args.clips_dir) if args.clips_dir else pre.parent
        metrics = REPO_ROOT / "metrics"
        metrics.mkdir(exist_ok=True)
        acc_kwargs = dict(device=device, run_name=out_dir.name, gen_dir=out_dir,
                          # one file per shard: PSNRSSIMAccumulator.finalize REPLACES the in-pipeline block,
                          # so concurrent shards writing one file would keep only the last shard's clips
                          results_path=metrics / (f"{out_dir.name}_results.txt" if args.num_shards == 1
                                                  else f"{out_dir.name}_results_shard{args.shard_id}.txt"),
                          clip_classes_json=Path(args.clip_classes_json) if args.clip_classes_json else None,
                          split=args.split)

    errors, t0 = [], time.time()
    for i in range(0, len(stems), args.batch_size):
        todo = stems[i: i + args.batch_size]
        try:
            lat = [_load(pre, args.latents_dir, s) for s in todo]
            grid_r = (lat[0]["num_frames"], lat[0]["height"], lat[0]["width"])
            rl_meta = _load(pre, args.ray_lidar_dir, todo[0])
            grid_l = (rl_meta["num_frames"], rl_meta["height"], rl_meta["width"])
            stack = lambda sub, key: torch.stack([_load(pre, sub, s)[key] for s in todo]).to(device)  # noqa: E731
            clean = torch.stack([d["latents"] for d in lat]).to(device)
            prompt = stack(args.conditions_dir, "prompt_embeds").to(torch.bfloat16)
            rays_r, rays_l = stack(args.ray_rgb_dir, "rays").float(), stack(args.ray_lidar_dir, "rays").float()
            raxel = stack(args.raxel_dir, "latents")
            L_l = grid_l[0] * grid_l[1] * grid_l[2]
            noise_r, noise_l = [], []
            for s in todo:  # per-clip CPU generator: batch- and shard-invariant
                g = torch.Generator().manual_seed(clip_noise_seed(s, args.seed, args.noise_seed_mode))
                noise_r.append(torch.randn(clean.shape[1], clean.shape[2], generator=g))
                noise_l.append(torch.randn(L_l, clean.shape[2], generator=g))
            rgb, lidar = generate_joint(tr, clean, prompt, neg, rays_r, rays_l, raxel, grid_r, grid_l,
                                        torch.stack(noise_r).to(device), torch.stack(noise_l).to(device),
                                        master, args.guidance_scale, args.cfg_drop_cross_attn, rgb_only=args.rgb_only,
                                        cfg_no_first_frame=args.cfg_no_first_frame)
            for j, stem in enumerate(todo):
                if not args.no_rgb_output:
                    with torch.no_grad():
                        z = unpack_wan_latents(rgb[j: j + 1], *grid_r)
                        video = wan_decode(vae, z, clamp=True)[0]                  # (3, 57, H, W) in [-1, 1]
                    frames = ((video.float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).cpu().numpy()
                    export_to_video(list(frames), str(out_dir / f"{stem}_generated.mp4"), fps=args.fps_out)
                    if acc is None and not args.no_psnr_ssim:
                        acc = PSNRSSIMAccumulator(target_width=frames.shape[2], target_height=frames.shape[1], **acc_kwargs)
                    if acc is not None:
                        pil = [Image.fromarray((fr * 255.0).round().clip(0, 255).astype("uint8")) for fr in frames]
                        acc.update([stem], [pil], [clips_dir / f"{stem}.mp4"])
                if lidar_vae is not None:
                    rng = decode_wan_lidar(lidar_vae, lidar[j], grid_l, lidar_scale=1.0, binarize_validity=True)
                    tmp = out_dir / f"{stem}_lidar.pt.tmp"
                    torch.save({"range_image": rng.contiguous(), "frame_indices": list(range(rng.shape[0])),
                                "lidar_scale": 1.0, "stem": stem}, tmp)
                    tmp.replace(out_dir / f"{stem}_lidar.pt")
                print(f"{tag} {stem}: done ({(time.time() - t0) / (i + j + 1):.0f} s/clip)", flush=True)
            del rgb, lidar
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            errors += [f"{s}: {e}" for s in todo]
            print(f"{tag} [ERROR] {todo}: {e}\n{traceback.format_exc(limit=3)}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    if acc is not None:
        acc.finalize()
    if errors:
        (out_dir / f"errors_wan_shard{args.shard_id}.txt").write_text("\n".join(errors))
        print(f"{tag} [FATAL] {len(errors)}/{len(stems)} clips failed", file=sys.stderr)
        sys.exit(1)
    print(f"{tag} Done. {len(stems)} clips in {out_dir}", flush=True)


def self_check():
    """CPU: tiny random Wan, a trainer-format LoRA round trip, and the sampler's invariants."""
    import tempfile

    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    from src.wan_dual_branch_patch import save_wan_dual_modules

    torch.manual_seed(0)
    tiny = dict(num_attention_heads=2, attention_head_dim=32, text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2)
    rx = dict(raxel_dim=64, raxel_hidden_dim=32, raxel_shared_dim=16)
    with tempfile.TemporaryDirectory() as td:
        # a "trained" model: random LoRA + non-zero dual modules, saved in the trainer's formats
        m = build_wan_transformer(config_overrides=tiny, dtype=torch.float32)
        base_sd = {k: v.clone() for k, v in m.state_dict().items()}
        patch_wan_for_dual_branch(m, gradient_checkpointing=False, **rx)
        m.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=LORA_TARGETS,
                                 exclude_modules=r".*inter_cross_attn.*", init_lora_weights=True))
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n or "inter_cross_attn.to_out" in n or "proj_raxel_ada" in n:
                    p.normal_(0, 0.02)
        lp, dp = Path(td) / "lora_weights_step_00010.safetensors", Path(td) / "dual_branch_modules_step_00010.safetensors"
        save_file({f"transformer.{k}": v.contiguous() for k, v in get_peft_model_state_dict(m).items()}, str(lp))
        save_wan_dual_modules(m, dp)
        # rebuild from "official" base weights + the two files (as the CLI does)
        torch.save(base_sd, Path(td) / "base.pt")
        import src.wan_dual_branch_patch as wdp

        orig_build = wdp.build_wan_transformer

        def build_from_base(ckpt, config_overrides=None, dtype=torch.float32, device="cpu"):
            t = orig_build(None, config_overrides=config_overrides, dtype=torch.float32)
            t.load_state_dict(torch.load(Path(td) / "base.pt"))
            return t.to(dtype)
        globals()["build_wan_transformer"] = build_from_base
        try:
            g = build_model(None, lp, dp, None, torch.device("cpu"), config_overrides=tiny, raxel_kwargs=rx,
                            _random_init_for_test=True)
        finally:
            globals()["build_wan_transformer"] = orig_build
        ref = {n: p for n, p in m.named_parameters()}
        for n, p in g.named_parameters():
            if "lora_" in n or "inter_cross_attn" in n or "proj_raxel_ada" in n or "shared_raxel" in n:
                assert torch.equal(p.float(), ref[n].to(torch.bfloat16).float()), f"reload mismatch {n}"
        print("  [ok] trainer-format LoRA + dual modules reload exactly (bf16)")

        # sampler invariants
        B, grid_r, grid_l = 2, (3, 2, 3), (3, 1, 4)
        Lr, Ll = 18, 12
        clean = torch.randn(B, Lr, 64)
        args = (clean, torch.randn(B, 8, 32), torch.randn(1, 8, 32),
                torch.cat([torch.randn(B, Lr, 3), torch.nn.functional.normalize(torch.randn(B, Lr, 3), dim=-1)], -1),
                torch.cat([torch.randn(B, Ll, 3), torch.nn.functional.normalize(torch.randn(B, Ll, 3), dim=-1)], -1),
                torch.randn(B, Lr, 64), grid_r, grid_l, torch.randn(B, Lr, 64), torch.randn(B, Ll, 64))
        ms = master_sigmas(4)
        assert ms[0] == 1.0 and ms[-1] == 0.0 and torch.all(ms[:-1] >= ms[1:])
        r1, l1 = generate_joint(g, *args, ms, 2.0, True, autocast=False)
        r2, l2 = generate_joint(g, *args, ms, 2.0, False, autocast=False)
        assert torch.equal(r1[:, :6], clean[:, :6]), "the i2v frame moved"
        assert torch.isfinite(r1).all() and torch.isfinite(l1).all()
        assert not torch.allclose(r1, r2), "cfg_drop_cross_attn changed nothing"
        calls = []
        def spy_anchor(module, inputs):
            calls.append((inputs[0].detach().clone(), inputs[3].detach().clone()))
        hook = g.register_forward_pre_hook(spy_anchor)
        try:
            rf, lf = generate_joint(g, *args, ms, 1.5, True, autocast=False, cfg_no_first_frame=True)
        finally:
            hook.remove()
        assert len(calls) == len(ms) - 1
        for (hr, tr), sigma in zip(calls, ms[:-1]):
            torch.testing.assert_close(hr[B:, :6], clean[:, :6], rtol=0, atol=0)
            torch.testing.assert_close(hr[:B, :6],
                                       (1-float(sigma))*clean[:, :6] + float(sigma)*args[-2][:, :6])
            assert torch.equal(hr[:B, 6:], hr[B:, 6:])
            assert torch.all(tr[:B, 0] == float(sigma)*1000) and torch.all(tr[B:, 0] == 0)
            assert torch.equal(tr[:B, 1:], tr[B:, 1:])
        assert torch.equal(rf[:, :6], clean[:, :6])
        assert torch.isfinite(rf).all() and torch.isfinite(lf).all()
        r_plain, _ = generate_joint(g, *args, ms, 1.5, True, autocast=False)
        assert not torch.allclose(rf[:, 6:], r_plain[:, 6:]), "anchor CFG changed nothing"
        try:
            generate_joint(g, *args, ms, 1.0, True, autocast=False, cfg_no_first_frame=True)
        except ValueError:
            pass
        else:
            raise AssertionError("anchor CFG without guidance must fail")
        assert parse_args(["--cfg_no_first_frame"]).cfg_no_first_frame
        assert parse_args([]).cfg_no_first_frame
        assert not parse_args(["--no-cfg_no_first_frame"]).cfg_no_first_frame
        print("  [ok] first-frame CFG: noisy uncond anchor, live timestep, clean cond/output, GS guard")
        mask = torch.ones(B, dtype=torch.bool)
        tt = torch.ones(B, grid_r[0]) * 500
        with torch.no_grad():
            full, _ = g(clean, args[-1], args[1], tt, tt, args[3], args[4], grid_r, grid_l,
                        raxel_context=args[5], lidar_drop_mask=mask)
            only = wan_rgb_only_forward(g, clean, args[1], tt, grid_r, args[5])
        torch.testing.assert_close(full, only, rtol=0, atol=0)
        def forbidden(*a, **kw):
            raise AssertionError("RGB-only executed LiDAR/inter-modal attention")
        hooks = [blk.inter_cross_attn.register_forward_pre_hook(forbidden) for blk in g.blocks]
        hooks += [g.lidar_branch.patch_embedding.register_forward_pre_hook(forbidden)]
        r3, _ = generate_joint(g, *args, ms, 2.0, True, autocast=False, rgb_only=True)
        r4, _ = generate_joint(g, *args, ms, 2.0, False, autocast=False, rgb_only=True)
        for hook in hooks:
            hook.remove()
        assert torch.equal(r3, r4) and torch.equal(r3[:, :6], clean[:, :6])
        assert torch.isfinite(r3).all()
        print("  [ok] RGB-only: exact masked-dual equivalence, no inter-modal calls, frame 0 pinned")
        print(f"  [ok] sampler: frame 0 pinned, finite, cfg cross-attn cut active (master {len(ms)} sigmas)")
    print("GENERATE_VAL_DUAL_WAN SELF-CHECK PASSED")


if __name__ == "__main__":
    main()
