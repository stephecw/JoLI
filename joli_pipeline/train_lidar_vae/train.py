"""Fine-tune the LTX 0.9.5 VAE (encoder + decoder) on LiDAR range images.

Dedicated LiDAR VAE: the LiDAR branch gets its OWN latent space (the shared-VAE
invariant is dropped for LiDAR). The ``conv_out`` head is unchanged (3 linear
channels) — validity is therefore already a raw logit. Only the losses are new:
masked L1 (range/intensity) + BCEWithLogits (validity, dense, pos_weight≈0.38) +
a tiny KL (LTX uses uniform-variance latent reg, not a standard KL → keep it small).

Round-trips the VAE in its OWN native space (no transformer normalize/pack):
    posterior = vae.encode(x).latent_dist      # x: (B,3,T,256,1024), ~[-1,1]
    z         = posterior.sample()             # reparameterised (for KL)
    recon     = vae.decode(z, timestep=0)[0]   # raw 3-channel conv_out

Hyperparameters are CLI flags with sensible defaults; presets live in
``train_lidar_vae/config/*.yaml`` (load with ``--config``, CLI flags still override).

Launches on 1 GPU (single H100/A100) or N GPUs (Karolina) via Accelerate:
    python -m train_lidar_vae.train --config train_lidar_vae/config/default.yaml      # 1 GPU
    accelerate launch --multi_gpu --num_processes 8 -m train_lidar_vae.train ...      # 8 GPU

Multi-GPU is correct: the VAE round-trip + loss live inside ``VaeReconModule.forward``
so DDP all-reduces the gradients (calling ``vae.encode/.decode`` directly would not);
gradient accumulation uses per-micro-batch ``no_sync``. Effective batch =
``batch_size × gradient_accumulation_steps × num_processes``.

Inputs are precomputed pixel range images (``range_images_subdir``, read from DAF/scratch)
or built on the fly from raw ``.pcd.bin`` sweeps at ``--dataroot``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# The LTX VAE class + utils live in the trainer package's src.
TRAINER_SRC = REPO_ROOT.parent / "LTX-Video-Trainer" / "src"
if str(TRAINER_SRC) not in sys.path:
    sys.path.insert(0, str(TRAINER_SRC))

from src.range_image import RangeImageConfig  # noqa: E402
from src.vae_ckpt import check_resume_weights, vae_weights_fingerprint  # noqa: E402
from train_lidar_vae.dataset import RangeImageVaeDataset  # noqa: E402
from train_lidar_vae.eval_utils import evaluate_vae  # noqa: E402
from train_lidar_vae.losses import LidarVaeLossWeights, lidar_vae_loss  # noqa: E402

NUSCENES_CLIPS = Path("data/nuscenes_clips")
EXPECTED_VAE_ID = "Lightricks/LTX-Video-0.9.5"

DEFAULTS = {
    "train_lidar_json": NUSCENES_CLIPS / "train/nuscenes_clips_train_lidar.json",
    "val_lidar_json":   NUSCENES_CLIPS / "val/nuscenes_clips_val_lidar.json",
    "output_root":      REPO_ROOT / "outputs/lidar_vae",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None,
                   help="YAML config (e.g. train_lidar_vae/config/default.yaml). Its keys set the "
                        "argparse defaults, so any explicit CLI flag still overrides it. "
                        "Precedence: CLI > YAML > code defaults.")
    p.add_argument("--run_name", type=str, default="lidar_vae_v0")
    p.add_argument("--model_id", type=str, default=EXPECTED_VAE_ID,
                   help="HF id or local dir to load the VAE from (subfolder 'vae'). With --backbone wan: "
                        "'wan2.1' = the official Wan2.1 VAE (WAN_CKPT_DIR), else a fine-tuned save_pretrained dir.")
    p.add_argument("--backbone", choices=["ltx", "wan"], default="ltx",
                   help="ltx = LTX-Video 0.9.5 VAE (x32 spatial, 128 ch). wan = Wan2.1 VAE (x8 spatial, x4 "
                        "temporal, 16 ch): no grad checkpointing in diffusers, no torch.compile (chunked "
                        "feature cache), decode WITHOUT diffusers' [-1, 1] clamp (validity logit).")
    p.add_argument("--wan_ckpt", type=str, default=None,
                   help="Official Wan2.1-T2V-1.3B folder (Wan2.1_VAE.pth); default $WAN_CKPT_DIR or vid_gen/ckpts.")

    # Data
    p.add_argument("--train_lidar_json", type=Path, default=DEFAULTS["train_lidar_json"])
    p.add_argument("--val_lidar_json",   type=Path, default=DEFAULTS["val_lidar_json"])
    p.add_argument("--dataroot", type=str, default="data/nuscenes",
                   help="nuScenes root with raw .pcd.bin sweeps (on-the-fly mode only; "
                        "ignored when --range_images_subdir is set).")
    p.add_argument("--range_images_subdir", type=str, default=None,
                   help="Read precomputed pixel range images from <lidar_json dir>/.precomputed/"
                        "<subdir>/ (e.g. 'lidar_range_images') instead of building from raw sweeps. "
                        "Preferred on a node without the 217 GB of raw sweeps (reads from DAF).")
    p.add_argument("--num_frames", type=int, default=57,
                   help="Temporal frames per clip (8n+1 for LTX, 4n+1 for Wan); 57 = full clip. 17/9 = OOM fallbacks.")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width",  type=int, default=1024)
    p.add_argument("--min_range", type=float, default=1.0)
    p.add_argument("--range_clip_max", type=float, default=80.0)
    p.add_argument("--sentinel", type=float, default=-1.0)

    # Loss
    p.add_argument("--lambda_range",     type=float, default=1.0)
    p.add_argument("--lambda_intensity", type=float, default=1.0)
    p.add_argument("--lambda_validity",  type=float, default=1.0)
    p.add_argument("--pos_weight", type=float, default=0.38,
                   help="BCE pos_weight = n_empty/n_full (measured ≈ 0.38).")
    p.add_argument("--kl_weight", type=float, default=1e-6,
                   help="Tiny by design — LTX uses uniform-variance latent reg, not a standard KL.")
    p.add_argument("--dense_l1", action="store_true",
                   help="Use dense (unmasked) L1 on range/intensity (ablation).")

    # Optim
    p.add_argument("--batch_size", type=int, default=1,
                   help="Per-step clips (memory-bound by one full 57-frame clip through enc+dec).")
    p.add_argument("--gradient_accumulation_steps", type=int, default=1,
                   help="Micro-batches summed per optimizer step. Effective batch = "
                        "batch_size × this × num_processes. Use this to grow the effective batch "
                        "without more VRAM when batch_size is memory-limited.")
    p.add_argument("--lr", type=float, default=5e-5, help="Small, to preserve the prior.")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=1000,
                   help="LR warmup steps. A short warmup spiked total/KL at the LR peak.")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--no_grad_checkpointing", action="store_true")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False,
                   help="torch.compile the VAE encoder+decoder (Inductor). Conv-heavy pixel-space "
                        "enc/dec benefit from fusion; no attention so flash is irrelevant. Off by "
                        "default in code, on via karolina.yaml; pass --no-compile for an eager A/B baseline.")
    p.add_argument("--compile_mode", type=str, default="default",
                   choices=["default", "reduce-overhead", "max-autotune"],
                   help="Inductor mode. Keep 'default' under DDP: reduce-overhead/max-autotune enable "
                        "CUDA graphs which Inductor skips/degrades with DDP all-reduce.")
    p.add_argument("--circular_width", action=argparse.BooleanOptionalAction, default=False,
                   help="Circular (360°) padding on the azimuth/width axis for every spatial conv "
                        "(RangeLDM-style) — the LiDAR range image wraps at the 0°/360° seam. Height "
                        "(elevation) stays zero-padded. v2. Off in code, on via karolina_v2.yaml. "
                        "NOT saved in the weights → a marker is written and re-applied at decode/eval.")

    # Loop
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--val_interval", type=int, default=2000)
    p.add_argument("--no_final_val", action="store_true",
                   help="Skip the end-of-run FULL val (use for short memory/throughput probes).")
    p.add_argument("--ckpt_interval", type=int, default=5000)
    p.add_argument("--val_max_clips", type=int, default=100)
    p.add_argument("--rank0_timeout_min", type=int, default=180,
                   help="Fuse (minutes) on the barrier that makes the other ranks wait out a "
                        "rank-0-only section (validation, checkpoint write). Must exceed the FULL "
                        "end-of-run val. Runs on a separate gloo group, so training collectives "
                        "keep the default (short) NCCL watchdog.")

    # Misc
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path, default=None,
                   help="Checkpoint dir (step_NNNNNN/) to resume the OPTIMIZER + step from. The VAE "
                        "WEIGHTS come from --model_id: point BOTH at the same checkpoint "
                        "(--model_id <dir>/vae) — a mismatch is now rejected by the weight "
                        "fingerprint in train_state.pt. NOT restored: dataloader position and RNG "
                        "state, so the resumed segment re-shuffles from scratch.")
    p.add_argument("--output_root", type=Path, default=DEFAULTS["output_root"])
    p.add_argument("--wandb_project", type=str, default="joli_pipeline-lidar-vae")
    p.add_argument("--wandb_mode", type=str, default="online",
                   choices=["online", "offline", "disabled"])
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])

    # YAML config: its keys become the parser defaults (CLI flags still win).
    cfg_ns, _ = p.parse_known_args()
    if cfg_ns.config is not None:
        import yaml  # PyYAML ships with the trainer venv (used by the LTX configs)
        cfg = yaml.safe_load(Path(cfg_ns.config).read_text()) or {}
        known = {a.dest for a in p._actions}
        unknown = set(cfg) - known
        if unknown:
            raise SystemExit(f"unknown keys in {cfg_ns.config}: {sorted(unknown)} (valid: {sorted(known)})")
        p.set_defaults(**cfg)

    args = p.parse_args()
    # set_defaults bypasses argparse's type=Path, so coerce path-like values from YAML.
    for k in ("config", "train_lidar_json", "val_lidar_json", "output_root", "resume"):
        v = getattr(args, k)
        if isinstance(v, str):
            setattr(args, k, Path(v))
    return args


def get_lr(step: int, warmup: int, total_steps: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = min(max((step - warmup) / max(1, total_steps - warmup), 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr


def infinite_loader(loader):
    while True:
        yield from loader


class VaeReconModule(nn.Module):
    """Wraps the VAE round-trip + loss in a ``forward`` so DDP hooks fire.

    CRITICAL for multi-GPU: DDP only syncs gradients across ranks for params touched
    inside the wrapped module's ``forward``. Calling ``vae.encode/.decode`` directly
    (as a single-GPU loop would) bypasses that — the 8 ranks would train divergent
    copies and only rank 0's checkpoint would be saved. Here ``forward(x)`` does
    encode → sample → decode(t=0) → loss, so ``accelerator.backward(loss)`` triggers
    the all-reduce. Returns ``(loss, components)``; components are detached scalars.
    """

    def __init__(self, vae, weights: LidarVaeLossWeights, backbone: str = "ltx"):
        super().__init__()
        self.vae = vae
        self.weights = weights
        self.backbone = backbone

    def forward(self, x: torch.Tensor):
        posterior = self.vae.encode(x).latent_dist
        z = posterior.sample()
        if self.backbone == "wan":
            # diffusers' Wan decode clamps to [-1, 1]: it would cap the validity logit at sigmoid(1)
            # and zero its gradient outside. wan_decode_raw is the same loop without the clamp.
            from src.wan_utils import wan_decode_raw  # noqa: PLC0415
            recon = wan_decode_raw(self.vae, z)
        else:
            timestep = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
            recon = self.vae.decode(z, timestep, return_dict=False)[0]  # (B,3,T,H,W) raw
        return lidar_vae_loss(recon.float(), x.float(), posterior, self.weights)


def main() -> None:  # noqa: PLR0915
    args = parse_args()
    args.output_root = Path(args.output_root)
    from diffusers import AutoencoderKLLTXVideo  # heavy import, after arg parse

    accelerator = Accelerator(mixed_precision=args.mixed_precision)
    is_main = accelerator.is_main_process
    torch.manual_seed(args.seed + accelerator.process_index)

    run_dir = args.output_root / args.run_name
    ckpt_dir = run_dir / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "args.json").write_text(
            json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, indent=2)
        )
        eff_batch = args.batch_size * args.gradient_accumulation_steps * accelerator.num_processes
        print(f"[setup] run_dir={run_dir}  num_processes={accelerator.num_processes}  "
              f"mp={args.mixed_precision}")
        print(f"[setup] batch={args.batch_size} x accum={args.gradient_accumulation_steps} "
              f"x procs={accelerator.num_processes} = effective {eff_batch}")

    cfg = RangeImageConfig(H_up=args.height, W=args.width, min_range=args.min_range,
                           range_clip_max=args.range_clip_max, sentinel=args.sentinel)

    # Precomputed pixel range images: <split dir>/.precomputed/<subdir>/ (derived from the JSON path).
    def _ri_dir(json_path: Path) -> Path | None:
        if not args.range_images_subdir:
            return None
        return Path(json_path).parent / ".precomputed" / args.range_images_subdir

    t_factor = 4 if args.backbone == "wan" else 8
    train_ds = RangeImageVaeDataset(args.train_lidar_json, args.dataroot, num_frames=args.num_frames,
                                    cfg=cfg, range_images_dir=_ri_dir(args.train_lidar_json),
                                    random_window=True, return_meta=False, seed=args.seed,
                                    temporal_factor=t_factor)
    val_ds = RangeImageVaeDataset(args.val_lidar_json, args.dataroot, num_frames=args.num_frames,
                                  cfg=cfg, range_images_dir=_ri_dir(args.val_lidar_json),
                                  random_window=False, return_meta=False, seed=args.seed,
                                  temporal_factor=t_factor)
    if is_main:
        src = (f"precomputed:{args.range_images_subdir}" if args.range_images_subdir
               else f"on-the-fly:{args.dataroot}")
        print(f"[data] train clips={len(train_ds)}  val clips={len(val_ds)}  "
              f"T={args.num_frames} ({args.height}x{args.width})  source={src}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None, drop_last=True,
    )

    # VAE in fp32 (trainable); Accelerate autocasts the forward to bf16.
    if args.backbone == "wan":
        from src.wan_utils import load_wan_vae, patch_wan_vae_circular_width  # noqa: PLC0415
        # 'wan2.1' (or the LTX default id) = the official VAE; anything else = a fine-tuned dir whose
        # circular_width.json marker re-applies the circular padding (resume path).
        official = args.model_id in ("wan2.1", EXPECTED_VAE_ID)
        vae = load_wan_vae(None if official else args.model_id, ckpt_dir=args.wan_ckpt, dtype=torch.float32)
        assert int(vae.config.z_dim) == 16, f"not a Wan2.1 VAE? z_dim={vae.config.z_dim}"
        vae.train()
        vae.requires_grad_(True)
        if args.compile:
            raise SystemExit("--compile is not supported with --backbone wan (chunked encode/decode mutates a "
                             "feature cache list between calls): pass --no-compile")
        if is_main:
            print(f"[wan] VAE {'official Wan2.1' if official else args.model_id}; gradient checkpointing "
                  f"unavailable in diffusers' AutoencoderKLWan (--no_grad_checkpointing implied)")
    else:
        vae = AutoencoderKLLTXVideo.from_pretrained(args.model_id, subfolder="vae", torch_dtype=torch.float32)
        assert int(vae.latents_mean.numel()) == 128, f"not the LTX 0.9.5 VAE? C={int(vae.latents_mean.numel())}"
        vae.requires_grad_(True)
        vae.use_tiling = False  # full-clip encode/decode (small T) — clean gradients, no tiling seams
        if not args.no_grad_checkpointing:
            vae.enable_gradient_checkpointing()  # diffusers uses use_reentrant=False -> DDP-safe
    if args.circular_width and args.backbone == "wan":
        n_circ = patch_wan_vae_circular_width(vae)  # idempotent: a marker-loaded VAE already has it
        if is_main:
            print(f"[circular] Wan VAE: {n_circ} padding sites -> circular width (azimuth)")
    elif args.circular_width:
        # v2: circular WIDTH (azimuth) padding on every spatial conv — BEFORE compile/prepare so
        # Dynamo traces the patched forward and DDP/grad-ckpt see it. Code-level (not in weights);
        # save_ckpt writes a marker so decode/eval re-applies it. See src/ltx_circular_conv.py.
        from src.ltx_circular_conv import patch_vae_circular_width  # noqa: PLC0415
        n_circ = patch_vae_circular_width(vae)
        if is_main:
            print(f"[circular] patched {n_circ} convs → circular width (azimuth) padding")
    if args.compile:
        # Compile-outer / checkpoint-inner: dynamo traces the (use_reentrant=False) grad-ckpt
        # natively. encode/decode keep their use_tiling/use_slicing branches OUTSIDE the compiled
        # encoder/decoder forward, so no data-dependent breaks (use_tiling already False above).
        # Params are SHARED with _orig_mod, so the optimizer (vae.parameters(), below) + resume stay
        # valid; save_ckpt swaps _orig_mod back so checkpoints have clean keys (no '_orig_mod.').
        torch._dynamo.config.inline_inbuilt_nn_modules = True  # mirror trainer.py _compile_transformer
        torch._dynamo.config.cache_size_limit = 128
        vae.encoder = torch.compile(vae.encoder, mode=args.compile_mode)
        vae.decoder = torch.compile(vae.decoder, mode=args.compile_mode)
        if is_main:
            print(f"[compile] torch.compile(vae.encoder, vae.decoder) mode={args.compile_mode} "
                  f"(first log window includes one-time compile)")

    weights = LidarVaeLossWeights(
        lambda_range=args.lambda_range, lambda_intensity=args.lambda_intensity,
        lambda_validity=args.lambda_validity, kl_weight=args.kl_weight,
        pos_weight=args.pos_weight, mask_l1=not args.dense_l1,
    )
    model = VaeReconModule(vae, weights, backbone=args.backbone)  # forward wrapper so DDP syncs grads
    optimizer = torch.optim.AdamW(vae.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  weight_decay=args.weight_decay)

    start_step = 0
    if args.resume is not None:
        state = torch.load(str(Path(args.resume) / "train_state.pt"), map_location="cpu", weights_only=False)
        # The weights come from --model_id, NOT from --resume. Refuse the combination where the two
        # disagree: without this, forgetting to move --model_id to the checkpoint restarts from the
        # pretrained VAE with a warm AdamW, silently, for a whole run.
        check_resume_weights(state, vae, args.resume, args.model_id)
        optimizer.load_state_dict(state["optim"])
        start_step = int(state.get("step", 0))
        if is_main:
            print(f"[resume] optimizer @ step {start_step} (VAE weights via --model_id {args.model_id})")

    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    train_iter = infinite_loader(train_loader)

    if is_main and args.wandb_mode != "disabled":
        import wandb
        wandb.init(project=args.wandb_project, name=args.run_name, mode=args.wandb_mode,
                   config={**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                           "num_processes": accelerator.num_processes,
                           "train_size": len(train_ds), "val_size": len(val_ds)})
    else:
        class _NoWandb:
            def log(self, *a, **k): pass
            def finish(self): pass
        wandb = _NoWandb()

    # Validation and checkpoint writing run on rank 0 ALONE while the other ranks have nothing to
    # do. They must wait — and a plain accelerator.wait_for_everyone() is the wrong tool for that:
    # it barriers on the NCCL group, whose watchdog (~10 min) would abort the job on any val longer
    # than that. So the wait goes through a gloo group with an explicit long fuse. gloo is CPU-side,
    # so no NCCL collective is in flight while the ranks sit here and nothing can trip the watchdog;
    # training collectives keep the default short timeout and still fail fast on a genuine hang.
    long_pg = None
    if torch.distributed.is_available() and torch.distributed.is_initialized() \
            and accelerator.num_processes > 1:
        long_pg = torch.distributed.new_group(
            backend="gloo", timeout=timedelta(minutes=args.rank0_timeout_min))

    def wait_out_rank0() -> None:
        """Barrier framing a rank-0-only section. Call from EVERY rank, both BEFORE and AFTER it.

        The trailing call is the load-bearing one: without it the other ranks fell straight back
        into the training loop and blocked on the next backward's all-reduce (NCCL watchdog -> job
        dies if val was slow), and after the FINAL val they instead ran off the end of main() and
        tore the process group down under rank 0 while it was still validating.
        """
        if long_pg is not None:
            torch.distributed.barrier(group=long_pg)

    def save_ckpt(step: int) -> Path | None:
        wait_out_rank0()
        d = None
        if is_main:
            d = ckpt_dir / f"step_{step:06d}"
            d.mkdir(parents=True, exist_ok=True)
            # torch.compile wraps encoder/decoder in OptimizedModule -> state_dict keys gain an
            # '_orig_mod.' infix that breaks a clean reload. Swap the originals back (params are
            # shared) for the save, then restore. hasattr guard => no-op when --compile is off.
            bare_vae = accelerator.unwrap_model(model).vae  # unwrap strips DDP only (non-recursive)
            enc, dec = bare_vae.encoder, bare_vae.decoder
            if hasattr(enc, "_orig_mod"):
                bare_vae.encoder = enc._orig_mod
            if hasattr(dec, "_orig_mod"):
                bare_vae.decoder = dec._orig_mod
            try:
                bare_vae.save_pretrained(d / "vae")  # drop-in for eval/inference (clean keys)
            finally:
                bare_vae.encoder, bare_vae.decoder = enc, dec  # restore compiled wrappers
            if args.circular_width and args.backbone == "wan":
                # Wan marker (adds backbone: wan2.1), read by src.wan_utils.load_wan_vae.
                from src.wan_utils import write_circular_marker  # noqa: PLC0415
                write_circular_marker(d / "vae")
            elif args.circular_width:
                # Mark this as a circular-width (v2) VAE: the patch is code-level (not in the
                # weights), so decode/eval must re-apply it.
                # maybe_patch_vae_circular_from_marker reads this.
                (d / "vae" / "circular_width.json").write_text(json.dumps({"circular_width": True}))
            # Fingerprint of the weights this optimizer state belongs to — computed AFTER the
            # _orig_mod swap above so it matches what a non-compiled resume will see. The resume
            # path asserts on it; see src/vae_ckpt.py.
            torch.save({"optim": optimizer.state_dict(), "step": step,
                        "vae_fingerprint": vae_weights_fingerprint(bare_vae)},
                       d / "train_state.pt")
        wait_out_rank0()
        return d

    def run_val(step: int, max_clips: int | None) -> None:
        wait_out_rank0()
        if is_main:
            bare = accelerator.unwrap_model(model).vae.eval()
            t0 = time.time()
            m = evaluate_vae(bare, val_ds, accelerator.device, max_clips=max_clips,
                             autocast_dtype=torch.bfloat16, cfg=cfg)
            bare.train()
            m["val_seconds"] = time.time() - t0
            wandb.log({f"val/{k}": v for k, v in m.items()}, step=step)
            print(f"[val {step}] n={m['n_clips']} P={m['mask_precision']:.3f} "
                  f"R={m['mask_recall']:.3f} "
                  f"F1={m['mask_f1']:.3f} predfull={m['mask_pred_full_frac']:.3f} "
                  f"chamfer={m['recon_chamfer_median_m']:.3f}m Tiou={m['temporal_mask_iou']:.3f} "
                  f"seam={m['seam_mask_agreement']:.3f} ({m['val_seconds']:.0f}s)", flush=True)
        wait_out_rank0()

    ga = max(1, args.gradient_accumulation_steps)
    model.train()
    t_log = time.time()
    running = {}
    for step in range(start_step, args.steps):
        set_lr(optimizer, get_lr(step, args.warmup, args.steps, args.lr))
        optimizer.zero_grad(set_to_none=True)

        # Gradient accumulation: sum ga micro-batches into one optimizer step. `step` stays
        # = one optimizer update (clean LR/val/ckpt semantics). DDP all-reduces only on the
        # LAST micro-batch (no_sync on the earlier ones) so accumulation is correct + cheap.
        step_comps: dict[str, float] = {}
        comp_keys: list[str] | None = None
        for micro in range(ga):
            x = next(train_iter)  # (B, 3, T, H, W) fp32
            sync_ctx = contextlib.nullcontext() if micro == ga - 1 else accelerator.no_sync(model)
            with sync_ctx:
                with accelerator.autocast():
                    # non_blocking: the loader is pin_memory=True, so the H2D copy of a
                    # (B,3,57,256,1024) fp32 clip (~180 MB each) overlaps the previous step's compute.
                    loss, comps = model(x.to(accelerator.device, non_blocking=True))  # encode->decode->loss
                accelerator.backward(loss / ga)  # /ga => grads = mean over the effective batch
            # ONE collective + ONE host sync per micro-step instead of one per loss component:
            # stack the components, gather the stack, average per component. accelerator.gather
            # concatenates rank-major, so the (num_processes, n_comps) view puts ranks on dim 0 —
            # the mean over dim 0 is the same per-component mean over the same ranks as before.
            if comp_keys is None:
                comp_keys = list(comps)  # stable insertion order, identical on every rank
            packed = torch.stack([comps[k].detach() for k in comp_keys])  # (n_comps,)
            means = accelerator.gather(packed).view(-1, len(comp_keys)).mean(0).tolist()
            for k, v in zip(comp_keys, means):
                step_comps[k] = step_comps.get(k, 0.0) + v / ga

        grad_norm = None
        if args.grad_clip > 0:
            grad_norm = accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # Accumulate on rank 0 ONLY — `running` is reset in the is_main log block below, so
        # accumulating everywhere left the other ranks growing a dict nobody ever reads or clears
        # for the whole run. Numerically free either way: `step_comps` holds already-gathered
        # means, identical on every rank.
        if is_main:
            for k, v in step_comps.items():
                running[k] = running.get(k, 0.0) + v
            running["_n"] = running.get("_n", 0) + 1

        if is_main and (step + 1) % args.log_interval == 0:
            n = running.pop("_n")
            avg = {k: running[k] / n for k in running}
            dt = time.time() - t_log
            log = {f"train/{k}": avg[k] for k in avg}
            log["train/lr"] = get_lr(step, args.warmup, args.steps, args.lr)
            # NB: with --compile, the FIRST window includes one-time trace+build -> low sps here only.
            log["train/steps_per_sec"] = args.log_interval / max(dt, 1e-6)
            if grad_norm is not None:
                log["train/grad_norm"] = float(grad_norm)
            wandb.log(log, step=step + 1)
            print(f"[step {step+1:>6d}] total={avg['total']:.4f} l1r={avg['l1_range']:.4f} "
                  f"l1i={avg['l1_intensity']:.4f} bce={avg['bce_validity']:.4f} kl={avg['kl']:.3e} "
                  f"lr={log['train/lr']:.2e} sps={log['train/steps_per_sec']:.2f} "
                  f"peak_mem={torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0:.1f}G",
                  flush=True)
            running = {}
            t_log = time.time()

        if (step + 1) % args.val_interval == 0:
            run_val(step + 1, args.val_max_clips)
        if (step + 1) % args.ckpt_interval == 0:
            d = save_ckpt(step + 1)
            if is_main:
                print(f"[ckpt] {d}", flush=True)

    final = save_ckpt(args.steps)
    if is_main:
        print(f"[ckpt final] {final}")
    if not args.no_final_val:
        if is_main:
            print("[val final] full val ...")
        run_val(args.steps, None)
    if is_main:
        print(f"[done] {run_dir}")
        wandb.finish()  # flush/finalize (esp. offline runs, for a clean `wandb sync`)


if __name__ == "__main__":
    main()
