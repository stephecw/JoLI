# Modified for JoLI from Lightricks/LTX-Video-Trainer (Apache-2.0).

import csv
import hashlib
import json
import math
import os  # noqa: I001
import time
import warnings
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Callable, Optional
from unittest.mock import MagicMock

import rich
import torch
import wandb
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers.utils import export_to_video
from peft import LoraConfig, get_peft_model_state_dict
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper
from pydantic import BaseModel
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Group,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    ConstantLR,
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    LRScheduler,
    PolynomialLR,
    SequentialLR,
    StepLR,
)
from torch.utils.data import DataLoader, RandomSampler, Sampler, WeightedRandomSampler
from torchvision.transforms import functional as F  # noqa: N812


from ltxv_trainer import logger
from ltxv_trainer.config import LtxvTrainerConfig
from ltxv_trainer.datasets import MultiCamPrecomputedDataset, MultiRootPrecomputedDataset, PrecomputedDataset
from ltxv_trainer.hf_hub_utils import push_to_hub
from ltxv_trainer.model_loader import load_ltxv_components
from ltxv_trainer.ltxv_pipeline import LTXConditionPipeline
from ltxv_trainer.ltxv_utils import encode_prompt

from ltxv_trainer.quantization import quantize_model
from ltxv_trainer.timestep_samplers import SAMPLERS
from ltxv_trainer.training_strategies import get_training_strategy
from ltxv_trainer.utils import get_peak_gpu_memory_gb, open_image_as_srgb, convert_checkpoint
from ltxv_trainer.video_utils import read_video


# Disable irrelevant warnings from transformers
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Silence bitsandbytes warnings about casting
warnings.filterwarnings(
    "ignore", message="MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization"
)

# Disable progress bars if not main process
IS_MAIN_PROCESS = os.environ.get("LOCAL_RANK", "0") == "0"
if not IS_MAIN_PROCESS:
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()

StepCallback = Callable[[int, int, list[Path]], None]  # (step, total, list[sampled_video_path]) -> None

COMPILE_WARMUP_STEPS = 5


class ResumableSampler(Sampler[int]):
    """Wraps a training sampler so a segmented resume CONTINUES the data order instead of
    replaying it from the dataset's start.

    Why it exists: on a resume the trainer re-runs ``set_seed(cfg.seed)`` and rebuilds the
    dataloader from scratch, so the sampler starts over at epoch 0 — a 25000->30000 resume
    re-trains on exactly the batches of steps 0->5000. Measured on ``..._vae_v2_seed42``
    (see errors.md); 1/6 of that run was spent on already-seen data while the uninterrupted
    reference saw fresh samples.

    :meth:`fast_forward` replays the epochs the earlier segment consumed and rotates into the
    current one:

    * **epoch count is exact** — epochs are burnt by actually iterating the base sampler, so the
      generator lands on the right state whatever the sampler consumes internally. (Do NOT
      hand-roll this as one ``randperm`` per epoch: PyTorch's ``RandomSampler.__iter__`` draws
      **two** — the second is sliced to empty when ``num_samples == len(dataset)`` — so a
      hand-rolled skip would land on the wrong stream.)
    * **intra-epoch offset is approximate** — a *rotation* of the current epoch's order by the
      number of samples already consumed. Rotating (rather than truncating) keeps ``__len__``
      constant, so the DataLoader's batch count, accelerate's ``BatchSamplerShard`` and the LR
      schedule sizing are all untouched. The cost is that the rotated-out head is re-shown at
      the tail of that one epoch; ``even_batches`` sharding also makes the offset off by a few
      samples. Neither matters for the point of the fix — not replaying the run's first steps.

    ``.generator`` is delegated to the base sampler because accelerate's ``prepare_data_loader``
    detects it by ``hasattr`` (data_loader.py:1103) and uses it to broadcast rank-0's RNG state
    each epoch. Keeping that hook alive preserves today's cross-rank behaviour; the fast-forward
    is a pure function of (seed, resume step), so every rank computes the same state anyway.
    """

    def __init__(self, base: Sampler[int]) -> None:
        self._base = base
        self._rotate = 0

    @property
    def generator(self) -> torch.Generator | None:
        return getattr(self._base, "generator", None)

    @generator.setter
    def generator(self, value: torch.Generator | None) -> None:
        self._base.generator = value  # type: ignore[attr-defined]

    def fast_forward(self, epochs: int, samples: int) -> None:
        """Burn ``epochs`` full passes of the base sampler, then rotate the next one by ``samples``."""
        for _ in range(max(0, epochs)):
            for _ in self._base:  # burning the generator IS the point
                pass
        self._rotate = max(0, samples) % max(1, len(self))

    def __iter__(self):
        order = list(self._base)
        if self._rotate:
            k, self._rotate = self._rotate % max(1, len(order)), 0
            order = order[k:] + order[:k]
        return iter(order)

    def __len__(self) -> int:
        return len(self._base)  # type: ignore[arg-type]


class TrainingStats(BaseModel):
    """Statistics collected during training"""

    total_time_seconds: float
    compilation_time_seconds: Optional[float]  # Only if compile_with_inductor=True
    training_time: float
    steps_per_second: float
    samples_per_second: float
    peak_gpu_memory_gb: float
    global_batch_size: int
    num_processes: int


class _InertComponent(nn.Module):
    """Stand-in for the VAE / text encoder of a Wan run (never called: training reads precomputed latents
    and conditions). A parameter-free module, so prepare()/.to()/requires_grad_() stay no-ops."""

    def forward(self, *args, **kwargs):  # noqa: ARG002
        raise RuntimeError("the Wan backbone run has no VAE / text encoder loaded in the trainer")

class LtxvTrainer:
    def __init__(self, trainer_config: LtxvTrainerConfig) -> None:
        self._config = trainer_config
        self._print_config(trainer_config)
        self._setup_accelerator()
        self._load_models()
        self._last_fm_loss: Tensor | None = None
        self._last_loss_rgb: Tensor | None = None  # joint RGB+raxel / dual-branch: RGB flow-matching loss
        self._last_loss_raxel: Tensor | None = None  # joint RGB+raxel: raxel flow-matching loss
        self._last_loss_lidar: Tensor | None = None  # dual-branch RGB+LiDAR: LiDAR flow-matching loss
        self._last_cfg_uncond_frac: Tensor | None = None  # dual-branch: realised joint CFG-uncond fraction
        self._weight_ema = None                         # ShardedWeightEMA | None
        self._ema_replica_checked = False               # post-step replication gate already run?
        self._maybe_patch_transformer_for_dual_branch()
        self._compile_transformer()
        self._collect_trainable_params()
        self._load_checkpoint()
        self._prepare_models_for_training()
        self._dataset = None
        self._global_step = -1
        self._lbd_start_step = 0  # resume-stable base for the per-opt-step LiDAR-branch-drop RNG
        self._drop_lidar_this_step = False  # set per optimizer step by _decide_lidar_branch_drop
        self._checkpoint_paths = []
        self._init_wandb()
        self._training_strategy = get_training_strategy(self._config.conditioning)
        # Wan backbone: the joint strategy builds the Wan forward kwargs (packed tokens, per-frame t).
        self._training_strategy.backbone = self._config.model.backbone
        self._maybe_setup_cfg_uncond()

    def train(  # noqa: PLR0912, PLR0915
        self,
        disable_progress_bars: bool = False,
        step_callback: StepCallback | None = None,
    ) -> tuple[Path, TrainingStats]:
        """
        Start the training process.
        Returns:
            Tuple of (saved_model_path, training_stats)
        """
        device = self._accelerator.device
        cfg = self._config

        train_start_time = time.time()
        self._step_times: list[float] = []
        # Wall-clock deadline (epoch seconds), set by the job script from its SLURM walltime minus a
        # margin. Without it, SLURM kills the job at the limit and EVERYTHING since the last scheduled
        # checkpoint is lost — up to 40 h on a 48 h ring6 segment. With it, the loop stops itself,
        # writes weights + optimizer, and exits 0 so the chained job resumes from there.
        _deadline = float(os.environ.get("LTXV_TRAIN_DEADLINE", 0) or 0)
        _deadline_hit = False
        if _deadline:
            logger.info(
                f"Wall-clock deadline set: stopping and checkpointing in "
                f"{(_deadline - time.time()) / 3600:.2f} h (LTXV_TRAIN_DEADLINE)")

        # Use the same seed for all processes and ensure deterministic operations
        set_seed(cfg.seed)
        logger.debug(f"Process {self._accelerator.process_index} using seed: {cfg.seed}")

        if cfg.model.training_mode == "lora" and not cfg.model.load_checkpoint:
            self._init_lora_weights()

        self._init_optimizer()
        self._init_dataloader()
        if self._deepspeed_enabled:
            # Single joint prepare(model, optimizer, scheduler, dataloader) for DeepSpeed + the tie.
            # Must run before iterating the dataloader (it is replaced by the prepared one here).
            self._prepare_deepspeed_jointly()
        # Skip what an earlier segment already consumed, so a 25000->30000 resume does not re-train
        # on the batches of steps 0->5000. After prepare (needs the sharded len), before iter().
        self._advance_sampler_for_resume()
        data_iter = iter(self._dataloader)
        self._init_timestep_sampler()

        # Segmented resume: restore AdamW moments (all ranks; ZeRO shards are per-rank) now that the
        # optimizer is built + prepared. No-op on a fresh run or if no matching state is found.
        self._load_optimizer_state()

        # Synchronize all processes after initialization
        self._accelerator.wait_for_everyone()

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

        # Save the training configuration as YAML
        self._save_config()

        logger.info("Starting training...")

        # Create progress columns with simplified styling
        if disable_progress_bars or not IS_MAIN_PROCESS:
            train_progress = MagicMock()
            sample_progress = MagicMock()
            live = nullcontext()
            if IS_MAIN_PROCESS:
                logger.warning("Progress bars disabled. Status messages will be printed occasionally instead.")
        else:
            train_progress = Progress(
                TextColumn("Training Step"),
                MofNCompleteColumn(),
                BarColumn(bar_width=40, style="blue"),
                TextColumn("Loss: {task.fields[loss]:.4f}"),
                TextColumn("LR: {task.fields[lr]:.2e}"),
                TextColumn("Time/Step: {task.fields[step_time]:.2f}s"),
                TimeElapsedColumn(),
                TextColumn("ETA:"),
                TimeRemainingColumn(compact=True),
            )

            # Create a separate progress instance for sampling
            sample_progress = Progress(
                TextColumn("Sampling validation videos"),
                MofNCompleteColumn(),
                BarColumn(bar_width=40, style="blue"),
                TimeElapsedColumn(),
                TextColumn("ETA:"),
                TimeRemainingColumn(compact=True),
            )

            live = Live(Panel(Group(train_progress, sample_progress)), refresh_per_second=2)

        self._transformer.train()
        self._global_step = self._config.model.resume_from_step or 0
        # Base step for the LiDAR-branch-drop RNG: keying on the ABSOLUTE optimizer-step number
        # (start_step + window) makes the drop sequence resume-stable, so chained segments do not
        # replay one another's drops and the 3x10k chain matches a single 30k run.
        self._lbd_start_step = self._global_step

        # For tracking compilation time
        compilation_time = None

        # Track when actual training starts (after compilation). Default to the
        # overall start so it is never None: on a resume with fewer than
        # COMPILE_WARMUP_STEPS micro-steps left, the warmup branch below never
        # fires, and a None here would crash the final steps/second computation.
        actual_training_start = train_start_time

        sampled_videos_paths = None

        with live:
            task = train_progress.add_task(
                "Training",
                total=cfg.optimization.steps,
                loss=0.0,
                lr=cfg.optimization.learning_rate,
                step_time=0.0,
            )

            # When resuming, the progress bar should already reflect the steps done.
            if self._global_step > 0:
                train_progress.update(task, advance=self._global_step)

            if cfg.validation.interval and IS_MAIN_PROCESS and not cfg.validation.skip_initial_validation:
                sampled_videos_paths = self._sample_videos(sample_progress)
            self._accelerator.wait_for_everyone()

            remaining_optim_steps = max(0, cfg.optimization.steps - self._global_step)
            for step in range(remaining_optim_steps * cfg.optimization.gradient_accumulation_steps):
                # Get next batch, reset the dataloader if needed
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self._dataloader)
                    batch = next(data_iter)

                # Measure compilation time (first COMPILE_WARMUP_STEPS steps)
                if step == COMPILE_WARMUP_STEPS and cfg.acceleration.compile_with_inductor:
                    compilation_time = time.time() - train_start_time
                    actual_training_start = time.time()
                elif step == COMPILE_WARMUP_STEPS and not cfg.acceleration.compile_with_inductor:
                    actual_training_start = train_start_time

                step_start_time = time.time()
                with self._accelerator.accumulate(self._transformer):
                    is_optimization_step = (step + 1) % cfg.optimization.gradient_accumulation_steps == 0
                    if is_optimization_step:
                        self._global_step += 1

                    # LiDAR-branch drop (train-time rgb_only ablation): one decision per optimizer
                    # step, constant across this accumulation window's micro-steps, keyed on the
                    # absolute optimizer-step number (resume-stable) and broadcast from rank 0.
                    # Decided once on the window's first micro-step: the decision is a pure function
                    # of opt_step, so re-deciding mid-window would only repeat the same broadcast.
                    if step % cfg.optimization.gradient_accumulation_steps == 0:
                        opt_step = self._lbd_start_step + step // cfg.optimization.gradient_accumulation_steps + 1
                        self._drop_lidar_this_step = self._decide_lidar_branch_drop(opt_step)

                    loss = self._training_step(batch)
                    self._accelerator.backward(loss)

                    grad_norm = None
                    if self._accelerator.sync_gradients and cfg.optimization.max_grad_norm > 0:
                        grad_norm = self._accelerator.clip_grad_norm_(
                            self._trainable_params,
                            cfg.optimization.max_grad_norm,
                        )
                        # ⚠️ Under DeepSpeed accelerate returns None ON PURPOSE — verbatim from its
                        # source: "We cannot return the gradient norm because DeepSpeed does it."
                        # The engine clips internally (gradient_clipping in the DS plugin), so
                        # `train/grad_norm` was silently NEVER logged on any ZeRO run — i.e. every
                        # dual/single-branch run we have. Read the value back off the engine.
                        if grad_norm is None and self._deepspeed_enabled:
                            grad_norm = self._deepspeed_grad_norm()

                    self._optimizer.step()
                    self._optimizer.zero_grad(set_to_none=True)


                    # Weight EMA (optimization.ema_enabled): passive fp32 shadow of the
                    # trainable params, updated AFTER the optimizer step, like the teacher above —
                    # but never used in the forward. It only reaches disk (_save_ema_checkpoint).
                    if self._weight_ema is not None and is_optimization_step:
                        if (
                            not self._ema_replica_checked
                            and self._config.optimization.ema_verify_replicated
                            and self._global_step > self._weight_ema.start_step
                        ):
                            # Second half of the sharding gate. The build-time check ran before any
                            # optimizer step, so it could not catch a backend that lets the ranks
                            # DRIFT once they start stepping (that is the case the sharded shadow
                            # actually depends on). Re-check once, after the first real EMA step.
                            self._ema_replica_checked = True
                            bad = self._weight_ema.verify_replicated()
                            if bad:
                                raise RuntimeError(
                                    f"Weight EMA: {bad} trainable tensor(s) diverged across ranks "
                                    f"after step {self._global_step} — a sharded shadow would "
                                    "average a different trajectory per rank. Set "
                                    "optimization.ema_shard=false."
                                )
                            logger.info(
                                f"Weight EMA: params still bit-identical across ranks at step "
                                f"{self._global_step} (post-step gate)."
                            )
                        self._weight_ema.update(self._global_step)

                    # LR scheduler step. Under DDP, AcceleratedScheduler.step() no-ops on
                    # non-boundary micro-steps (sync_gradients=False) so calling it every micro-step
                    # is fine. Under DeepSpeed, the plugin's gas lives only in the engine config, NOT
                    # in Accelerate's GradientState -> gradient_state.num_steps stays 1 -> accumulate()
                    # marks EVERY micro-step sync_gradients=True -> the scheduler would advance
                    # gas x num_processes ticks per optimizer step (gas x too fast: the linear LR hits
                    # its floor at step 15000 for gas=2, then trains the 2nd half at 1e-5 -> higher
                    # loss vs DDP). So under DeepSpeed gate the step on the real optimizer boundary.
                    # (Keeps num_steps=1 -> accumulate() never enters engine.no_sync(), so DeepSpeed's
                    # per-micro-step loss scaling + grad accumulation stay correct. See errors.md.)
                    if self._lr_scheduler is not None and (not self._deepspeed_enabled or is_optimization_step):
                        self._lr_scheduler.step()

                    # Validation / checkpoint are the only steps that need a cross-rank barrier
                    # (rank-0 writes while the others wait). Every condition below is
                    # rank-independent (depends only on global_step / is_optimization_step), so all
                    # ranks compute the same did_io and reach the barrier together. On ordinary
                    # micro-steps NO barrier fires — DDP already all-reduces grads at the
                    # accumulation boundary; the old per-micro-step wait_for_everyone() pair only
                    # served to propagate rank-0's logging stall to every GPU (the ~65% sawtooth).
                    validation_due = bool(
                        cfg.validation.interval
                        and self._global_step > 0
                        and self._global_step % cfg.validation.interval == 0
                        and is_optimization_step
                    )
                    if validation_due and IS_MAIN_PROCESS:
                        sampled_videos_paths = self._sample_videos(sample_progress)
                        if sampled_videos_paths and self._config.wandb.log_validation_videos:
                            self._log_validation_videos(sampled_videos_paths, cfg.validation.prompts)

                    # Save checkpoint if needed (explicit step list takes precedence over interval)
                    ckpt_cfg = cfg.checkpoints
                    if ckpt_cfg.steps is not None:
                        ckpt_step = self._global_step in ckpt_cfg.steps
                    else:
                        ckpt_step = bool(ckpt_cfg.interval) and self._global_step % ckpt_cfg.interval == 0
                    ckpt_due = ckpt_step and self._global_step > 0 and is_optimization_step
                    if ckpt_due:
                        # Optimizer shards first, on ALL ranks (ZeRO state_dict may be collective),
                        # then the rank-0-only weight save.
                        self._save_optimizer_state()
                        self._save_ema_state()
                        if IS_MAIN_PROCESS:
                            self._save_checkpoint()
                        # Collective (sharded gather) -> outside the rank-0 guard.
                        self._save_ema_checkpoint()

                    # --- wall-clock stop, decided COLLECTIVELY -------------------------------
                    # All ranks share one node clock and one deadline, so they would agree anyway —
                    # but "would agree" is not "provably agree", and a rank-0-only decision would
                    # deadlock: _save_optimizer_state is collective under ZeRO (state_dict gathers
                    # across ranks). One all_reduce of a single float per optimization step is free
                    # next to a 29 s step, and makes the agreement structural.
                    if _deadline and is_optimization_step:
                        _stop = torch.tensor(
                            [1.0 if time.time() >= _deadline else 0.0], device=self._accelerator.device)
                        if self._accelerator.num_processes > 1:
                            torch.distributed.all_reduce(_stop, op=torch.distributed.ReduceOp.MAX)
                        if _stop.item() > 0:
                            logger.info(
                                f"Wall-clock deadline reached at step {self._global_step} — saving "
                                f"weights + optimizer, then exiting cleanly for the next chain job.")
                            if not ckpt_due:   # otherwise we just saved, do not write twice
                                self._save_optimizer_state()
                                self._save_ema_state()
                                if IS_MAIN_PROCESS:
                                    self._save_checkpoint()
                                # force: a deadline step is never in ema_checkpoint_steps, but the
                                # next chain job must find both the shadow AND the EMA weights.
                                self._save_ema_checkpoint(force=True)
                            self._accelerator.wait_for_everyone()
                            _deadline_hit = True
                            break

                    if validation_due or ckpt_due:
                        self._accelerator.wait_for_everyone()

                    # Call step callback if provided
                    if step_callback and is_optimization_step:
                        step_callback(self._global_step, cfg.optimization.steps, sampled_videos_paths)

                    # Update progress + metrics. Gated on is_optimization_step so the host syncs
                    # (loss.item() etc.) and the wandb.log fire ONCE per optimizer step, not once
                    # per micro-step (×grad_accum) — the other half of the sawtooth fix.
                    if is_optimization_step and IS_MAIN_PROCESS:
                        current_lr = self._optimizer.param_groups[0]["lr"]
                        elapsed = time.time() - train_start_time
                        progress_percentage = self._global_step / cfg.optimization.steps
                        if progress_percentage > 0:
                            total_estimated = elapsed / progress_percentage
                            total_time = f"{total_estimated // 3600:.0f}h {(total_estimated % 3600) // 60:.0f}m"
                        else:
                            total_time = "calculating..."

                        step_time = (time.time() - step_start_time) * cfg.optimization.gradient_accumulation_steps
                        # Kept for the VRAM/timing probe: with W&B disabled (a smoke run) and the
                        # rich progress bar not rendering into a pipe, this number reaches NO output
                        # at all — and it is the number that sizes the whole job chain.
                        self._step_times.append(step_time)
                        train_progress.update(
                            task,
                            advance=1 if is_optimization_step else 0,
                            loss=loss.item(),
                            lr=current_lr,
                            step_time=step_time,
                            total_time=total_time,
                        )

                        metrics = {
                            "train/loss": loss.item(),
                            "train/learning_rate": current_lr,
                            "train/step_time": step_time,
                            "train/global_step": self._global_step,
                        }
                        if grad_norm is not None:
                            metrics["train/grad_norm"] = (
                                grad_norm.item() if hasattr(grad_norm, "item") else float(grad_norm)
                            )
                        if self._last_fm_loss is not None:
                            metrics["train/loss_fm"] = self._last_fm_loss.item()
                        if self._last_loss_rgb is not None:
                            metrics["train/loss_rgb"] = self._last_loss_rgb.item()
                        if self._last_loss_raxel is not None:
                            metrics["train/loss_raxel"] = self._last_loss_raxel.item()
                        if self._last_loss_lidar is not None:
                            metrics["train/loss_lidar"] = self._last_loss_lidar.item()
                        if self._last_cfg_uncond_frac is not None:
                            metrics["train/cfg_uncond_frac"] = self._last_cfg_uncond_frac.item()
                        self._log_metrics(metrics)

                        if disable_progress_bars and self._global_step % 20 == 0:
                            logger.info(
                                f"Step {self._global_step}/{cfg.optimization.steps} - "
                                f"Loss: {loss.item():.4f}, LR: {current_lr:.2e}, "
                                f"Time/Step: {step_time:.2f}s, Total Time: {total_time}",
                            )

        # Collect final stats
        train_end_time = time.time()
        peak_mem = get_peak_gpu_memory_gb(device)

        # Opt-in per-rank VRAM probe (LTXV_VRAM_PROBE=<path prefix>). The stats above keep only ONE
        # number, but ZeRO partitions the optimizer state, so the peak differs per rank and what
        # matters is the MAX across them. Writing one small JSON per rank lets a smoke job report
        # that max. `reserved` (not `allocated`) is what actually OOMs — allocated ignores the
        # caching allocator's fragmentation. No-op unless the env var is set.
        _probe = os.environ.get("LTXV_VRAM_PROBE")
        if _probe and device.type == "cuda":
            try:
                _p = Path(f"{_probe}_rank{self._accelerator.process_index}.json")
                _p.parent.mkdir(parents=True, exist_ok=True)
                _t = sorted(self._step_times)
                _warm = _t[len(_t) // 5:] if len(_t) >= 10 else _t   # drop the slowest 20 % (warmup)
                _p.write_text(json.dumps({
                    "rank": self._accelerator.process_index,
                    "max_allocated_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
                    "max_reserved_gb": torch.cuda.max_memory_reserved(device) / 1024**3,
                    "global_step": self._global_step,
                    "n_steps_timed": len(_t),
                    "step_time_median_s": (_t[len(_t) // 2] if _t else None),
                    "step_time_min_s": (_t[0] if _t else None),
                    "step_time_warm_median_s": (_warm[len(_warm) // 2] if _warm else None),
                }))
            except Exception:  # noqa: BLE001 — a probe must never break the run
                pass

        # Calculate steps/second excluding compilation time if needed
        if cfg.acceleration.compile_with_inductor:
            training_time = train_end_time - actual_training_start
            # COMPILE_WARMUP_STEPS is a micro-step count; remaining_optim_steps is an
            # optimizer-step count. Convert the warmup to optimizer steps before
            # subtracting, otherwise the rate is wrong whenever gradient accumulation > 1.
            warmup_optim_steps = COMPILE_WARMUP_STEPS / cfg.optimization.gradient_accumulation_steps
            measured_optim_steps = max(remaining_optim_steps - warmup_optim_steps, 0.0)
            steps_per_second = measured_optim_steps / training_time if training_time > 0 else 0.0
        else:
            training_time = train_end_time - train_start_time
            steps_per_second = remaining_optim_steps / training_time

        samples_per_second = steps_per_second * self._accelerator.num_processes * cfg.optimization.batch_size

        stats = TrainingStats(
            total_time_seconds=train_end_time - train_start_time,
            training_time=training_time,
            compilation_time_seconds=compilation_time,
            steps_per_second=steps_per_second,
            samples_per_second=samples_per_second,
            peak_gpu_memory_gb=peak_mem,
            num_processes=self._accelerator.num_processes,
            global_batch_size=cfg.optimization.batch_size * self._accelerator.num_processes,
        )

        train_progress.remove_task(task)
        # NOTE: end_training() is called ONCE, at the very end of this method. In accelerate >= 1.0 it
        # both finishes the trackers and calls state.destroy_process_group() on every rank, so calling it
        # here would tear down NCCL before the post-loop saves below (which do DeepSpeed collectives) and
        # would finalize the W&B run twice.

        # Defined on all ranks so the final `return comfy_path, stats` does not
        # UnboundLocalError on rank > 0 (only rank 0 enters the block below).
        comfy_path: Path | None = None
        saved_path: Path | None = None

        # Post-loop optimizer save (ALL ranks; ZeRO shards are per-rank). Mirror the final-weights
        # decision below: only save when the final step was NOT already checkpointed in-loop (else the
        # in-loop ckpt_due branch already wrote the matching optimizer shards). Computed on every rank
        # from rank-independent state so all ranks agree without a barrier.
        _save_dir = Path(self._config.output_dir) / "checkpoints"
        _prefix = "model" if self._config.model.training_mode == "full" else "lora"
        _expected_final = _save_dir / f"{_prefix}_weights_step_{self._global_step:05d}.safetensors"
        _ckpt_cfg = self._config.checkpoints
        if _ckpt_cfg.steps is not None:
            _final_in_schedule = self._global_step in _ckpt_cfg.steps
        else:
            _final_in_schedule = bool(_ckpt_cfg.interval) and self._global_step % _ckpt_cfg.interval == 0
        # The deadline path already wrote BOTH weights and optimizer for this exact step; the
        # condition below would not see it (an arbitrary deadline step is never in checkpoints.steps)
        # and would rewrite ~30 GB of optimizer shards for nothing, eating into the margin we stopped
        # early to protect.
        if _deadline_hit:
            _final_in_schedule = True
        if not (_expected_final.exists() and _final_in_schedule):
            self._save_optimizer_state()
            self._save_ema_state()

        # Final EMA weights (collective, so outside the rank-0 block below). Guarded on the file
        # like the raw save: the in-loop / deadline path may already have written this exact step.
        if self._weight_ema is not None:
            _ema_final = _save_dir / f"{_prefix}_weights_ema_step_{self._global_step:05d}.safetensors"
            if not _ema_final.exists():
                self._save_ema_checkpoint(force=True)

        if IS_MAIN_PROCESS:
            # Skip duplicate post-loop save when the final step was already saved mid-loop: it would
            # rewrite the exact same weights and overwrite a known-good in-loop checkpoint.
            # (Historically this save also ran AFTER end_training(), which corrupted raxel modules --
            # the unwrapped transformer's raxel attrs were no longer fully visible to
            # _iter_raxel_modules, so the state dict was partial and the safetensors file truncated.
            # end_training() now runs only at the very end of the method, after every save.)
            save_dir = Path(self._config.output_dir) / "checkpoints"
            prefix = "model" if self._config.model.training_mode == "full" else "lora"
            expected_path = save_dir / f"{prefix}_weights_step_{self._global_step:05d}.safetensors"
            # Mirror the in-loop save decision (explicit step list takes precedence over interval;
            # see the ckpt_step logic in the training loop) so the guard fires whether checkpointing
            # is driven by checkpoints.steps OR checkpoints.interval. Otherwise, an interval-driven run
            # whose final step lands on the interval re-enters _save_checkpoint() and overwrites the
            # good in-loop save.
            ckpt_cfg = self._config.checkpoints
            if ckpt_cfg.steps is not None:
                saved_at_final_step = self._global_step in ckpt_cfg.steps
            else:
                saved_at_final_step = bool(ckpt_cfg.interval) and self._global_step % ckpt_cfg.interval == 0
            already_saved_this_step = expected_path.exists() and saved_at_final_step
            if already_saved_this_step:
                saved_path = expected_path
                logger.info(
                    f"Skipping duplicate post-loop save (step {self._global_step} "
                    f"already in checkpoints.steps)."
                )
            else:
                saved_path = self._save_checkpoint()
            comfy_path = saved_path.parent / f"comfy_{saved_path.name}"
            convert_checkpoint(
                input_path=str(saved_path),
                to_comfy=True,
                output_path=str(comfy_path),
            )

            # Log the training statistics
            self._log_training_stats(stats)

            # Upload artifacts to hub if enabled
            if cfg.hub.push_to_hub:
                push_to_hub(saved_path, comfy_path, sampled_videos_paths, self._config)

            # Log final stats to W&B
            if self._wandb_run is not None:
                self._log_metrics(
                    {
                        "stats/total_time_minutes": stats.total_time_seconds / 60,
                        "stats/training_time_minutes": stats.training_time / 60,
                        "stats/compilation_time_seconds": stats.compilation_time_seconds,
                        "stats/steps_per_second": stats.steps_per_second,
                        "stats/samples_per_second": stats.samples_per_second,
                        "stats/peak_gpu_memory_gb": stats.peak_gpu_memory_gb,
                    }
                )
                # The run is created by wandb.init() in _init_wandb (NOT registered as an accelerate
                # tracker), so end_training() below does not touch it. Drop the handle right after
                # finishing so no later path can re-finalize an already-closed run.
                self._wandb_run.finish()
                self._wandb_run = None

        # Single, final teardown: finishes any accelerate tracker and destroys the process group.
        # Nothing that needs collectives or the wrapped model may run after this point.
        self._accelerator.end_training()

        return comfy_path, stats

    def _decide_lidar_branch_drop(self, opt_step: int) -> bool:
        """Whether to drop the LiDAR branch for this optimizer step (train-time rgb_only ablation).

        Keyed on the ABSOLUTE optimizer-step number + the global seed -> identical on every rank and
        resume-stable (chained segments don't replay each other's drops). Broadcast from rank 0 as the
        authoritative cross-rank value (the only real guard against a collective desync). Returns False
        unless conditioning.lidar_branch_drop_p > 0 on a joint RGB+LiDAR model (dual OR single branch).
        """
        from ltxv_trainer.training_strategies import lidar_branch_drop_decision

        p = self._config.conditioning.lidar_branch_drop_p
        joint = self._config.model.dual_branch_rgb_lidar
        if p <= 0.0 or not joint:
            return False
        drop = lidar_branch_drop_decision(self._config.seed, opt_step, p)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t = torch.tensor([1 if drop else 0], device=self._accelerator.device)
            torch.distributed.broadcast(t, src=0)
            drop = bool(t.item())
        return drop

    def _training_step(self, batch: dict[str, dict[str, Tensor]]) -> Tensor:
        """Perform a single training step using the configured strategy."""
        # LiDAR-branch drop (train-time rgb_only ablation): flip the dual-branch forward into rgb_only
        # mode for this step (skips the LiDAR transformer blocks + makes both inter-modal cross-attns
        # the identity) and tell the strategy to NOT evaluate the LiDAR loss. The flag MUST land on the
        # SAME module object the dual-branch patch installed its forward on (the one carrying
        # _dual_inject_raxel) -> unwrap_model, the same object the frozen-base tie operates on.
        drop_lidar = bool(getattr(self, "_drop_lidar_this_step", False))
        if self._config.model.dual_branch_rgb_lidar:
            unwrapped = self._accelerator.unwrap_model(self._transformer)
            unwrapped._dual_rgb_only = drop_lidar
            self._training_strategy._lidar_branch_dropped = drop_lidar

        # Use strategy to prepare the training batch
        training_batch = self._training_strategy.prepare_batch(batch, self._timestep_sampler)

        # Use strategy to prepare model inputs
        model_inputs = self._training_strategy.prepare_model_inputs(training_batch)


        # Raxel conditioning: load already-packed (L, 128) latents per stem
        # from disk and inject as `raxel_context`. No encoder — the LTX VAE
        # produced these offline (see scripts/precompute_raxel_latents.py).


        # Run transformer forward pass. The dual-branch model returns a (out_rgb, out_lidar)
        # tuple consumed whole by its compute_loss; the single-stream models return (sample,).
        if self._deepspeed_enabled:
            # DeepSpeed manages precision itself, so Accelerate does NOT wrap the model forward in
            # autocast like it does for the DDP path -> fp32 model inputs would hit the bf16 weights
            # (the mat1/mat2 dtype mismatch at proj_in). Replicate the DDP behaviour exactly:
            # forward under autocast, then cast outputs back to fp32 for the loss
            # (= Accelerate's autocast + convert_outputs_to_fp32). Also reconciles the fp32 LoRA
            # weights with bf16 activations at each matmul.
            with torch.autocast(device_type=self._accelerator.device.type, dtype=self._amp_dtype):
                model_out = self._transformer(**model_inputs)
            if isinstance(model_out, (tuple, list)):
                model_out = type(model_out)(t.float() if torch.is_tensor(t) else t for t in model_out)
            elif torch.is_tensor(model_out):
                model_out = model_out.float()
        else:
            model_out = self._transformer(**model_inputs)
        joint_dual_or_single = (
            self._config.model.dual_branch_rgb_lidar
        )
        model_pred = model_out if joint_dual_or_single else model_out[0]

        # Use strategy to compute loss (flow-matching MSE for the standard strategy).
        base_loss = self._training_strategy.compute_loss(model_pred, training_batch)
        self._last_fm_loss = base_loss.detach()
        # Joint RGB+raxel / dual-branch RGB+LiDAR: surface the flow-matching components for W&B.
        self._last_loss_rgb = getattr(self._training_strategy, "_last_loss_rgb", None)
        self._last_loss_raxel = getattr(self._training_strategy, "_last_loss_raxel", None)
        self._last_loss_lidar = getattr(self._training_strategy, "_last_loss_lidar", None)
        # Realised fraction of joint CFG-uncond samples (conditioning.cfg_uncond_p; None when off).
        self._last_cfg_uncond_frac = getattr(self._training_strategy, "_last_cfg_uncond_frac", None)

        loss = base_loss

        # Option B (fallback, OFF by default): on a LiDAR-branch-drop step the LiDAR-branch params get
        # NO gradient. Under DeepSpeed ZeRO-1 (this run) that is tolerated; if a backend's reducer
        # complains about "unused params", set env LBD_TOUCH_GRAD=1 to add a numerically-zero touch
        # term so every trainable param gets an exact-zero grad. ⚠️ grad 0 != None -> AdamW then STEPS
        # those params (decoupled weight_decay=0.01 applies) on dropped steps (see errors.md / the plan).
        if drop_lidar and os.environ.get("LBD_TOUCH_GRAD") == "1":
            touch = sum(p.sum() for p in self._trainable_params if p.requires_grad)
            loss = loss + 0.0 * touch

        return loss


    @staticmethod
    def _print_config(config: BaseModel) -> None:
        """Print the configuration as a nicely formatted table."""
        if not IS_MAIN_PROCESS:
            return

        from rich.table import Table

        table = Table(title="Training Configuration", show_header=True, header_style="bold green")
        table.add_column("Parameter", style="bold white")
        table.add_column("Value", style="bold cyan")

        def flatten_config(cfg: BaseModel, prefix: str = "") -> list[tuple[str, str]]:
            rows = []
            for field, value in cfg:
                full_field = f"{prefix}.{field}" if prefix else field
                if isinstance(value, BaseModel):
                    # Recursively flatten nested config
                    rows.extend(flatten_config(value, full_field))
                elif isinstance(value, (list, tuple, set)):
                    # Format list/tuple/set values
                    value_str = ", ".join(str(item) for item in value)
                    if len(value_str) > 70:
                        value_str = value_str[:70] + "..."
                    rows.append((full_field, value_str))
                else:
                    # Add simple values
                    value_str = str(value)
                    if len(value_str) > 70:
                        value_str = value_str[:70] + "..."
                    rows.append((full_field, value_str))
            return rows

        for param, value in flatten_config(config):
            table.add_row(param, value)

        rich.print(table)

    def _load_models(self) -> None:
        """Load the LTXV model components."""
        if self._config.model.backbone != "ltx":
            self._load_wan_models()
            return

        # Load all model components using the new loader
        transformer_dtype = torch.bfloat16 if self._config.model.training_mode == "lora" else torch.float32
        components = load_ltxv_components(
            model_source=self._config.model.model_source,
            load_text_encoder_in_8bit=self._config.acceleration.load_text_encoder_in_8bit,
            transformer_dtype=transformer_dtype,
            vae_dtype=torch.bfloat16,
        )

        # Prepare components with accelerator
        self._scheduler = components.scheduler
        self._tokenizer = components.tokenizer
        self._text_encoder = components.text_encoder
        self._vae = components.vae
        self._transformer = components.transformer

        if self._config.acceleration.quantization is not None:
            if self._config.model.training_mode == "full":
                raise ValueError("Quantization is not supported in full training mode.")

            logger.warning(f"Quantizing model with precision: {self._config.acceleration.quantization}")
            self._transformer = quantize_model(
                self._transformer,
                precision=self._config.acceleration.quantization,
            )

        # Freeze all models. We later unfreeze the transformer based on training mode.
        self._text_encoder.requires_grad_(False)
        self._vae.requires_grad_(False)
        self._transformer.requires_grad_(False)

    def _maybe_setup_cfg_uncond(self) -> None:
        """Encode the null prompt ONCE for the joint CFG-unconditional drop (conditioning.cfg_uncond_p).

        The training data only carries per-clip caption embeddings, so the strategy has no "no text"
        embedding to swap in. We encode ``conditioning.cfg_uncond_prompt`` (default "", the
        PixArt/LTX caption-dropout convention) here — the tokenizer + T5 are already loaded for
        validation — and hand the (1, 256, D) result to the strategy, which broadcasts it over the
        dropped samples. max_sequence_length is encode_prompt's default 256, i.e. exactly what the
        precomputed ``conditions/`` and the eval script's negative prompt use, so the sequence
        dimension matches on both sides.

        The T5 forward is deterministic, so every rank derives the SAME null (no broadcast needed).
        Text-encoder placement mirrors ``_sample_videos``: to the accelerator device for the pass,
        back to CPU right after (it is idle for the rest of training).
        """
        cond = self._config.conditioning
        if cond.cfg_uncond_p <= 0:
            return
        if not cond.cfg_uncond_drop_text:
            # Cross-attn-only variant: the caption is kept on both CFG halves -> no null to encode.
            logger.info(
                f"CFG joint uncond: p={cond.cfg_uncond_p} (skipped on the rgb_clean regime), "
                f"cross-attn cut ONLY — the caption is never dropped (cfg_uncond_drop_text=false); "
                f"eval with --cfg_drop_cross_attn and the usual negative prompt."
            )
            return

        move = not self._config.acceleration.load_text_encoder_in_8bit
        if move:
            self._text_encoder.to(self._accelerator.device)
        try:
            with torch.no_grad():
                encoded = encode_prompt(
                    tokenizer=self._tokenizer,
                    text_encoder=self._accelerator.unwrap_model(self._text_encoder),
                    prompt=[cond.cfg_uncond_prompt],
                    device=self._accelerator.device,
                )
        finally:
            if move:
                self._text_encoder.to("cpu")

        self._training_strategy.null_prompt_embeds = encoded["prompt_embeds"].detach().to("cpu")
        self._training_strategy.null_prompt_attention_mask = (
            encoded["prompt_attention_mask"].detach().to("cpu")
        )
        logger.info(
            f"CFG joint uncond: p={cond.cfg_uncond_p} (skipped on the rgb_clean regime), null prompt "
            f'= "{cond.cfg_uncond_prompt}" encoded to '
            f"{tuple(self._training_strategy.null_prompt_embeds.shape)} "
            f"({self._training_strategy.null_prompt_attention_mask.sum().item()} valid tokens)"
        )


    # noinspection PyProtectedMember,PyUnresolvedReferences
    def _compile_transformer(self) -> None:
        """Compile the transformer model with Torch Inductor."""

        if not self._config.acceleration.compile_with_inductor:
            return

        torch._dynamo.config.inline_inbuilt_nn_modules = True
        torch._dynamo.config.cache_size_limit = 128

        compile_module = partial(torch.compile, mode=self._config.acceleration.compilation_mode)
        self._transformer.transformer_blocks = nn.ModuleList(
            [compile_module(block) for block in self._transformer.transformer_blocks],
        )

    def _collect_trainable_params(self) -> None:
        """Collect trainable parameters based on training mode."""
        if self._config.model.training_mode == "lora":
            # For LoRA training, first set up LoRA layers
            self._setup_lora()
        elif self._config.model.training_mode == "full":
            # For full training, unfreeze all transformer parameters
            self._transformer.requires_grad_(True)
        else:
            raise ValueError(f"Unknown training mode: {self._config.model.training_mode}")


        if self._config.model.dual_branch_rgb_lidar:
            markers = ("inter_cross_attn", "shared_raxel_swiglu", "proj_raxel_ada",
                       "shared_rabeam_swiglu", "proj_rabeam_ada", "rgb_null", "lidar_null",
                       "inter_cam_gate")
            # Ablation: when the RGB-branch inter-modal cross-attn is dropped (identity in the forward),
            # its params get NO gradient -> FREEZE them so they leave _trainable_params / the optimizer
            # and don't trip the DDP/DeepSpeed unused-parameter check (we don't set find_unused_parameters).
            # The modules stay instantiated -> save/load + the resume chain remain strict-compatible.
            drop_rgb_ca = self._config.model.dual_branch_drop_rgb_cross_attn
            # modality_drop_mode='cross_attn_identity': the drop masks gate the inter-modal
            # cross-attn residuals instead of substituting the input latents, so rgb_null/lidar_null
            # never enter the graph -> FREEZE them (same DDP/DeepSpeed unused-parameter reason as
            # above). They stay instantiated and are still saved -> strict save/load/resume compat.
            ca_drop = self._config.conditioning.modality_drop_mode == "cross_attn_identity"
            num_dual_params = 0
            num_frozen_rgb_ca = 0
            num_frozen_nulls = 0
            for name, param in self._transformer.named_parameters():
                if any(m in name for m in markers):
                    assert "lora" not in name, f"LoRA unexpectedly matched a dual-branch module: {name}"
                    if drop_rgb_ca and "inter_cross_attn" in name and "lidar_branch" not in name:
                        param.requires_grad_(False)  # RGB-branch cross-attn dropped -> frozen
                        num_frozen_rgb_ca += param.numel()
                        continue
                    if ca_drop and name in ("rgb_null", "lidar_null"):
                        param.requires_grad_(False)  # unused in cross_attn_identity mode -> frozen
                        num_frozen_nulls += param.numel()
                        continue
                    param.requires_grad_(True)
                    num_dual_params += param.numel()
            logger.debug(f"Dual-branch (inter-modal + raxel/rabeam-ada + nulls) trainable params: {num_dual_params:,}")
            if drop_rgb_ca:
                logger.info(
                    f"Ablation drop_rgb_cross_attn: froze {num_frozen_rgb_ca:,} RGB-branch inter_cross_attn "
                    f"params (RGB no longer reads LiDAR; LiDAR still reads RGB)."
                )
            if ca_drop:
                logger.info(
                    f"modality_drop_mode='cross_attn_identity': froze {num_frozen_nulls:,} unused "
                    f"rgb_null/lidar_null params (the drops now gate the inter-modal cross-attn)."
                )


        self._trainable_params = [p for p in self._transformer.parameters() if p.requires_grad]
        logger.debug(f"Trainable params count: {sum(p.numel() for p in self._trainable_params):,}")

    def _init_timestep_sampler(self) -> None:
        """Initialize the timestep sampler based on the config."""
        sampler_cls = SAMPLERS[self._config.flow_matching.timestep_sampling_mode]
        self._timestep_sampler = sampler_cls(**self._config.flow_matching.timestep_sampling_params)

    def _load_wan_models(self) -> None:
        """Wan2.1 backbone: the transformer only (bf16, LoRA). Training reads precomputed Wan latents and
        umT5 conditions and never samples (validation is off for dual-branch runs), so the VAE / text
        encoder are inert placeholders that keep the generic prepare/.to/requires_grad_ paths valid."""
        from joli_pipeline.wan_dual_branch_patch import build_wan_transformer

        cfg = self._config.model
        ckpt = None if cfg.wan_random_init else cfg.wan_ckpt_dir
        if ckpt is None and not cfg.wan_random_init:
            from joli_pipeline.wan_utils import wan_ckpt_dir

            ckpt = str(wan_ckpt_dir())
        self._transformer = build_wan_transformer(ckpt, config_overrides=cfg.wan_config_overrides or None,
                                                  dtype=torch.bfloat16)
        logger.info(f"Wan2.1 transformer loaded ({'RANDOM init' if ckpt is None else ckpt}), "
                    f"{sum(p.numel() for p in self._transformer.parameters()) / 1e9:.3f} B params")
        self._scheduler = None
        self._tokenizer = None
        self._text_encoder = _InertComponent()
        self._vae = _InertComponent()
        self._transformer.requires_grad_(False)

    def _maybe_patch_transformer_for_dual_branch(self) -> None:
        """Patch the transformer into a dual-branch RGB+LiDAR joint generator.

        Builds the LiDAR branch (a deepcopy attached as ``transformer.lidar_branch``), inserts the
        inter-modal cross-attn (with UCPE RRE) on every block of both branches, optionally adds the
        RGB-branch raxel ``ada`` modules, and rewires ``transformer.forward``. The per-token ray
        geometry + raxel context are loaded as dataset sources by the dual training strategy.
        """
        if not self._config.model.dual_branch_rgb_lidar:
            return
        if self._config.model.backbone != "ltx":
            from joli_pipeline.wan_dual_branch_patch import patch_wan_for_dual_branch

            cond, m = self._config.conditioning, self._config.model
            patch_wan_for_dual_branch(
                self._transformer, inject_raxel=cond.dual_inject_raxel, raxel_dim=m.raxel_dim,
                raxel_shared_dim=m.raxel_shared_dim, rre_geom_dim=m.rre_geom_dim,
                gradient_checkpointing=self._config.optimization.enable_gradient_checkpointing)
            logger.info(f"Patched Wan2.1 transformer for dual-branch RGB+LiDAR (UCPE RRE inter-modal cross-attn, "
                        f"inject_raxel={cond.dual_inject_raxel}, cfg cross-attn drop via lidar_drop_mask, "
                        f"lidar_loss_coeff={cond.lidar_loss_coeff}).")
            return
        from joli_pipeline.ltx_dual_branch_patch import patch_transformer_for_dual_branch

        cond = self._config.conditioning
        cross_attn_rope = self._config.model.dual_branch_cross_attn_rope
        cross_attn_ray_rope = self._config.model.dual_branch_cross_attn_ray_rope
        drop_rgb_cross_attn = self._config.model.dual_branch_drop_rgb_cross_attn
        patch_transformer_for_dual_branch(
            self._transformer,
            rre_geom_dim=self._config.model.rre_geom_dim,
            inject_raxel=cond.dual_inject_raxel,
            raxel_dim=self._config.model.raxel_dim,
            raxel_shared_dim=self._config.model.raxel_shared_dim,
            inject_rabeam=cond.dual_inject_rabeam,
            rabeam_dim=self._config.model.raxel_dim,           # both = LTX VAE latent C (128)
            rabeam_shared_dim=self._config.model.raxel_shared_dim,
            cross_attn_rope=cross_attn_rope,
            cross_attn_ray_rope=cross_attn_ray_rope,
            ray_rope_theta_dir=self._config.model.dual_branch_ray_rope_theta_dir,
            drop_rgb_cross_attn=drop_rgb_cross_attn,
            modality_drop_mode=cond.modality_drop_mode,
            qk_norm=self._config.model.dual_branch_qk_norm,
            cross_attn_gate=self._config.model.dual_branch_cross_attn_gate,
            num_cameras=self._config.model.num_cameras,
            inter_cam_rre_geom_dim=self._config.model.inter_cam_rre_geom_dim,
            rgb_inter_cam_neighbors=self._config.model.rgb_inter_cam_neighbors,
            rgb_inter_cam_time_radius=self._config.model.rgb_inter_cam_time_radius,
            rgb_inter_cam_gate_init=self._config.model.rgb_inter_cam_gate_init,
            camera_sector_cross_attn=self._config.model.camera_sector_cross_attn,
            cameras=tuple(self._config.data.cameras) if self._config.data.cameras else None,
            lidar_latent_width=self._config.model.lidar_latent_width,
            num_cameras_lidar=self._config.model.num_cameras_lidar,
            lidar_inter_cam_neighbors=self._config.model.lidar_inter_cam_neighbors,
            lidar_cross_attn_front_local_time=self._config.model.lidar_cross_attn_front_local_time,
            lidar_other_views_downsample=self._config.model.lidar_other_views_downsample,
        )
        pe_name = (
            "ray-direction RoPE m=4" if cross_attn_ray_rope
            else "native 3D RoPE (RRE ablation)" if cross_attn_rope
            else "UCPE RRE"
        )
        if drop_rgb_cross_attn:
            pe_name += " + RGB->LiDAR cross-attn DROPPED (RGB-branch CA = identity, frozen)"
        if self._config.model.dual_branch_qk_norm:
            pe_name += " + QK-norm(across-heads)"
        if self._config.model.dual_branch_cross_attn_gate:
            pe_name += " + ReZero tanh(alpha) gate"
        if self._config.model.multi_cam_rgb:
            nb_rgb = self._config.model.rgb_inter_cam_neighbors
            pe_name += (
                f" + INTER-CAMERA self-attn on {self._config.model.num_cameras} views "
                f"(latent time radius={self._config.model.rgb_inter_cam_time_radius}, "
                f"initial gate={self._config.model.rgb_inter_cam_gate_init}, "
                f"{'ALL views' if nb_rgb is None else f'self + {nb_rgb} ring neighbour(s) each side'}, "
                f"RRE geom_dim={self._config.model.inter_cam_rre_geom_dim or 'head_dim//2'}, attn1 "
                f"warm-start, timestep-gated ReZero)"
            )
            if self._config.model.camera_sector_cross_attn:
                pe_name += (
                    " + inter-modal cross-attn restricted to the CAMERA'S AZIMUTH SECTOR of the LiDAR, "
                    "at the same latent frame, both directions"
                )
        if self._config.model.multi_cam_lidar:
            nb = self._config.model.lidar_inter_cam_neighbors
            pe_name += (
                f" + 2nd-branch RING of {self._config.model.num_cameras_lidar} views (intra-camera LTX "
                f"self-attn, then inter-camera self-attn per latent frame on "
                f"{'ALL views' if nb is None else f'self + {nb} ring neighbour(s) each side'}, RRE, attn1 "
                f"warm-start, timestep-gated ReZero)"
            )
            if self._config.model.lidar_cross_attn_front_local_time:
                pe_name += (" + inter-modal cross-attn FRONT-LOCAL (computed by blocks): front depth view "
                            "dense with the RGB, other views same latent frame only")
            if self._config.model.lidar_other_views_downsample > 1:
                pe_name += (f" + side views at 1/{self._config.model.lidar_other_views_downsample} "
                            f"resolution (flat branch)")
        logger.info(
            f"Patched transformer for dual-branch RGB+LiDAR generation (LiDAR branch deepcopy + "
            f"inter-modal cross-attn w/ {pe_name} on both branches; inject_raxel={cond.dual_inject_raxel}, "
            f"inject_rabeam={cond.dual_inject_rabeam}; "
            f"lidar_loss_coeff={cond.lidar_loss_coeff}, rgb_drop_p={cond.rgb_drop_p}, "
            f"lidar_drop_p={cond.lidar_drop_p}, modality_drop_mode={cond.modality_drop_mode!r})."
        )


    def _setup_lora(self) -> None:
        """Configure LoRA adapters for the transformer. Only called in LoRA training mode."""
        logger.debug(f"Adding LoRA adapter with rank {self._config.lora.rank}")
        # In plucker / raxel cross_attn mode, the new per-block cross-attention
        # contains Linear submodules named to_q/to_k/to_v/to_out.0 — these would
        # otherwise be matched by the LoRA target_modules suffix list. Exclude
        # them so they remain fully trainable (zero-init residual branch).
        exclude_modules = None
        if self._config.model.dual_branch_rgb_lidar:
            exclude_modules = r".*inter_cross_attn.*"
        lora_config = LoraConfig(
            r=self._config.lora.rank,
            lora_alpha=self._config.lora.alpha,
            target_modules=self._config.lora.target_modules,
            exclude_modules=exclude_modules,
            lora_dropout=self._config.lora.dropout,
            init_lora_weights=True,
        )
        self._transformer.add_adapter(lora_config)

    def _load_checkpoint(self) -> None:
        """Load checkpoint if specified in config."""
        if not self._config.model.load_checkpoint:
            return

        prefix = "model" if self._config.model.training_mode == "full" else "lora"
        checkpoint_path = self._find_checkpoint(self._config.model.load_checkpoint, prefix)
        if not checkpoint_path:
            if self._config.model.backbone != "ltx":
                raise FileNotFoundError(f"Wan checkpoint not found: {self._config.model.load_checkpoint}")
            logger.warning(f"Could not find checkpoint at {self._config.model.load_checkpoint}")
            return

        if self._config.model.backbone != "ltx" and self._config.model.resume_from_step:
            from joli_pipeline.wan_checkpoint import validate_checkpoint

            resume = self._config.model.resume_from_step
            self._wan_resume_root = checkpoint_path.parent
            validate_checkpoint(self._wan_resume_root, resume, self._accelerator.num_processes)
            if checkpoint_path.name != f"lora_weights_step_{resume:05d}.safetensors":
                raise ValueError("Wan load_checkpoint does not match resume_from_step")

        transformer = self._accelerator.unwrap_model(self._transformer)

        logger.info(f"Loading checkpoint from {checkpoint_path}")
        state_dict = load_file(checkpoint_path)

        if self._config.model.training_mode == "full":
            transformer.load_state_dict(state_dict)
        else:  # LoRA mode
            # Adjust layer names to match PEFT format
            state_dict = {k.replace("transformer.", "", 1): v for k, v in state_dict.items()}
            # Dual-branch checkpoints are saved as ``transformer.module.<...>`` (the DeepSpeed/DDP
            # ``module.`` wrapper is baked in by get_peft_model_state_dict at save time, since
            # unwrap_model doesn't strip it for the dual-branch wrapper). Strip a leading ``module.``
            # so the keys match the unwrapped model (``lidar_branch.<...>`` / ``transformer_blocks.<...>``).
            # Harmless for single-branch checkpoints, which have no ``module.`` prefix.
            state_dict = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state_dict.items()}
            state_dict = {k.replace("lora_A", "lora_A.default", 1): v for k, v in state_dict.items()}
            state_dict = {k.replace("lora_B", "lora_B.default", 1): v for k, v in state_dict.items()}

            # Load LoRA weights and verify all weights were loaded
            missing_keys, unexpected_keys = transformer.load_state_dict(state_dict, strict=False)
            if unexpected_keys:
                raise ValueError(f"Failed to load some LoRA weights: {unexpected_keys}")
            # ``strict=False`` is silent about keys the MODEL has and the file does not, which is how
            # a camera-ring run started from a single-camera checkpoint would quietly drop every
            # inter-camera LoRA tensor. Warm-starting a ring is a legitimate reason for that (the
            # modules are new), so it is allowed only behind the explicit flag, and counted out loud.
            # The LoRA file intentionally omits the frozen attention base and the gates (the latter
            # are restored below from dual_branch_modules). Only missing adapters belong here.
            missing_inter_cam = [
                k for k in missing_keys
                if "inter_cam" in k and (".lora_A." in k or ".lora_B." in k)
            ]
            if missing_inter_cam:
                if not self._config.model.load_checkpoint_new_inter_cam:
                    raise ValueError(
                        f"{len(missing_inter_cam)} inter-camera LoRA tensors are missing from "
                        f"{checkpoint_path}: it was not trained with this camera ring. Set "
                        "model.load_checkpoint_new_inter_cam=true to warm-start the ring from a "
                        "single-camera run on purpose."
                    )
                logger.warning(
                    f"Warm start: {len(missing_inter_cam)} inter-camera LoRA tensors are absent from "
                    f"{checkpoint_path.name} and keep their initial values (lora_B is zero, so the "
                    "inter-camera projections start from the pretrained attention; "
                    f"initial effective RGB gate={self._config.model.rgb_inter_cam_gate_init})."
                )

        # Conditioning modules (raxel/plücker/trajectory) are saved alongside the LoRA
        # weights as ``<kind>_modules_step_<NNNNN>.safetensors``. When the LoRA weights
        # come from a step_<NNNNN> filename, look up the matching sibling and load it,
        # so a resumed training continues from the same modules — not a fresh init.
        try:
            step_num = int(checkpoint_path.stem.split("step_")[1])
        except (IndexError, ValueError):
            step_num = None


        if self._config.model.dual_branch_rgb_lidar:
            if step_num is None:
                raise ValueError(
                    f"dual_branch_rgb_lidar is True but cannot parse step from checkpoint name "
                    f"{checkpoint_path.name!r} — expected ``..._step_<NNNNN>.safetensors``."
                )
            dual_path = checkpoint_path.parent / f"dual_branch_modules_step_{step_num:05d}.safetensors"
            if not dual_path.exists():
                raise FileNotFoundError(
                    f"dual_branch_rgb_lidar is True but no sibling dual-branch modules found at "
                    f"{dual_path}. Resuming with freshly-init inter-modal cross-attn would silently "
                    f"discard prior training (these modules are not in the LoRA state dict)."
                )
            logger.info(f"Loading dual-branch modules from {dual_path}")
            if self._config.model.backbone != "ltx":
                from joli_pipeline.wan_dual_branch_patch import load_wan_dual_modules

                load_wan_dual_modules(transformer, dual_path)
            else:
                from joli_pipeline.ltx_dual_branch_patch import load_dual_branch_modules

                load_dual_branch_modules(
                    transformer, dual_path,
                    allow_new_inter_cam=self._config.model.load_checkpoint_new_inter_cam)


    def _prepare_models_for_training(self) -> None:
        """Prepare models for training with Accelerate."""
        # Enable gradient checkpointing before Accelerate wraps the modules: flipping
        # flags on submodules has no DDP/Accelerate dependency, and pre-prepare avoids
        # any attribute-delegation concerns through the DDP wrapper for the plain
        # nn.Module Plücker encoder.
        if self._config.optimization.enable_gradient_checkpointing:
            self._transformer.enable_gradient_checkpointing()

        if self._deepspeed_enabled:
            self._vae = self._vae.to("cpu")
            if not self._config.acceleration.load_text_encoder_in_8bit:
                self._text_encoder = self._text_encoder.to("cpu")
            return

        prepare = self._accelerator.prepare
        self._vae = prepare(self._vae).to("cpu")
        self._transformer = prepare(self._transformer)
        # Tie the LiDAR branch's frozen base to the RGB branch (share one ~2B copy => ~3.8 GB/GPU
        # in bf16). MUST be post-prepare: prepare() does the final .to(device), which re-allocates
        # storage and would silently undo an earlier tie. Frozen base params are not in the DDP
        # reducer / optimizer, so this is purely a memory dedup with no effect on training.
        if self._config.model.dual_branch_rgb_lidar and self._config.model.dual_branch_tie_frozen_base:
            from joli_pipeline.ltx_dual_branch_patch import tie_lidar_branch_frozen_base

            freed = tie_lidar_branch_frozen_base(self._accelerator.unwrap_model(self._transformer))
            logger.info(
                f"Tied LiDAR-branch frozen base to RGB branch: freed ~{freed / 1e9:.2f} GB "
                f"({freed} bytes) of duplicated base weights."
            )
            freed_cam = self._tie_inter_cam_base()
            if freed_cam:
                logger.info(
                    f"Tied inter-camera attention base to attn1: freed ~{freed_cam / 1e9:.2f} GB "
                    f"({freed_cam} bytes)."
                )
        self._text_encoder = prepare(self._text_encoder)

        if not self._config.acceleration.load_text_encoder_in_8bit:
            self._text_encoder = self._text_encoder.to("cpu")

        # Plücker encoder lives next to the transformer and must follow it on device /
        # in autocast. We let Accelerate prepare it so DDP, mixed precision, and
        # gradient sync all "just work".


        self._init_weight_ema()


    @staticmethod
    def _find_checkpoint(checkpoint_path: str | Path, prefix: str = "lora") -> Path | None:
        """Find the checkpoint file to load, handling both file and directory paths.

        ``prefix`` is the weight-file prefix ("model" for full finetune, "lora" otherwise). It restricts
        the directory glob to the main weight files (``{prefix}_weights_step_*.safetensors``) so sibling
        artifacts saved at the same step — ``dual_branch_modules_step_*``, ``raxel_modules_step_*``,
        ``comfy_*_weights_step_*``, ``irepa_projector_*``, ``selfflow_head_*`` — are not picked up as
        ex-aequo by the max-step selection (which would load the wrong file and raise a confusing error).
        """
        checkpoint_path = Path(checkpoint_path)

        if checkpoint_path.is_file():
            if not checkpoint_path.suffix == ".safetensors":
                raise ValueError(f"Checkpoint file must have a .safetensors extension: {checkpoint_path}")
            return checkpoint_path

        if checkpoint_path.is_dir():
            # Look for the main weight files in the directory (filtered by prefix; see docstring)
            checkpoints = list(checkpoint_path.rglob(f"{prefix}_weights_step_*.safetensors"))

            if not checkpoints:
                return None

            # Sort by step number and return the latest
            def _get_step_num(p: Path) -> int:
                try:
                    return int(p.stem.split("step_")[1])
                except (IndexError, ValueError):
                    return -1

            latest = max(checkpoints, key=_get_step_num)
            return latest

        else:
            raise ValueError(f"Invalid checkpoint path: {checkpoint_path}. Must be a file or directory.")

    def _init_dataloader(self) -> None:
        """Initialize the training data loader using the strategy's data sources."""
        if self._dataset is None:
            # Get data sources from the training strategy
            data_sources = self._training_strategy.get_data_sources()


            root = self._config.data.preprocessed_data_root
            roots = [root] if isinstance(root, str) else list(root)
            if self._config.data.multi_cam:
                # One sample = one clip across the whole camera ring (per-camera sources stacked on
                # axis 1). Single-root only: the ring dataset is nuScenes-specific, and no second
                # corpus (NCore / PhysicalAI) has the 6 views.
                if len(roots) > 1:
                    raise ValueError(
                        "data.multi_cam does not support multiple preprocessed_data_root entries "
                        "(only the nuScenes ring has the 6 cameras)."
                    )
                # Sources read for the first camera only. The caption is always one per clip. When
                # only the 2nd branch carries the ring (the depth of the 6 views), the RGB branch is
                # the single front view: its latents and raxels are read for cameras[0] only, while
                # the depth latents and the (shared) ray dir are stacked for every view.
                front_only = ["conditions"]
                concat = []
                if not self._config.model.multi_cam_rgb:
                    front_only.append("latents")
                    cond = self._config.conditioning
                    if cond.dual_inject_raxel and cond.dual_raxel_latents_dir:
                        front_only.append(cond.dual_raxel_latents_dir)
                    if self._config.model.lidar_other_views_downsample > 1:
                        # Side views at reduced resolution: the depth latents and their rays are
                        # concatenated per view (mixed grids); the RGB rays are the front's only.
                        front_only.append(cond.ray_geom_rgb_dir)
                        concat = [cond.lidar_range_latents_dir, cond.ray_geom_lidar_dir]
                self._dataset = MultiCamPrecomputedDataset(
                    roots[0],
                    data_sources=data_sources,
                    cameras=self._config.data.cameras,
                    front_only_sources=tuple(front_only),
                    concat_sources=tuple(concat),
                )
            elif len(roots) > 1:
                self._dataset = MultiRootPrecomputedDataset(
                    roots,
                    data_sources=data_sources,
                )
            else:
                self._dataset = PrecomputedDataset(
                    roots[0],
                    data_sources=data_sources,
                )
            logger.debug(f"Loaded dataset with {len(self._dataset):,} samples from sources: {list(data_sources)}")


        if self._config.data.class_sampling_weights is not None:
            sampler = self._build_class_weighted_sampler()
        elif self._config.data.class_balanced_sampling:
            sampler = self._build_class_balanced_sampler()
        elif self._config.data.resume_continues_sample_order:
            # shuffle=True would leave RandomSampler.generator None, and accelerate then derives
            # its seed from the global RNG (data_loader.py:1103-1105). Pin it to cfg.seed instead,
            # so the shuffle stream is a pure function of (seed, epoch) — the precondition for
            # fast-forwarding it on a resume.
            sampler = RandomSampler(self._dataset, generator=torch.Generator().manual_seed(self._config.seed))
        else:
            sampler = None

        # Wrap so _advance_sampler_for_resume() can skip what an earlier segment already consumed.
        # No-op on a fresh run (fast_forward is never called), so a 0->N run is unaffected.
        self._resumable_sampler = None
        if sampler is not None and self._config.data.resume_continues_sample_order:
            sampler = ResumableSampler(sampler)
            self._resumable_sampler = sampler  # direct handle: accelerate rewrites dataloader.sampler

        num_workers = self._config.data.num_dataloader_workers
        dataloader = DataLoader(
            self._dataset,
            batch_size=self._config.optimization.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=num_workers > 0,
            # Keep workers alive across epochs (no respawn / dataset re-init) and deepen the
            # prefetch queue so per-step .pt I/O overlaps GPU compute. Both are no-ops without
            # workers, so guard on num_workers > 0.
            persistent_workers=(num_workers > 0 and self._config.data.persistent_workers),
            prefetch_factor=(self._config.data.prefetch_factor if num_workers > 0 else None),
        )

        if self._deepspeed_enabled:
            # Deferred to the joint prepare in _prepare_deepspeed_jointly() (DeepSpeed derives
            # train_micro_batch_size_per_gpu from this dataloader's batch_size).
            self._dataloader = dataloader
        else:
            self._dataloader = self._accelerator.prepare(dataloader)

    def _advance_sampler_for_resume(self) -> None:
        """Fast-forward the training sampler past what the earlier segment(s) already consumed.

        Must run AFTER the dataloader is prepared (``len()`` is then the per-process micro-batch
        count, which is what the loop consumes) and BEFORE the first ``iter()``. No-op on a fresh
        run. Pure function of (seed, resume step, grid) -> every rank computes the same state, so
        no collective is needed.
        """
        resume = self._config.model.resume_from_step or 0
        if resume <= 0:
            return
        if self._resumable_sampler is None:
            logger.warning(
                f"Segmented resume at step {resume}: sample order NOT fast-forwarded "
                f"(data.resume_continues_sample_order is off) — this segment REPLAYS the batches of "
                f"steps 0..{resume} of the same run. See errors.md."
            )
            return

        gas = self._config.optimization.gradient_accumulation_steps
        micro_per_epoch = len(self._dataloader)  # per-process micro-batches in one pass
        if micro_per_epoch <= 0:
            logger.warning("Segmented resume: empty dataloader — sample order not fast-forwarded.")
            return
        micro_done = resume * gas  # the loop consumes exactly one micro-batch per micro-step
        epochs = micro_done // micro_per_epoch
        # Indices consumed from the (dataset-wide) permutation by the leftover micro-batches: each
        # global micro-step takes batch_size indices on each of the num_processes ranks.
        per_micro = self._accelerator.num_processes * self._config.optimization.batch_size
        samples = (micro_done % micro_per_epoch) * per_micro
        self._resumable_sampler.fast_forward(epochs, samples)
        logger.info(
            f"Segmented resume at step {resume}: sample order fast-forwarded by {epochs} epoch(s) "
            f"+ {samples} sample(s) ({micro_per_epoch} micro-batches/epoch/rank, gas={gas}) — this "
            f"segment continues the data order instead of replaying steps 0..{resume}."
        )

    def _deepspeed_grad_norm(self) -> float | None:
        """Global (pre-clip) gradient norm, read back from the DeepSpeed engine.

        Why this exists: ``Accelerator.clip_grad_norm_`` returns ``None`` under DeepSpeed by design
        ("We cannot return the gradient norm because DeepSpeed does it"), so the ``train/grad_norm``
        metric never fired on a ZeRO run. DeepSpeed still computes the norm inside its optimizer —
        ``get_global_grad_norm()`` is the public accessor, with ``optimizer._global_grad_norm`` as the
        fallback for older versions.

        Never fatal and never noisy: any failure, missing attribute, or non-finite value (an overflow
        step, or before the first optimizer step) yields ``None``, which simply omits the metric for
        that step rather than logging a misleading 0.
        """
        try:
            engine = self._transformer  # DeepSpeedEngine after accelerator.prepare
            getter = getattr(engine, "get_global_grad_norm", None)
            value = getter() if callable(getter) else None
            if value is None:
                value = getattr(getattr(engine, "optimizer", None), "_global_grad_norm", None)
            if value is None:
                return None
            value = value.item() if hasattr(value, "item") else float(value)
            return value if math.isfinite(value) else None
        except Exception:  # noqa: BLE001 — a diagnostic metric must never break training
            return None

    def _tie_inter_cam_base(self) -> int:
        """Alias each RGB block's inter-camera attention base onto that block's ``attn1``.

        Multi-cam only, and — like the LiDAR-branch tie — only valid once the model is on its FINAL
        device/dtype, i.e. post-``prepare``. The base is a frozen warm-start copy of ``attn1`` and
        only the LoRA deltas + the gate train, so this is a pure storage dedup (~0.88 GB at 2B).
        """
        ring = self._config.model.multi_cam_rgb or self._config.model.multi_cam_lidar
        if not (ring and self._config.model.dual_branch_tie_frozen_base):
            return 0
        from joli_pipeline.ltx_dual_branch_patch import tie_inter_cam_frozen_base

        return tie_inter_cam_frozen_base(self._accelerator.unwrap_model(self._transformer))

    def _prepare_deepspeed_jointly(self) -> None:
        """DeepSpeed-only: one joint accelerator.prepare(model, optimizer, scheduler, dataloader) so
        deepspeed.initialize wraps them together (the separate prepares are skipped under DeepSpeed
        in _prepare_models_for_training / _init_optimizer / _init_dataloader). Then tie the frozen
        base — post-initialize, i.e. on the final device, like the DDP path requires it post-prepare.
        """
        self._transformer, self._optimizer, self._lr_scheduler, self._dataloader = self._accelerator.prepare(
            self._transformer, self._optimizer, self._lr_scheduler, self._dataloader
        )

        # Guard: confirm the code-side plugin + `--multi_gpu` launch actually routed to DeepSpeed
        # (the integration assumption most likely to surprise across versions). If not, ZeRO would
        # silently NOT shard.
        from accelerate.utils import DistributedType

        if self._accelerator.distributed_type != DistributedType.DEEPSPEED:
            raise RuntimeError(
                f"deepspeed_zero_stage is set but accelerator.distributed_type="
                f"{self._accelerator.distributed_type} (expected DEEPSPEED). Launch via "
                f"scripts/train_distributed.py (accelerate) so the distributed env is set."
            )

        # Tie the LiDAR branch's frozen base to the RGB branch (one ~2B copy => ~3.8 GB/GPU). Frozen
        # params are not in the ZeRO optimizer, so the tie is a pure storage dedup; see the DDP path.
        if self._config.model.dual_branch_rgb_lidar and self._config.model.dual_branch_tie_frozen_base:
            from joli_pipeline.ltx_dual_branch_patch import tie_lidar_branch_frozen_base

            freed = tie_lidar_branch_frozen_base(self._accelerator.unwrap_model(self._transformer))
            logger.info(
                f"Tied LiDAR-branch frozen base to RGB branch (DeepSpeed): freed ~{freed / 1e9:.2f} GB "
                f"({freed} bytes) of duplicated base weights."
            )
            freed_cam = self._tie_inter_cam_base()
            if freed_cam:
                logger.info(
                    f"Tied inter-camera attention base to attn1 (DeepSpeed): freed "
                    f"~{freed_cam / 1e9:.2f} GB ({freed_cam} bytes)."
                )

        self._init_weight_ema()

    # ------------------------------------------------------------------ weight EMA
    def _init_weight_ema(self) -> None:
        """Build the fp32 EMA shadow of the trainable weights (optimization.ema_enabled).

        MUST run post-prepare / post-tie: the shadow holds references to the LIVE params, which are
        only on their final device/dtype by then. Built from the ``requires_grad`` filter of the
        unwrapped transformer, so the frozen backbone is excluded by construction (it is also tied
        between the branches — shadowing it would be pointless and wrong). Under DeepSpeed the
        iREPA projectors / Self-Flow heads are folded into the transformer and are therefore
        shadowed too; under DDP they are separate modules and are not. Neither is ever loaded at
        inference, so the EMA checkpoint is unaffected either way.

        Collective when sharding (the replication gate broadcasts) — every rank calls this.
        """
        cfg = self._config.optimization
        if not cfg.ema_enabled:
            return
        from joli_pipeline.weight_ema import ShardedWeightEMA

        model = self._accelerator.unwrap_model(self._transformer)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        start_step = cfg.ema_start_step if cfg.ema_start_step is not None else cfg.lr_warmup_steps
        self._weight_ema = ShardedWeightEMA(
            named,
            decay=cfg.ema_decay,
            rank=self._accelerator.process_index,
            world_size=self._accelerator.num_processes,
            shard=cfg.ema_shard,
            ramp=cfg.ema_ramp,
            start_step=start_step,
        )
        logger.info(self._weight_ema.summary())

        # The sharded shadow is only bit-identical to a replicated one because the params are
        # replicated across ranks. Check it rather than assume it: a divergence would silently
        # corrupt the shadow (each rank would average a different trajectory) with no symptom
        # until the EMA checkpoint evaluates badly.
        if cfg.ema_shard and cfg.ema_verify_replicated:
            bad = self._weight_ema.verify_replicated()
            if bad:
                raise RuntimeError(
                    f"Weight EMA: {bad} trainable tensor(s) differ across ranks at build time — "
                    "the sharded shadow assumes replicated params. Set optimization.ema_shard=false "
                    "(one full shadow per rank) if this backend really does not replicate."
                )
            logger.info("Weight EMA: params verified bit-identical across ranks (build-time gate).")

        self._load_ema_state()

    def _ema_state_path(self, rank: int | None = None) -> Path:
        """Per-rank EMA shadow file. FIXED name (no step) so each save OVERWRITES the previous one,
        exactly like the optimizer state — only the shadow matching the newest checkpoint is kept."""
        r = self._accelerator.process_index if rank is None else rank
        return Path(self._config.output_dir) / "checkpoints" / f"ema_shadow_rank{r}.pt"

    def _save_ema_state(self) -> None:
        """Persist this rank's fp32 shadow so a segmented resume continues the SAME average.

        Called by every rank (the shadow is sharded). fp32 on purpose: reloading a bf16 round-trip
        would re-inject exactly the rounding error the fp32 shadow exists to avoid.
        """
        if self._weight_ema is None:
            return
        path = self._ema_state_path()
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(self._weight_ema.state_dict(self._global_step), tmp)
        tmp.replace(path)  # atomic overwrite (per-rank path => no cross-rank collision)
        if IS_MAIN_PROCESS:
            extra = (
                f" [+{self._accelerator.num_processes - 1} rank shard(s)]"
                if self._accelerator.num_processes > 1
                else ""
            )
            logger.info(f"Weight EMA shadow (step {self._global_step}) saved to {path.name}{extra}")

    def _load_ema_state(self) -> None:
        """Restore the shadow on a segmented resume. Degrades, never fatal: a cold shadow simply
        re-tracks the weights (it starts EQUAL to them, and the ramp re-averages within a few
        hundred steps) — the resumed run is then EMA-warm rather than EMA-exact."""
        resume = self._config.model.resume_from_step or 0
        if not self._config.model.load_checkpoint or resume <= 0 or self._weight_ema is None:
            return
        path = self._ema_state_path()
        if not path.exists():
            logger.warning(f"Segmented resume: no EMA shadow at {path.name} — the EMA restarts "
                           "from the loaded weights.")
            return
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            self._weight_ema.load_state_dict(state, expect_step=resume)
            logger.info(f"Weight EMA shadow restored from {path.name} (step {resume}).")
        except Exception as e:  # noqa: BLE001 — a stale/incompatible shadow must not block a resume
            logger.warning(f"Segmented resume: EMA shadow at {path.name} unusable ({e!r}) — the EMA "
                           "restarts from the loaded weights.")

    def _save_ema_checkpoint(self, force: bool = False) -> None:
        """Write the EMA weights as a PARALLEL checkpoint (``*_ema_step_N.safetensors``).

        Collective — every rank must call it: the shadow is sharded, so the gather needs all of
        them. Rank 0 then swaps the EMA into the live params (previous values backed up to CPU,
        one tensor at a time, so no extra VRAM), reuses the ordinary save path — identical file
        format and keys, so ``generate_val_dual.py`` loads them with no change — and restores.

        Only fires at steps in ``optimization.ema_checkpoint_steps`` (null = every ordinary
        checkpoint); ``force`` overrides it for the end-of-training / deadline saves.
        """
        ema = self._weight_ema
        if ema is None:
            return
        steps = self._config.optimization.ema_checkpoint_steps
        if not force and steps is not None and self._global_step not in steps:
            return

        state = ema.gather_to_cpu(dst=0)  # collective on EVERY rank
        if not IS_MAIN_PROCESS:
            return
        params = ema.params_by_name()
        backup = {name: params[name].detach().to("cpu", copy=True) for name in state}
        try:
            with torch.no_grad():
                for name, tensor in state.items():
                    params[name].data.copy_(tensor)
            self._save_checkpoint(suffix="_ema")
        finally:
            with torch.no_grad():
                for name, tensor in backup.items():
                    params[name].data.copy_(tensor)

    def _load_dataset_class_labels(self) -> tuple[list[str], list[str]]:
        """Load per-sample class labels for the current dataset.

        Reads ``data.class_labels_json`` (a path, or a list of paths that are merged),
        flattens all splits into a single ``stem -> class`` map, then looks up each
        dataset sample by its precomputed-file stem. Returns ``(stems, labels)`` aligned
        with the dataset's sample order. Errors out on conflicting class assignments
        across splits/files or on any stem missing from the labels JSON(s).
        """
        cfg_labels = self._config.data.class_labels_json
        labels_paths = [cfg_labels] if isinstance(cfg_labels, str) else list(cfg_labels)
        labels_paths = [Path(p).expanduser().resolve() for p in labels_paths]

        stem_to_class: dict[str, str] = {}
        for labels_path in labels_paths:
            with open(labels_path) as f:
                payload = json.load(f)
            for split_name, split_map in payload["by_split"].items():
                for stem, cls in split_map.items():
                    if stem in stem_to_class and stem_to_class[stem] != cls:
                        raise ValueError(
                            f"Conflicting class for stem '{stem}' across splits/files "
                            f"(in {labels_path}, split {split_name}): "
                            f"{stem_to_class[stem]!r} vs {cls!r}"
                        )
                    stem_to_class[stem] = cls

        first_output_key = next(iter(self._dataset.data_sources.values()))
        sample_files = self._dataset.sample_files[first_output_key]
        stems = [p.stem for p in sample_files]

        missing = [s for s in stems if s not in stem_to_class]
        if missing:
            preview = ", ".join(missing[:5])
            raise KeyError(
                f"{len(missing)} dataset stems are not present in {labels_paths} (e.g. {preview}). "
                f"Re-generate clip_classes.json so it covers the precomputed dataset."
            )

        labels = [stem_to_class[s] for s in stems]
        return stems, labels

    def _build_class_balanced_sampler(self) -> WeightedRandomSampler:
        """Build a WeightedRandomSampler that mixes 50% natural distribution + 50% uniform-per-class.

        Each sample i gets weight ``w_i = 0.5 / N + 0.5 / (K * count[class_i])`` where N is the
        dataset size and K the number of classes.
        """
        _stems, labels = self._load_dataset_class_labels()
        n = len(labels)
        counts = Counter(labels)
        k = len(counts)
        nat_w = 1.0 / n
        uni_w = {cls: 1.0 / (k * c) for cls, c in counts.items()}
        weights = [0.5 * nat_w + 0.5 * uni_w[c] for c in labels]

        effective = {cls: 0.5 * c / n + 0.5 / k for cls, c in counts.items()}
        logger.info(
            f"Class-balanced sampler: N={n} K={k} (50% natural + 50% uniform-per-class). "
            f"Counts: {dict(counts)}. Effective P(class): "
            f"{ {cls: f'{p:.1%}' for cls, p in effective.items()} }."
        )

        generator = torch.Generator().manual_seed(self._config.seed)
        return WeightedRandomSampler(weights, num_samples=n, replacement=True, generator=generator)

    def _build_class_weighted_sampler(self) -> WeightedRandomSampler:
        """Build a WeightedRandomSampler that scales each class's natural frequency by a multiplier.

        Reads ``data.class_sampling_weights`` (a dict ``{class: multiplier}``); unlisted classes
        default to multiplier 1.0. Per-sample weight is just ``multiplier[class_i]``; the resulting
        effective probability for a class becomes ``mul[c] * count[c] / sum_c' (mul[c'] * count[c'])``.
        Errors out if any user-supplied class key is unknown to the dataset's labels (typo guard).
        """
        _stems, labels = self._load_dataset_class_labels()
        n = len(labels)
        counts = Counter(labels)
        multipliers: dict[str, float] = dict(self._config.data.class_sampling_weights or {})

        unknown = [k for k in multipliers if k not in counts]
        if unknown:
            raise KeyError(
                f"class_sampling_weights references unknown classes: {unknown}. "
                f"Known classes in dataset: {sorted(counts)}."
            )

        weights = [multipliers.get(c, 1.0) for c in labels]
        total = sum(multipliers.get(c, 1.0) * cnt for c, cnt in counts.items())
        if total <= 0:
            raise ValueError(
                "All class_sampling_weights resolved to 0 — no class would be sampled. "
                "Provide at least one non-zero multiplier."
            )
        effective = {cls: multipliers.get(cls, 1.0) * cnt / total for cls, cnt in counts.items()}
        applied = {cls: multipliers.get(cls, 1.0) for cls in counts}
        logger.info(
            f"Class-weighted sampler: N={n} K={len(counts)}. "
            f"Counts: {dict(counts)}. Multipliers: {applied}. "
            f"Effective P(class): { {cls: f'{p:.1%}' for cls, p in effective.items()} }."
        )

        generator = torch.Generator().manual_seed(self._config.seed)
        return WeightedRandomSampler(weights, num_samples=n, replacement=True, generator=generator)

    def _init_lora_weights(self) -> None:
        """Initialize LoRA weights for the transformer."""
        logger.debug("Initializing LoRA weights...")
        for _, module in self._transformer.named_modules():
            if isinstance(module, (BaseTunerLayer, ModulesToSaveWrapper)):
                module.reset_lora_parameters(adapter_name="default", init_lora_weights=True)

    def _init_optimizer(self) -> None:
        """Initialize the optimizer and learning rate scheduler."""
        opt_cfg = self._config.optimization

        lr = opt_cfg.learning_rate
        param_groups = self._trainable_params
        if opt_cfg.optimizer_type == "adamw":
            # fused AdamW = a single CUDA kernel for the whole param update (vs one launch per
            # tensor) → cheaper optimizer.step with many LoRA tensors. Numerically equivalent.
            # Disabled under DeepSpeed: ZeRO wraps the client optimizer and drives the step on its
            # own (partitioned) param groups, so a fused in-place AdamW is a fragile ZeRO client.
            use_fused = opt_cfg.fused_optimizer and torch.cuda.is_available() and not self._deepspeed_enabled
            optimizer = AdamW(param_groups, lr=lr, fused=use_fused)
        elif opt_cfg.optimizer_type == "adamw8bit":
            # noinspection PyUnresolvedReferences
            from bitsandbytes.optim import AdamW8bit  # type: ignore

            optimizer = AdamW8bit(param_groups, lr=lr)
        else:
            raise ValueError(f"Unknown optimizer type: {opt_cfg.optimizer_type}")

        # Add scheduler initialization
        lr_scheduler = self._create_scheduler(optimizer)

        if self._deepspeed_enabled:
            # Joint prepare(model, optimizer, scheduler, dataloader) happens in
            # _prepare_deepspeed_jointly() (called from train() after the dataloader is built);
            # stash the raw objects here.
            self._optimizer, self._lr_scheduler = optimizer, lr_scheduler
        else:
            # noinspection PyTypeChecker
            self._optimizer, self._lr_scheduler = self._accelerator.prepare(optimizer, lr_scheduler)

    def _create_scheduler(self, optimizer: torch.optim.Optimizer) -> LRScheduler | None:
        """Create learning rate scheduler based on config."""
        scheduler_type = self._config.optimization.scheduler_type
        # Size the scheduler over the iterations actually run by this trainer instance:
        # when resuming, we only run (optimization.steps - resume_from_step) iterations,
        # so the LR should fully decay over those — not over the absolute target.
        resume = self._config.model.resume_from_step or 0
        # The LR schedule horizon may be DECOUPLED from the actual stop step: `lr_schedule_steps`
        # (if set) sizes the warmup+decay, while the training loop still stops at `optimization.steps`.
        # e.g. steps=15000 + lr_schedule_steps=30000 => the LR evolves as if heading to 30k, so it is
        # only ~halfway down its decay when training stops at 15k.
        lr_horizon = self._config.optimization.lr_schedule_steps or self._config.optimization.steps
        global_steps = max(1, lr_horizon - resume)
        warmup_global = self._config.optimization.lr_warmup_steps
        # ── Segmented-resume LR continuity ────────────────────────────────────────────────
        # global_steps already sizes the schedule over the horizon that REMAINS after a resume
        # (lr_horizon - resume). Two further corrections make the resumed segment land on the
        # SAME LR curve as an uninterrupted run instead of re-warming/re-jumping at the seam:
        #   (1) decrement the warmup by the steps already run — otherwise every segment replays
        #       the full 1e-3·lr → lr ramp from scratch;
        #   (2) for LinearLR, recompute the main-phase start_factor to the factor the reference
        #       curve holds at `resume`, f(resume)=1-(1-end)·(resume-W)/(H-W) — otherwise the
        #       main phase restarts at start_factor (1.0) and the LR jumps back up at the seam.
        # `_segment_common.sh` already bakes both into the resume config (it sets lr_warmup_steps=0
        # and start_factor=f(k)); this branch reproduces that math IN THE TRAINER so a *raw* resume
        # config that still carries the original warmup is correct too — correctness no longer
        # depends on the shell. It is a NO-OP for shell-generated configs (their warmup_global is
        # already 0, so the guard is False). The start_factor recompute is LinearLR-specific,
        # matching the shell (other schedulers get only the warmup decrement).
        # ⚠️ This reconciles the LR curve ONLY. The other two pieces of resume state are handled
        # elsewhere, and neither is free:
        #   - AdamW moments: restored by _load_optimizer_state() when the per-rank ZeRO shard matches
        #     on world_size AND step; on any mismatch it degrades to a cold optimizer (never fatal).
        #   - Sample order: train() re-runs set_seed(cfg.seed) and rebuilds the dataloader, so the
        #     sampler would restart at epoch 0 (a 25000->30000 resume replaying steps 0->5000).
        #     _advance_sampler_for_resume() fast-forwards past it — see ResumableSampler.
        # A chain is therefore LR- and data-order-equivalent to a continuous run, but still not
        # bit-identical (TF32 + non-deterministic reduction order; documented in errors.md).
        if resume > 0 and warmup_global > 0:
            if scheduler_type == "linear" and resume >= warmup_global:
                sp = dict(self._config.optimization.scheduler_params or {})
                end = float(sp.get("end_factor", 0.1))
                start = 1.0 - (1.0 - end) * (resume - warmup_global) / max(1, lr_horizon - warmup_global)
                sp["start_factor"] = start
                self._config.optimization.scheduler_params = sp
                logger.info(
                    f"Segmented resume at step {resume}: LinearLR start_factor recomputed to "
                    f"{start:.6f} for LR continuity across the seam."
                )
            warmup_global = max(0, warmup_global - resume)
            logger.info(f"Segmented resume at step {resume}: warmup decremented to {warmup_global} step(s).")
        # accelerator.prepare(scheduler) wraps it in AcceleratedScheduler, which
        # advances the inner scheduler num_processes times per optimizer step
        # (when split_batches=False, the default). Size total_iters in those
        # internal ticks so the LR schedule spans the intended global steps
        # regardless of GPU count.
        n = self._accelerator.num_processes
        steps = global_steps * n
        warmup_steps = warmup_global * n
        main_steps = max(1, steps - warmup_steps)
        params = self._config.optimization.scheduler_params or {}

        if scheduler_type is None:
            return None

        # ── Trapezoid / WSD: warmup -> constant plateau -> linear decay ───────────────────
        # Built as ONE FLAT SequentialLR (never nested inside the generic warmup wrapper
        # below: torch's SequentialLR calls `scheduler.step(0)` on its child at a milestone,
        # and SequentialLR.step() takes no argument -> a nested one would raise TypeError).
        if scheduler_type == "trapezoid":
            return self._create_trapezoid_scheduler(optimizer, dict(params), resume, lr_horizon, n)

        if scheduler_type == "linear":
            scheduler = LinearLR(
                optimizer,
                start_factor=params.pop("start_factor", 1.0),
                end_factor=params.pop("end_factor", 0.1),
                total_iters=main_steps,
                **params,
            )
        elif scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=main_steps,
                eta_min=params.pop("eta_min", 0),
                **params,
            )
        elif scheduler_type == "cosine_with_restarts":
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=params.pop("T_0", main_steps // 4),  # First restart cycle length
                T_mult=params.pop("T_mult", 1),  # Multiplicative factor for cycle lengths
                eta_min=params.pop("eta_min", 5e-5),
                **params,
            )
        elif scheduler_type == "polynomial":
            scheduler = PolynomialLR(
                optimizer,
                total_iters=main_steps,
                power=params.pop("power", 1.0),
                **params,
            )
        elif scheduler_type == "step":
            scheduler = StepLR(
                optimizer,
                step_size=params.pop("step_size", main_steps // 2),
                gamma=params.pop("gamma", 0.1),
                **params,
            )
        elif scheduler_type == "constant":
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

        if warmup_steps > 0:
            warmup = LinearLR(
                optimizer,
                start_factor=1e-3,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            if scheduler is None:
                scheduler = warmup
            else:
                scheduler = SequentialLR(
                    optimizer,
                    schedulers=[warmup, scheduler],
                    milestones=[warmup_steps],
                )

        return scheduler

    def _create_trapezoid_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        params: dict,
        resume: int,
        horizon: int,
        n: int,
    ) -> LRScheduler | None:
        """Build the trapezoid (WSD) LR schedule: linear warmup -> constant plateau -> linear decay.

        The three phase boundaries are ABSOLUTE global optimizer steps — `lr_warmup_steps`,
        `scheduler_params.decay_start_step` and the LR horizon — so the schedule is
        RESUME-INVARIANT: a segment starting at `resume` renders exactly the tail of the same
        curve an uninterrupted run would be on, whether or not the segment config zeroed the
        warmup (both readings give the same w_end = max(resume, warmup)).

        Lengths are multiplied by `n` (num_processes) for the same reason as the other
        schedulers: accelerate's AcceleratedScheduler ticks the inner scheduler once per
        process per optimizer step.
        """
        warmup_orig = self._config.optimization.lr_warmup_steps
        decay_start = int(params.pop("decay_start_step"))
        end_factor = float(params.pop("end_factor", 0.0))
        warmup_start_factor = float(params.pop("warmup_start_factor", 1e-3))

        w_end = max(resume, warmup_orig)  # absolute step where the warmup is over
        d_start = max(w_end, decay_start)  # absolute step where the decay begins
        warmup_global = max(0, warmup_orig - resume)
        plateau_global = d_start - w_end
        decay_global = max(0, horizon - d_start)

        # Resuming INSIDE the decay ramp: start from the factor the reference curve holds at
        # `resume` instead of jumping back to the top of the ramp.
        decay_from = 1.0
        if resume > decay_start:
            decay_from = 1.0 - (1.0 - end_factor) * (resume - decay_start) / max(1, horizon - decay_start)
            decay_from = max(decay_from, 1e-12)  # LinearLR requires start_factor > 0

        logger.info(
            f"Trapezoid LR (horizon {horizon}, resume {resume}): warmup {warmup_global} -> plateau "
            f"{plateau_global} -> decay {decay_global} step(s), decay_start_step {decay_start}, "
            f"start_factor {decay_from:.6f} -> end_factor {end_factor}."
        )

        segments: list[tuple[LRScheduler, int]] = []
        if warmup_global > 0:
            segments.append(
                (
                    LinearLR(
                        optimizer,
                        start_factor=warmup_start_factor,
                        end_factor=1.0,
                        total_iters=warmup_global * n,
                    ),
                    warmup_global * n,
                )
            )
        if plateau_global > 0:
            segments.append(
                (ConstantLR(optimizer, factor=1.0, total_iters=plateau_global * n), plateau_global * n)
            )
        if decay_global > 0:
            segments.append(
                (
                    LinearLR(
                        optimizer,
                        start_factor=decay_from,
                        end_factor=end_factor,
                        total_iters=decay_global * n,
                    ),
                    decay_global * n,
                )
            )

        if not segments:
            return None
        if len(segments) == 1:
            return segments[0][0]
        milestones, cursor = [], 0
        for _, ticks in segments[:-1]:
            cursor += ticks
            milestones.append(cursor)
        return SequentialLR(
            optimizer,
            schedulers=[sched for sched, _ in segments],
            milestones=milestones,
        )

    def _setup_accelerator(self) -> None:
        """Initialize the Accelerator with the appropriate settings."""
        # TF32 tensor-core matmuls on Ampere+ (free speedup for fp32 matmuls; the bulk of the
        # forward is bf16 autocast, so this mostly helps the fp32 residual/norm path). ⚠️ slightly
        # changes numerics — opt-out via acceleration.allow_tf32: false for bit-exact repro.
        if self._config.acceleration.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        ds_stage = self._config.acceleration.deepspeed_zero_stage
        self._deepspeed_enabled = bool(ds_stage)  # ZeRO stage 1/2 (None/0 = off -> plain DDP)
        # Autocast dtype for the DeepSpeed forward (DeepSpeed does NOT add Accelerate's autocast
        # wrapper, so we apply it manually in _training_step — see there).
        self._amp_dtype = torch.float16 if self._config.acceleration.mixed_precision_mode == "fp16" else torch.bfloat16
        if self._deepspeed_enabled:
            # ZeRO stage 1/2: shard optimizer states (+ gradients for stage 2) across ranks;
            # parameters stay REPLICATED so the frozen-base tie + custom dual forward keep working
            # (FSDP would flatten params and break the tie). No CPU offload -> a plain
            # `pip install deepspeed` suffices (no cpu-adam op to JIT-compile on the offline node).
            # gradient_accumulation_steps + gradient_clipping live in the plugin (the DeepSpeed
            # engine performs accumulation + clipping in accelerator.backward); do NOT also pass
            # gradient_accumulation_steps to Accelerator. The plugin sets ACCELERATE_USE_DEEPSPEED
            # so AcceleratorState routes to DEEPSPEED, reusing the torch.distributed PG from the
            # `accelerate launch --multi_gpu` launcher (no --use_deepspeed needed).
            # ⚠️ CONSEQUENCE: gas is NOT in Accelerate's GradientState, so gradient_state.num_steps
            # stays 1 and accumulate() marks every micro-step sync_gradients=True. We deliberately
            # keep it this way (so accumulate() never enters engine.no_sync(), which on multi-GPU
            # would skip DeepSpeed's per-micro-step loss scaling) and instead gate the LR
            # scheduler.step() on is_optimization_step in the train loop (see ~L281). Passing gas to
            # the Accelerator here would fix the scheduler but break grad accumulation on >1 GPU.
            from accelerate.utils import DeepSpeedPlugin

            ds_plugin = DeepSpeedPlugin(
                zero_stage=ds_stage,
                gradient_accumulation_steps=self._config.optimization.gradient_accumulation_steps,
                gradient_clipping=self._config.optimization.max_grad_norm,
                offload_optimizer_device="none",
                offload_param_device="none",
                zero3_init_flag=False,
            )
            self._accelerator = Accelerator(
                mixed_precision=self._config.acceleration.mixed_precision_mode,
                deepspeed_plugin=ds_plugin,
            )
        else:
            self._accelerator = Accelerator(
                mixed_precision=self._config.acceleration.mixed_precision_mode,
                gradient_accumulation_steps=self._config.optimization.gradient_accumulation_steps,
            )

        # Log information about distributed training
        if self._accelerator.num_processes > 1:
            logger.info(f"Distributed training enabled with {self._accelerator.num_processes} processes")
            logger.info(f"Local batch size: {self._config.optimization.batch_size}")
            logger.info(f"Global batch size: {self._config.optimization.batch_size * self._accelerator.num_processes}")

    @torch.no_grad()
    @torch.compiler.set_stance("force_eager")
    def _sample_videos(self, progress: Progress) -> list[Path] | None:
        """Run validation by generating images from validation prompts."""

        self._vae.to(self._accelerator.device)
        # Model is already in the correct device if loaded in 8-bit.
        if not self._config.acceleration.load_text_encoder_in_8bit:
            self._text_encoder.to(self._accelerator.device)

        use_images = self._config.validation.images is not None

        pipeline = LTXConditionPipeline(
            scheduler=deepcopy(self._scheduler),
            vae=self._accelerator.unwrap_model(self._vae),
            text_encoder=self._accelerator.unwrap_model(self._text_encoder),
            tokenizer=self._tokenizer,
            transformer=self._accelerator.unwrap_model(self._transformer),
        )
        pipeline.set_progress_bar_config(disable=True)

        # Create a task in the sampling progress
        task = progress.add_task(
            "sampling",
            total=len(self._config.validation.prompts),
        )

        output_dir = Path(self._config.output_dir) / "samples"
        output_dir.mkdir(exist_ok=True, parents=True)

        video_paths = []
        i = 0
        for j, prompt in enumerate(self._config.validation.prompts):
            generator = torch.Generator(device=self._accelerator.device).manual_seed(self._config.validation.seed)

            # Generate video
            width, height, frames = self._config.validation.video_dims

            pipeline_inputs = {
                "prompt": prompt,
                "negative_prompt": self._config.validation.negative_prompt,
                "width": width,
                "height": height,
                "num_frames": frames,
                "frame_rate": self._config.validation.fps,
                "num_inference_steps": self._config.validation.inference_steps,
                "guidance_scale": self._config.validation.guidance_scale,
                "generator": generator,
                "output_reference_comparison": True,
            }

            # Load and add first frame image, if provided
            if use_images:
                image_path = self._config.validation.images[j]
                image = open_image_as_srgb(image_path)
                # PIL Image.size is (width, height); torchvision center_crop wants (height, width).
                if image.size != (width, height):
                    # Resize and center crop the image to match the validation video dimensions
                    image = F.resize(image, size=min(width, height))
                    image = F.center_crop(image, output_size=(height, width))
                pipeline_inputs["image"] = image

            # Load and add reference video, if provided
            if self._config.validation.reference_videos is not None:
                video_path = self._config.validation.reference_videos[j]
                ref_video = read_video(video_path)[0][:frames]
                pipeline_inputs["reference_video"] = ref_video

            with autocast(self._accelerator.device.type, dtype=torch.bfloat16):
                result = pipeline(**pipeline_inputs)
                videos = result.frames

            for video in videos:
                video_path = output_dir / f"step_{self._global_step:06d}_{i}.mp4"
                export_to_video(video, str(video_path), fps=self._config.validation.fps)
                video_paths.append(video_path)
                i += 1
            progress.update(task, advance=1)

        progress.remove_task(task)

        # Move unused components back to CPU.
        self._vae.to("cpu")
        if not self._config.acceleration.load_text_encoder_in_8bit:
            self._text_encoder.to("cpu")

        rel_outputs_path = output_dir.relative_to(self._config.output_dir)
        logger.info(f"Validation samples for step {self._global_step} saved in {rel_outputs_path}")
        return video_paths

    @staticmethod
    def _log_training_stats(stats: TrainingStats) -> None:
        """Log training statistics."""
        stats_str = (
            "Training Statistics:\n"
            f" - Total time: {stats.total_time_seconds / 60:.1f} minutes\n"
            f" - Training time: {stats.training_time / 60:.1f} minutes\n"
            f" - Training speed: {stats.steps_per_second:.2f} steps/second\n"
            f" - Samples/second: {stats.samples_per_second:.2f}\n"
            f" - Peak GPU memory: {stats.peak_gpu_memory_gb:.2f} GB"
        )
        if stats.compilation_time_seconds is not None:
            stats_str += f"\n - Compilation time: {stats.compilation_time_seconds:.1f} seconds\n"
        if stats.num_processes > 1:
            stats_str += f"\n - Number of processes: {stats.num_processes}\n"
            stats_str += f" - Global batch size: {stats.global_batch_size}"
        logger.info(stats_str)

    def _save_checkpoint(self, suffix: str = "") -> Path:
        """Save the model weights.

        ``suffix`` (e.g. ``"_ema"``) is inserted before ``_step_`` in EVERY file this writes, so a
        parallel set of weights can be saved next to the ordinary one without colliding. The format
        and the tensor keys are untouched — an ``_ema`` checkpoint loads exactly like a raw one.
        A suffixed save stays out of the ``keep_last_n`` bookkeeping (it is not the run's checkpoint
        lineage; deleting it must never be triggered by the raw rotation).
        """

        if self._config.model.backbone != "ltx" and not suffix:
            return self._save_wan_checkpoint()

        # Create checkpoints directory if it doesn't exist
        save_dir = Path(self._config.output_dir) / "checkpoints"
        save_dir.mkdir(exist_ok=True, parents=True)

        # Create filename with step number
        prefix = "model" if self._config.model.training_mode == "full" else "lora"
        filename = f"{prefix}_weights{suffix}_step_{self._global_step:05d}.safetensors"
        saved_weights_path = save_dir / filename
        rel_saved_weights_path = saved_weights_path.relative_to(self._config.output_dir)

        # Get model state dict
        unwrapped_model = self._accelerator.unwrap_model(self._transformer)

        if self._config.model.training_mode == "full":
            state_dict = unwrapped_model.state_dict()
            save_file(state_dict, saved_weights_path)
            logger.info(f"Model weights for step {self._global_step} saved in {rel_saved_weights_path}")
        elif self._config.model.training_mode == "lora":
            state_dict = get_peft_model_state_dict(unwrapped_model)
            # Adjust layer names to standard formatting.
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
            LTXConditionPipeline.save_lora_weights(
                save_directory=save_dir,
                transformer_lora_layers=state_dict,
                weight_name=filename,
            )
            logger.info(f"LoRA weights for step {self._global_step} saved in {rel_saved_weights_path}")
        else:
            raise ValueError(f"Unknown training mode: {self._config.model.training_mode}")


        if self._config.model.dual_branch_rgb_lidar:
            dual_path = save_dir / f"dual_branch_modules{suffix}_step_{self._global_step:05d}.safetensors"
            if self._config.model.backbone != "ltx":
                from joli_pipeline.wan_dual_branch_patch import save_wan_dual_modules

                save_wan_dual_modules(unwrapped_model, dual_path)
            else:
                from joli_pipeline.ltx_dual_branch_patch import save_dual_branch_modules

                save_dual_branch_modules(unwrapped_model, dual_path)
            logger.info(f"Dual-branch modules saved to {dual_path.relative_to(self._config.output_dir)}")


        # Keep track of checkpoint paths, and cleanup old checkpoints if needed. A suffixed
        # (EMA) save is deliberately NOT part of that lineage — see the docstring.
        if not suffix:
            self._checkpoint_paths.append(saved_weights_path)
            self._cleanup_checkpoints()

        return saved_weights_path

    def _cleanup_checkpoints(self) -> None:
        """Clean up old checkpoints."""
        if 0 < self._config.checkpoints.keep_last_n < len(self._checkpoint_paths):
            checkpoints_to_remove = self._checkpoint_paths[: -self._config.checkpoints.keep_last_n]
            for old_checkpoint in checkpoints_to_remove:
                if old_checkpoint.exists():
                    old_checkpoint.unlink()
                    logger.debug(f"Removed old checkpoints: {old_checkpoint}")
            # Update the list to only contain kept checkpoints
            self._checkpoint_paths = self._checkpoint_paths[-self._config.checkpoints.keep_last_n :]

    def _save_wan_checkpoint(self) -> Path:
        """Rank 0 publishes weights only after all step-specific optimizer shards are durable."""
        from joli_pipeline.wan_checkpoint import (
            marker_path, publish_checkpoint, prune_optimizer_states, validate_checkpoint,
        )
        from joli_pipeline.wan_dual_branch_patch import save_wan_dual_modules

        root = Path(self._config.output_dir) / "checkpoints"
        step, world_size = self._global_step, self._accelerator.num_processes
        path = root / f"lora_weights_step_{step:05d}.safetensors"
        if marker_path(root, step).exists():
            validate_checkpoint(root, step, world_size)
            return path
        root.mkdir(parents=True, exist_ok=True)
        model = self._accelerator.unwrap_model(self._transformer)
        state = {f"transformer.{k.replace('_orig_mod.', '')}": v.contiguous()
                 for k, v in get_peft_model_state_dict(model).items()}
        tmp = path.with_suffix(".safetensors.tmp")
        save_file(state, str(tmp))
        tmp.replace(path)
        dual = root / f"dual_branch_modules_step_{step:05d}.safetensors"
        tmp = dual.with_suffix(".safetensors.tmp")
        save_wan_dual_modules(model, tmp)
        tmp.replace(dual)
        publish_checkpoint(root, step, world_size)
        prune_optimizer_states(root, world_size)
        logger.info(f"Published complete Wan checkpoint at step {step} ({world_size} AdamW shards)")
        return path

    def _optimizer_state_path(self, rank: int | None = None) -> Path:
        """Per-rank optimizer-state file. FIXED name (no step) so each save OVERWRITES the previous
        one — only the optimizer matching the newest checkpoint is kept."""
        r = self._accelerator.process_index if rank is None else rank
        return Path(self._config.output_dir) / "checkpoints" / f"optimizer_state_rank{r}.pt"

    def _save_optimizer_state(self) -> None:
        """Persist the AdamW moments so a segmented resume continues WARM instead of restarting cold.

        Wan writes step-specific shards and waits for every rank before rank 0 publishes a manifest.
        The legacy fixed-name behaviour below applies only to LTX.

        Called by EVERY rank (unlike _save_checkpoint, which is rank-0 only): under DeepSpeed ZeRO-1/2
        the optimizer state is PARTITIONED per rank, so each rank must write its own shard (and load
        it back at the same world size). Under DDP the shards are replicated but per-rank files keep a
        single code path. The fixed filename OVERWRITES the previous save at every checkpoint, so the
        stored optimizer always matches the newest weights (resume picks the newest checkpoint).
        Scheduler state is deliberately NOT saved — the LR curve is rebuilt+reconciled in
        _create_scheduler on resume (warmup decrement + LinearLR start_factor recompute)."""
        if self._optimizer is None:
            return
        if self._config.model.backbone != "ltx":
            from joli_pipeline.wan_checkpoint import record_optimizer

            record_optimizer(Path(self._config.output_dir) / "checkpoints", self._global_step,
                             self._accelerator.process_index, self._accelerator.num_processes,
                             self._optimizer.state_dict())
            # Rank 0 must not publish before another rank has finished its shard/receipt.
            self._accelerator.wait_for_everyone()
            return
        path = self._optimizer_state_path()
        path.parent.mkdir(exist_ok=True, parents=True)
        payload = {
            "step": self._global_step,
            "world_size": self._accelerator.num_processes,
            "optimizer": self._optimizer.state_dict(),
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)  # atomic overwrite (per-rank path => no cross-rank collision)
        if IS_MAIN_PROCESS:
            extra = f" [+{self._accelerator.num_processes - 1} rank shard(s)]" if self._accelerator.num_processes > 1 else ""
            logger.info(
                f"Optimizer state (step {self._global_step}) saved to "
                f"{path.relative_to(self._config.output_dir)}{extra}"
            )

    def _load_optimizer_state(self) -> None:
        """Restore AdamW moments on a segmented resume (counterpart of _save_optimizer_state).

        Wan requires a published checkpoint and refuses every cold fallback described below for LTX.

        No-op unless we are resuming (model.load_checkpoint set) and a matching per-rank optimizer
        file exists at the SAME world size and step. On ANY mismatch (different GPU count → the ZeRO
        shards are incompatible, wrong/absent/corrupt file, or a load error) it logs and falls back to
        a cold optimizer — never fatal, so a resume can never be blocked by optimizer state."""
        resume = self._config.model.resume_from_step or 0
        # Only a genuine segmented resume (resume_from_step > 0) restores moments. A load_checkpoint
        # WITHOUT resume_from_step is a fresh fine-tune from pretrained weights — cold AdamW is intended.
        if not self._config.model.load_checkpoint or resume <= 0 or self._optimizer is None:
            return
        strict = self._config.model.backbone != "ltx"
        if strict:
            from joli_pipeline.wan_checkpoint import optimizer_path, validate_checkpoint

            root = self._wan_resume_root
            validate_checkpoint(root, resume, self._accelerator.num_processes)
            path = optimizer_path(root, resume, self._accelerator.process_index)
        else:
            path = self._optimizer_state_path()
        if not path.exists():
            if strict:
                raise FileNotFoundError(f"Wan resume requires optimizer state: {path}")
            logger.warning(f"Segmented resume: no optimizer state at {path.name} — AdamW restarts cold.")
            return
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001 — any read failure must degrade to cold, not crash the run
            if strict:
                raise RuntimeError(f"Cannot read Wan optimizer state: {path}") from e
            logger.warning(f"Segmented resume: could not read optimizer state ({e}) — AdamW restarts cold.")
            return
        saved_ws, saved_step = payload.get("world_size"), payload.get("step")
        if strict and (saved_ws, saved_step, payload.get("rank")) != (
                self._accelerator.num_processes, resume, self._accelerator.process_index):
            raise ValueError(f"Wan optimizer step/world_size/rank mismatch: {path}")
        if saved_ws != self._accelerator.num_processes:
            logger.warning(
                f"Segmented resume: optimizer state world_size {saved_ws} != current "
                f"{self._accelerator.num_processes} (ZeRO shards are per-rank) — AdamW restarts cold."
            )
            return
        if resume and saved_step != resume:
            logger.warning(
                f"Segmented resume: optimizer state step {saved_step} != resume_from_step {resume} "
                f"— AdamW restarts cold (avoids a moments/weights mismatch)."
            )
            return
        state = payload["optimizer"]
        # ⚠️ DeepSpeed ZeRO-1/2 does NOT accept a plain state dict: `DeepSpeedZeroOptimizer.load_state_dict`
        # takes a LIST of per-partition shards and reads `state_dict_list[dp_rank]` (stage_1_and_2.py:
        # _load_legacy_checkpoint). Handing it our dict raised `KeyError: <rank>` on every rank, which the
        # except below turned into a silent cold restart — 25 resumes out of 25 ran cold before this was
        # found (errors.md 2026-08-18). Rebuild the rank-indexed list; with `elastic_checkpoint` False
        # (DeepSpeed's default, and we never set it) the rigid path reads ONLY our own entry, so the other
        # slots stay None. The shard is recognised by its ZeRO signature key, not by an isinstance() on the
        # optimizer, so an accelerate/DeepSpeed wrapper in between changes nothing.
        if isinstance(state, dict) and "base_optimizer_state" in state:
            if not isinstance(state["base_optimizer_state"], dict):
                if strict:
                    raise RuntimeError("Wan resume cannot restore an elastic ZeRO shard; refusing cold restart")
                logger.warning(
                    "Segmented resume: ZeRO shard is ELASTIC (base_optimizer_state is not a dict) — "
                    "restoring it needs ALL ranks' shards on every rank, which is not implemented. "
                    "AdamW RESTARTS COLD."
                )
                return
            shards: list[dict | None] = [None] * self._accelerator.num_processes
            shards[self._accelerator.process_index] = state
            state = shards
        # ⚠️ ONLY the moments must survive this load — never the hyperparameters, and above all never
        # `lr`. Under ZeRO-1 with `elastic_checkpoint` False, `base_optimizer_state` is AdamW's FULL
        # `state_dict()`, so `load_state_dict` REWRITES `param_groups` with the PREVIOUS leg's values.
        # That is not cosmetic: `_create_scheduler` already ran (train() calls _init_optimizer well
        # before this), and `torch.optim.lr_scheduler.LinearLR.get_lr()` is MULTIPLICATIVE on the live
        # `group["lr"]` rather than recomputed from `base_lrs`. A leg that ended on `end_factor: 0.0`
        # therefore hands us `lr == 0`, and `0 x ratio == 0` pins the LR to zero for the WHOLE segment:
        # the run completes, logs `train/learning_rate: 0`, and its final checkpoint is byte-identical
        # to the warm start (ltx2b_dual_cadrop_leg2, 15 h burnt — errors.md 2026-09-01). Snapshot the
        # hyperparameters the scheduler is driving and put them back verbatim.
        hyper_before = [{k: v for k, v in g.items() if k != "params"} for g in self._optimizer.param_groups]
        try:
            self._optimizer.load_state_dict(state)
        except Exception as e:  # noqa: BLE001 — DeepSpeed/version incompatibility must degrade, not crash
            if strict:
                raise RuntimeError("Wan optimizer restore failed; refusing cold restart") from e
            logger.warning(
                f"Segmented resume: optimizer load_state_dict failed ({e!r}) — AdamW RESTARTS COLD. "
                "This is not fatal but the segment loses its moments: check the resume log for "
                "'resume continues warm' before trusting a chained run."
            )
            return
        clobbered = []
        for group, saved in zip(self._optimizer.param_groups, hyper_before, strict=False):
            for key, value in saved.items():
                if group.get(key) != value:
                    clobbered.append(f"{key}: {group.get(key)!r} -> {value!r}")
                group[key] = value
        if clobbered and IS_MAIN_PROCESS:
            logger.info(
                "Segmented resume: optimizer hyperparameters restored after the state load "
                f"({', '.join(clobbered)}). The checkpoint's values are DISCARDED on purpose — the LR "
                "belongs to the scheduler this segment just built, not to the previous leg."
            )
        if IS_MAIN_PROCESS:
            logger.info(f"Restored optimizer state (AdamW moments) from step {saved_step} — resume continues warm.")

    def _save_config(self) -> None:
        """Save the training configuration as a YAML file in the output directory."""
        if not IS_MAIN_PROCESS:
            return

        config_path = Path(self._config.output_dir) / "training_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(self._config.model_dump(), f, default_flow_style=False, indent=2)

        logger.info(f"Training configuration saved to: {config_path.relative_to(self._config.output_dir)}")

    def _init_wandb(self) -> None:
        """Initialize Weights & Biases run."""
        if not self._config.wandb.enabled or not IS_MAIN_PROCESS:
            self._wandb_run = None
            return

        wandb_config = self._config.wandb
        # A 30k-step run is split across ~6 chained SLURM jobs. Without a FIXED id each job would
        # create its own W&B run and the curve would arrive in six disconnected pieces. A deterministic
        # id derived from the output_dir + resume="allow" makes every segment append to ONE run
        # (offline too: `wandb sync` of the per-job dirs merges them by id).
        run_name = Path(self._config.output_dir).name
        run_id = os.environ.get("LTXV_WANDB_RUN_ID") or hashlib.sha1(
            run_name.encode()).hexdigest()[:16]
        run = wandb.init(
            project=wandb_config.project,
            entity=wandb_config.entity,
            name=run_name,
            id=run_id,
            resume="allow",
            tags=wandb_config.tags,
            config=self._config.model_dump(),
        )
        self._wandb_run = run
        logger.info(f"W&B run '{run_name}' id={run_id} (resume=allow — chain segments merge into one)")

    def _log_metrics(self, metrics: dict[str, float]) -> None:
        """Log metrics to Weights & Biases."""
        if self._wandb_run is not None:
            # step=global_step, not W&B's auto-incrementing counter: on a resumed segment that counter
            # restarts and the segments would overlay instead of continuing.
            self._wandb_run.log(metrics, step=self._global_step)


    def _log_validation_videos(self, video_paths: list[Path], prompts: list[str]) -> None:
        """Log validation videos to Weights & Biases."""
        if not self._config.wandb.log_validation_videos or self._wandb_run is None:
            return

        # Create lists of videos with their captions
        validation_videos = [
            wandb.Video(str(video_path), caption=prompt, format="mp4")
            for video_path, prompt in zip(video_paths, prompts, strict=False)
        ]

        # Log all videos at once
        self._wandb_run.log(
            {
                "validation_videos": validation_videos,
            },
            step=self._global_step,
        )


def _selftest_resumable_sampler() -> None:
    """CPU gate for the segmented-resume sample order (no model, no GPU).

    Run with ``python -m ltxv_trainer.trainer``. Proves (a) the bug it fixes — a resumed segment
    without fast-forward replays the run's own first epochs — and (b) that the fast-forward
    continues the stream exactly at epoch granularity, rotates correctly inside an epoch, keeps
    ``__len__`` and the permutation intact, and composes across a multi-link chain.
    """
    n, epochs_done, k = 64, 3, 7

    def fresh() -> ResumableSampler:
        return ResumableSampler(RandomSampler(list(range(n)), generator=torch.Generator().manual_seed(42)))

    print("== segmented-resume sample-order CPU gate ==")

    # Reference: an UNINTERRUPTED run, and what it would see after `epochs_done` passes.
    cont = fresh()
    for _ in range(epochs_done):
        list(cont)
    cont_next = [list(cont) for _ in range(2)]

    # (a) The bug: a resume WITHOUT fast-forward replays the run's own epoch 0.
    naive_sampler = fresh()
    naive = [list(naive_sampler) for _ in range(2)]
    control = fresh()
    assert naive == [list(control) for _ in range(2)], "control: a fresh sampler must be deterministic"
    assert naive != cont_next, "control: replaying epoch 0 must differ from continuing"
    print(f"  bug reproduced: un-advanced resume replays epoch 0 (first idx {naive[0][:5]} "
          f"vs continuation {cont_next[0][:5]})")

    # (b) Fast-forward at an epoch boundary == exact continuation.
    res = fresh()
    res.fast_forward(epochs_done, 0)
    assert [list(res) for _ in range(2)] == cont_next, "epoch fast-forward is not an exact continuation"
    print(f"  epoch fast-forward exact over {epochs_done} epoch(s) + 2 checked epochs")

    # (c) Intra-epoch rotation: same permutation, head moved to the tail, first epoch only.
    a = fresh()
    a.fast_forward(epochs_done, 0)
    ep_a = list(a)
    b = fresh()
    b.fast_forward(epochs_done, k)
    ep_b = list(b)
    assert len(ep_b) == n == len(b), "rotation changed the sampler length"
    assert sorted(ep_b) == list(range(n)), "rotation broke the permutation"
    assert ep_b == ep_a[k:] + ep_a[:k], "rotation offset is wrong"
    assert list(b) == list(a), "rotation must apply to the FIRST resumed epoch only"
    print(f"  rotation by {k}: length {n} kept, permutation intact, one-shot")

    # (d) Determinism + chain composition (a 3-link chain lands where a 1-link one does).
    c = fresh()
    c.fast_forward(epochs_done, k)
    assert list(c) == ep_b, "fast-forward is not deterministic"
    d = fresh()
    d.fast_forward(1, 0)
    d.fast_forward(1, 0)
    d.fast_forward(epochs_done - 2, 0)
    assert list(d) == ep_a, "chained fast-forwards do not compose"
    print("  deterministic + chain-composable")

    # (e) Works on the weighted samplers too (generator delegation for accelerate's hasattr hook).
    w = ResumableSampler(
        WeightedRandomSampler([1.0] * n, num_samples=n, replacement=True,
                              generator=torch.Generator().manual_seed(42))
    )
    assert w.generator is not None, "accelerate detects the RNG hook via hasattr(sampler, 'generator')"
    w_cont = ResumableSampler(
        WeightedRandomSampler([1.0] * n, num_samples=n, replacement=True,
                              generator=torch.Generator().manual_seed(42))
    )
    for _ in range(epochs_done):
        list(w_cont)
    w.fast_forward(epochs_done, 0)
    assert list(w) == list(w_cont), "weighted sampler fast-forward is not an exact continuation"
    print("  WeightedRandomSampler path OK (generator delegated, fast-forward exact)")

    print("ALL GREEN")


if __name__ == "__main__":
    _selftest_resumable_sampler()
