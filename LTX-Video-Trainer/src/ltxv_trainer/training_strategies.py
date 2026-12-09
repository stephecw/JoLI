# Modified for JoLI from Lightricks/LTX-Video-Trainer (Apache-2.0).

"""Training strategies for different conditioning modes.

This module implements the Strategy Pattern to handle different training modes:
- Standard training (no conditioning)
- Reference video training (IC-LoRA mode)

Each strategy encapsulates the specific logic for preparing batches, model inputs, and loss computation.
"""

import random
import zlib
from abc import ABC, abstractmethod
from typing import Any

import torch
from pydantic import BaseModel, computed_field
from torch import Tensor

from ltxv_trainer import logger
from ltxv_trainer.config import ConditioningConfig
from ltxv_trainer.ltxv_utils import get_rope_scale_factors, prepare_video_coordinates
from ltxv_trainer.timestep_samplers import TimestepSampler

DEFAULT_FPS = 24  # Default frames per second for video missing in the FPS metadata


def _batch_fps(fps: Tensor | None, default: float, stream: str = "") -> float:
    """The batch's fps, warning when the batch is not homogeneous.

    ``rope_interpolation_scale`` is derived ONCE per batch from a single fps value, so a batch
    mixing two fps silently applies one sample's temporal scale to all of them. Every strategy
    needs this check; it lived as four copy-pasted blocks and the fourth (joint RGB+LiDAR) was
    written without the homogeneity test, hence this shared helper.

    Warns rather than raises, keeping the behaviour the strategies have always had.
    """
    if fps is None:
        return default
    if not torch.all(fps == fps[0]):
        logger.warning(
            f"Different FPS values found in the batch{stream}. "
            f"Found: {fps.tolist()}, using the first one: {fps[0].item()}"
        )
    return fps[0].item()


def lidar_branch_drop_decision(seed: int, opt_step: int, p: float) -> bool:
    """Pure per-optimizer-step LiDAR-branch-drop decision (train-time rgb_only ablation).

    Deterministic in ``(seed, opt_step)`` so it is identical on every rank and STABLE across chained
    resume segments: the decision for absolute optimizer step N is the same whether N is reached in a
    single 30k run or in the 2nd/3rd link of a 3x10k chain (the key is the absolute step, not a
    per-run counter). The caller broadcasts the result from rank 0 as the authoritative value.
    """
    if p <= 0.0:
        return False
    g = torch.Generator()
    g.manual_seed(int(seed) + int(opt_step))
    return bool((torch.rand(1, generator=g) < p).item())


class TrainingBatch(BaseModel):
    """Container for prepared training data.

    This model holds all the prepared data needed for a training step,
    organized in a way that's agnostic to the specific training strategy.
    """

    # Core latent data
    latents: Tensor  # The main latent input to the transformer
    targets: Tensor  # The target values for loss computation

    # Text conditioning
    prompt_embeds: Tensor  # Text embeddings
    prompt_attention_mask: Tensor  # Attention mask for text

    # Timestep information
    timesteps: Tensor  # Timestep values for the transformer
    sigmas: Tensor  # Noise schedule values

    # Conditioning information
    conditioning_mask: Tensor  # Boolean mask: True = conditioning token, False = target token

    # Video metadata
    num_frames: int  # Number of frames in the video
    height: int  # Height of the video latents
    width: int  # Width of the video latents
    fps: float  # Frames per second

    # Model input parameters
    rope_interpolation_scale: list[float]  # Scaling factors for positional embeddings
    video_coords: Tensor | None = None  # Optional explicit video coordinates

    # Trajectory conditioning (Fourier embedding, optional)
    trajectory_context: Tensor | None = None  # (B, 1, traj_dim); passed to patched transformer

    # Joint RGB+raxel generation (optional). `latents` holds the concatenated
    # (B, L, rgb+raxel) noised stream and `targets` the RGB velocity target; the
    # fields below carry the raxel half + the two independent timesteps and the
    # per-sample CFG drop masks.
    targets_raxel: Tensor | None = None  # (B, L, raxel) raxel velocity target
    timesteps_raxel: Tensor | None = None  # (B,) raxel timestep (s_r * 1000)
    sigmas_raxel: Tensor | None = None  # (B, 1, 1) raxel noise level s_r
    rgb_drop_mask: Tensor | None = None  # (B,) bool: replace RGB input with rgb_null
    raxel_drop_mask: Tensor | None = None  # (B,) bool: replace raxel input with raxel_null

    # Dual-branch RGB+LiDAR generation (conditioning.mode='joint_rgb_lidar'). `latents`/`targets`/
    # `timesteps` hold the RGB stream; the LiDAR stream + per-token ray geometry + RGB raxel
    # conditioning live here.
    latents_lidar: Tensor | None = None        # (B, L_lidar, 128) noised LiDAR range-image latents
    targets_lidar: Tensor | None = None        # (B, L_lidar, 128) LiDAR velocity target
    timesteps_lidar: Tensor | None = None      # (B, L_lidar) LiDAR per-token timestep (s_lidar*1000)
    rays_rgb: Tensor | None = None             # (B, L_rgb, 6) [o,d] ego-0 frame, RGB tokens
    rays_lidar: Tensor | None = None           # (B, L_lidar, 6) [o,d] ego-0 frame, LiDAR tokens
    lidar_num_frames: int | None = None
    lidar_height: int | None = None
    lidar_width: int | None = None
    lidar_rope_interpolation_scale: list[float] | None = None
    lidar_drop_mask: Tensor | None = None      # (B,) bool: replace LiDAR input with lidar_null
    raxel_context: Tensor | None = None        # (B, L_rgb, 128) RGB-branch raxel conditioning (ada)
    rabeam_context: Tensor | None = None       # (B, L_lidar, 128) LiDAR-branch rabeam conditioning (ada)

    # Multi-camera ring (data.multi_cam). The RGB-side tensors above (latents/targets/timesteps/
    # rays_rgb/raxel_context) carry n_cams views FLATTENED into the token axis, canonical order
    # (cam, t, h, w) -> L_rgb == num_cameras * num_frames * height * width. num_frames/height/width
    # stay PER CAMERA. 1 = the ordinary single-view case.
    num_cameras: int = 1
    # Same contract on the 2nd branch (the depth ring): latents_lidar/targets_lidar/timesteps_lidar/
    # rays_lidar carry num_cameras_lidar views flattened in (cam, t, h, w) order; the lidar_* grid
    # meta stays PER CAMERA. 1 = a LiDAR range image or a single-view depth.
    num_cameras_lidar: int = 1


    @computed_field
    @property
    def batch_size(self) -> int:
        """Compute batch size from latents tensor."""
        return self.latents.shape[0]

    @computed_field
    @property
    def sequence_length(self) -> int:
        """Compute sequence length from latents tensor."""
        return self.latents.shape[1]

    model_config = {"arbitrary_types_allowed": True}  # Allow torch.Tensor type


class TrainingStrategy(ABC):
    """Abstract base class for training strategies.

    Each strategy encapsulates the logic for a specific training mode,
    handling batch preparation, model input preparation, and loss computation.
    """

    def __init__(self, conditioning_config: ConditioningConfig):
        """Initialize strategy with conditioning configuration.

        Args:
            conditioning_config: Configuration for conditioning behavior
        """
        self.conditioning_config = conditioning_config

    @abstractmethod
    def get_data_sources(self) -> list[str] | dict[str, str]:
        """Get the required data sources for this training strategy.

        Returns:
            Dictionary mapping data directory names to output keys for the dataset
        """

    @abstractmethod
    def prepare_batch(self, batch: dict[str, Any], timestep_sampler: TimestepSampler) -> TrainingBatch:
        """Prepare a raw data batch for training.

        Args:
            batch: Raw batch data from the dataset
            timestep_sampler: Sampler for generating timesteps and noise

        Returns:
            Prepared training batch with all necessary data
        """

    def _create_timesteps_from_conditioning_mask(
        self, conditioning_mask: Tensor, sampled_timestep_values: Tensor
    ) -> Tensor:
        """Create timesteps based on conditioning mask.

        Args:
            conditioning_mask: Boolean mask of shape (batch_size, sequence_length),
            where True = conditioning, False = target.
            sampled_timestep_values: Sampled timestep values for target tokens of shape (batch_size,)

        Returns:
            Timesteps tensor with 0 for conditioning tokens, sampled values for target tokens
        """
        # Expand sampled values to match conditioning mask shape
        expanded_timesteps = sampled_timestep_values.unsqueeze(1).expand_as(conditioning_mask)

        # Use conditioning mask to select between 0 (conditioning) and sampled values (target)
        return torch.where(conditioning_mask, 0, expanded_timesteps)

    def _create_first_frame_conditioning_mask(
        self, batch_size: int, sequence_length: int, height: int, width: int, device: torch.device
    ) -> Tensor:
        """Create conditioning mask for first frame conditioning.

        Returns:
            Boolean mask where True indicates first frame tokens (if conditioning is enabled)
        """
        conditioning_mask = torch.zeros(batch_size, sequence_length, dtype=torch.bool, device=device)

        if (
            self.conditioning_config.first_frame_conditioning_p > 0
            and random.random() < self.conditioning_config.first_frame_conditioning_p
        ):
            first_frame_end_idx = height * width
            if first_frame_end_idx < sequence_length:
                conditioning_mask[:, :first_frame_end_idx] = True

        return conditioning_mask

    @staticmethod
    def prepare_model_inputs(batch: TrainingBatch) -> dict[str, Any]:
        """Prepare inputs for the transformer model.

        Args:
            batch: Prepared training data

        Returns:
            Dictionary of keyword arguments for the transformer forward call
        """

        inputs = {
            "hidden_states": batch.latents,
            "encoder_hidden_states": batch.prompt_embeds,
            "timestep": batch.timesteps,
            "encoder_attention_mask": batch.prompt_attention_mask,
            "num_frames": batch.num_frames,
            "height": batch.height,
            "width": batch.width,
            "rope_interpolation_scale": batch.rope_interpolation_scale,
            "video_coords": batch.video_coords,
            "return_dict": False,
        }
        if batch.trajectory_context is not None:
            inputs["trajectory_context"] = batch.trajectory_context
        return inputs

    @abstractmethod
    def compute_loss(self, model_pred: Tensor, batch: TrainingBatch) -> Tensor:
        """Compute the training loss.

        Args:
            model_pred: Output from the transformer model
            batch: The prepared training data containing targets

        Returns:
            Scalar loss tensor
        """


class JointRgbLidarTrainingStrategy(TrainingStrategy):
    """Dual-branch joint RGB + LiDAR range-image generation strategy (Rays-as-Pixels style).

    Two independent generated streams — RGB video latents and LiDAR range-image latents — each
    diffused in its OWN LTX branch with an independent noise level (s_rgb, s_lidar), coupled by
    the inter-modal cross-attn inside the patched transformer (see
    ``joli_pipeline.ltx_dual_branch_patch``). Per-sample noise regimes mirror the 3 inference
    trajectories (+ an independent tail): ``rgb_clean`` (-> lidar_from_rgb), ``lidar_clean``
    (-> rgb_from_lidar), ``joint`` (diagonal), ``independent``. First-frame i2v on the RGB stream
    for RGB-generating regimes. Loss = loss_rgb + lidar_loss_coeff * loss_lidar over GENERATED
    tokens only. Raxels condition the RGB branch (ada) and the per-token ray geometry feeds the
    inter-modal RRE; both are loaded as dataset sources by stem.
    """

    def __init__(self, conditioning_config: ConditioningConfig):
        super().__init__(conditioning_config)
        self._last_loss_rgb: Tensor | None = None
        self._last_loss_lidar: Tensor | None = None
        # Fraction of the last batch put in the joint CFG-uncond state (conditioning.cfg_uncond_p);
        # None while the knob is off. Set by prepare_batch, logged by the trainer.
        self._last_cfg_uncond_frac: Tensor | None = None
        # Null prompt embedding + mask for that drop; installed by LtxvTrainer._maybe_setup_cfg_uncond.
        self.null_prompt_embeds: Tensor | None = None
        self.null_prompt_attention_mask: Tensor | None = None

    def get_data_sources(self) -> dict[str, str]:
        cfg = self.conditioning_config
        # The latents dir comes FIRST: PrecomputedDataset takes its stem list from the "latents" dir, or
        # from the first source when no dir is literally named "latents" (Wan: latents_wan_384x224).
        sources = {
            cfg.latents_dir: "latents",
            cfg.conditions_dir: "conditions",
            cfg.lidar_range_latents_dir: "lidar_latents",
        }
        sources[cfg.ray_geom_rgb_dir] = "ray_geom_rgb"
        if cfg.ray_geom_lidar_dir != cfg.ray_geom_rgb_dir:
            sources[cfg.ray_geom_lidar_dir] = "ray_geom_lidar"
        if cfg.dual_inject_raxel:
            sources[cfg.dual_raxel_latents_dir] = "raxel_latents"
        if cfg.dual_inject_rabeam:
            sources[cfg.dual_rabeam_latents_dir] = "rabeam_latents"
        return sources

    @staticmethod
    def _flatten_cams(t: Tensor | None) -> Tensor | None:
        """Multi-cam sources arrive as ``(B, n_cams, L_cam, C)``; flatten to ``(B, n_cams*L_cam, C)``.

        Canonical token order is ``(cam, t, h, w)`` — the same order the dual-branch patch assumes
        when it folds cameras into the batch dim for the intra-camera passes.
        """
        if t is None or t.ndim != 4:
            return t
        b, nc, l_cam, c = t.shape
        return t.reshape(b, nc * l_cam, c)

    @staticmethod
    def _sample_rgb_timestep(timestep_sampler: TimestepSampler, x0_rgb: Tensor, n_cams: int) -> Tensor:
        """A branch's timestep, always drawn on the PER-CAMERA sequence length.

        Single camera: identical to ``sample_for(x0_rgb)``. Multi-camera: the token axis carries
        ``n_cams`` views, and a sequence-length-dependent sampler must NOT see that inflated length
        (see the call site for the measured collapse). One draw per SAMPLE, shared by the 6 views —
        they are one scene at one instant. Used for the RGB ring and for the 2nd-branch depth ring
        alike (despite the name, nothing in it is RGB-specific).
        """
        if n_cams <= 1:
            return timestep_sampler.sample_for(x0_rgb)
        b, l_total, _ = x0_rgb.shape
        assert l_total % n_cams == 0, f"L_rgb {l_total} not divisible by n_cams {n_cams}"
        return timestep_sampler.sample(b, l_total // n_cams, device=x0_rgb.device)

    def prepare_batch(self, batch: dict[str, Any], timestep_sampler: TimestepSampler) -> TrainingBatch:
        latents = batch["latents"]
        x0_rgb = latents["latents"]  # (B, L_rgb, 128) or (B, n_cams, L_cam, 128) in multi-cam
        # --- multi-camera ring: n_cams views stacked on axis 1 by MultiCamPrecomputedDataset ---
        n_cams = x0_rgb.shape[1] if x0_rgb.ndim == 4 else 1
        x0_rgb = self._flatten_cams(x0_rgb)
        # (B, L_lidar, 128) for a LiDAR range image (one 360° sensor, never stacked) or single-view
        # depth; (B, n_cams_l, L_cam, 128) when the 2nd branch carries the ring (the depth of every
        # view, stacked like the RGB ring) -> flattened to the same canonical (cam, t, h, w) order.
        x0_lidar = batch["lidar_latents"]["latents"]
        # Views of different sizes (front at full resolution, side views reduced:
        # model.lidar_other_views_downsample) arrive already CONCATENATED on the token axis, with their
        # per-view grids in view_grids (B, n_cams, 3) -- see MultiCamPrecomputedDataset(concat_sources).
        lidar_view_grids = batch["lidar_latents"].get("view_grids")
        if lidar_view_grids is not None:
            n_cams_l = int(lidar_view_grids.shape[1])
        else:
            n_cams_l = x0_lidar.shape[1] if x0_lidar.ndim == 4 else 1
        x0_lidar = self._flatten_cams(x0_lidar)

        # --- Ablation/control: replace the real range-LiDAR latents with FIXED per-clip noise. ---
        # x0_lidar becomes N(0,1) Gaussian noise seeded DETERMINISTICALLY by the clip stem, so the same
        # clip always gets the same noise across steps/epochs (uninformative but stable input). Shape/
        # dtype/device are preserved, so noisy_lidar, targets_lidar and the LiDAR-branch forward all stay
        # consistent. Typically paired with lidar_loss_coeff=0 (the LiDAR branch then only feeds noise-
        # derived features to the RGB branch via inter-modal cross-attn). crc32(stem) is stable across
        # runs (unlike hash()).
        if getattr(self.conditioning_config, "lidar_noise", False):
            stems = batch.get("stem")
            if stems is None:
                raise RuntimeError(
                    "conditioning.lidar_noise=True requires per-clip stems (deterministic seed) "
                    "but batch['stem'] is missing."
                )
            noise = torch.empty(x0_lidar.shape, dtype=torch.float32, device="cpu")
            for i, stem in enumerate(stems):
                gen = torch.Generator().manual_seed(zlib.crc32(str(stem).encode()) & 0xFFFFFFFF)
                noise[i] = torch.randn(x0_lidar.shape[1:], generator=gen)
            x0_lidar = noise.to(device=x0_lidar.device, dtype=x0_lidar.dtype)

        rays_rgb_src = batch["ray_geom_rgb"]["rays"]   # (B, L, 6), or (B, n_cams, L_cam, 6) stacked
        # When the LiDAR-side ray-geom shares the RGB ray dir (e.g. depth on the camera
        # grid), get_data_sources registered only "ray_geom_rgb" and the LiDAR-branch rays
        # are identical to the RGB rays — alias them instead of erroring on the missing key.
        rays_lidar_entry = batch.get("ray_geom_lidar")
        rays_lidar = self._flatten_cams(
            rays_lidar_entry["rays"] if rays_lidar_entry is not None else rays_rgb_src)  # (B, L_lidar, 6)
        if rays_rgb_src.ndim == 4 and n_cams == 1:
            # Depth ring with a single-view RGB branch: the shared ray dir is stacked for the depth
            # views, and the RGB branch is data.cameras[0] (the front, enforced by the config).
            rays_rgb = rays_rgb_src[:, 0]
        else:
            rays_rgb = self._flatten_cams(rays_rgb_src)                       # (B, L_rgb, 6)

        if rays_rgb.shape[1] != x0_rgb.shape[1]:
            raise RuntimeError(
                f"RGB ray-geom/latent token mismatch: rays {rays_rgb.shape[1]} vs latents {x0_rgb.shape[1]}. "
                f"Re-run precompute_ray_geom.py with the RGB latent grid."
            )
        if rays_lidar.shape[1] != x0_lidar.shape[1]:
            raise RuntimeError(
                f"LiDAR ray-geom/latent token mismatch: rays {rays_lidar.shape[1]} vs latents {x0_lidar.shape[1]}."
            )

        rgb_nf = latents["num_frames"][0].item()
        rgb_h = latents["height"][0].item()
        rgb_w = latents["width"][0].item()
        lidar_meta = batch["lidar_latents"]
        lidar_nf = lidar_meta["num_frames"][0].item()
        lidar_h = lidar_meta["height"][0].item()
        lidar_w = lidar_meta["width"][0].item()

        # Both streams get the homogeneity check: each feeds its own branch's
        # rope_interpolation_scale, so a mixed batch mis-scales either one independently.
        fps = _batch_fps(latents.get("fps", None), DEFAULT_FPS, stream=" (RGB)")
        lidar_fps = _batch_fps(lidar_meta.get("fps", None), fps, stream=" (LiDAR)")

        conditions = batch["conditions"]
        prompt_embeds = conditions["prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]

        raxel_context = None
        if "raxel_latents" in batch:
            raxel_context = self._flatten_cams(batch["raxel_latents"]["latents"])  # (B, L_rgb, 128)

        rabeam_context = None
        if "rabeam_latents" in batch:
            rabeam_context = batch["rabeam_latents"]["latents"]  # (B, L_lidar, 128)
            if rabeam_context.shape[1] != x0_lidar.shape[1]:
                raise RuntimeError(
                    f"rabeam/lidar token mismatch: rabeam {rabeam_context.shape[1]} vs lidar latents "
                    f"{x0_lidar.shape[1]}. Re-run precompute_rabeam_latents.py with the LiDAR VAE/grid."
                )

        device = x0_rgb.device
        b, L_rgb, _ = x0_rgb.shape
        L_lidar = x0_lidar.shape[1]
        cfg = self.conditioning_config

        # The RGB grid meta stays PER CAMERA; the token axis carries n_cams of them.
        if L_rgb != n_cams * rgb_nf * rgb_h * rgb_w:
            raise RuntimeError(
                f"RGB token count {L_rgb} != num_cameras*T*H*W = {n_cams}*{rgb_nf}*{rgb_h}*{rgb_w} = "
                f"{n_cams * rgb_nf * rgb_h * rgb_w}. The per-camera latents must all share one grid "
                f"and be stacked on axis 1 by MultiCamPrecomputedDataset."
            )
        if lidar_view_grids is not None:
            g = lidar_view_grids[0]
            if not bool((lidar_view_grids == g).all()):
                raise RuntimeError("2nd-branch view grids differ across the samples of one batch")
            if tuple(int(v) for v in g[0]) != (lidar_nf, lidar_h, lidar_w) or not bool((g[1:] == g[1]).all()):
                raise RuntimeError(
                    f"2nd-branch view grids {g.tolist()}: view 0 must be the (num_frames, height, width) of "
                    f"the payload and every side view must share one grid.")
            if L_lidar != int((g[:, 0] * g[:, 1] * g[:, 2]).sum()):
                raise RuntimeError(f"2nd-branch token count {L_lidar} != sum of the view grids {g.tolist()}")
            rays_grids = (batch.get("ray_geom_lidar") or {}).get("view_grids")
            if rays_grids is None or not torch.equal(rays_grids.to(g.device), lidar_view_grids):
                raise RuntimeError(
                    "the 2nd-branch rays must come from a concatenated per-view dir with the SAME view grids "
                    "as the latents (conditioning.ray_geom_lidar_dir, e.g. ray_geom_rgb_mixres).")
        elif n_cams_l > 1 and L_lidar != n_cams_l * lidar_nf * lidar_h * lidar_w:
            raise RuntimeError(
                f"2nd-branch token count {L_lidar} != num_cameras_lidar*T*H*W = {n_cams_l}*{lidar_nf}*"
                f"{lidar_h}*{lidar_w} = {n_cams_l * lidar_nf * lidar_h * lidar_w}. The per-camera depth "
                f"latents must all share one grid and be stacked on axis 1 by MultiCamPrecomputedDataset."
            )

        # --- Per-sample regime ---
        regime_names = ["rgb_clean", "lidar_clean", "joint", "independent"]
        probs = torch.tensor(
            [max(0.0, float(cfg.dual_regime_probs.get(n, 0.0))) for n in regime_names],
            device=device, dtype=torch.float32,
        )
        probs = probs / probs.sum().clamp(min=1e-8)
        regime = torch.multinomial(probs, b, replacement=True)
        is_rgb_clean = regime == 0
        is_lidar_clean = regime == 1
        is_joint = regime == 2

        # ⚠️ MULTI-CAM: sample the RGB timestep on the PER-CAMERA sequence length, never on the
        # flattened n_cams*L_cam axis. ShiftedLogitNormalTimestepSampler derives its logit-normal
        # shift from the sequence length by an UNBOUNDED linear extrapolation calibrated on
        # [1024, 4096] tokens, so the ring's 6x longer axis moves the shift 1.55 -> 6.36 and
        # collapses the noise distribution onto t ~ 0.997 (measured: P(t < 0.9) drops from 74 % to
        # 0.001 %). The RGB branch would then only ever see near-pure noise, never learn to finish a
        # trajectory, and — because predicting eps at t~1 is easy — the loss would still look fine
        # for the whole 30k-step run. The damage also leaks into LiDAR through the diagonal `joint`
        # regime below (s_lidar := t_rgb). The 6 views ARE one video at one instant, so the correct
        # schedule is the single-camera one.
        t_rgb = self._sample_rgb_timestep(timestep_sampler, x0_rgb, n_cams)  # (B,)
        # Same rule on the 2nd branch when it carries the ring (depth of every view): per-camera
        # length, one draw per sample. At n_cams_l == 1 this IS sample_for(x0_lidar), bit for bit.
        if getattr(timestep_sampler, "per_branch", False):
            # FixedLogitNormalTimestepSampler (Wan backbone): the LiDAR branch has its own fixed mean.
            t_lidar = timestep_sampler.sample_branch("lidar", b, device=x0_lidar.device)
        elif lidar_view_grids is not None:
            # Variable-size views: the schedule of the FRONT view's length (the other runs' length).
            t_lidar = timestep_sampler.sample(b, lidar_nf * lidar_h * lidar_w, device=x0_lidar.device)
        else:
            t_lidar = self._sample_rgb_timestep(timestep_sampler, x0_lidar, n_cams_l)  # (B,)
        s_rgb_base = t_rgb.clone()
        s_lidar_base = t_lidar.clone()
        s_rgb_base[is_rgb_clean] = 0.0
        s_lidar_base[is_lidar_clean] = 0.0
        s_lidar_base[is_joint] = t_rgb[is_joint]  # diagonal

        s_rgb = s_rgb_base[:, None].expand(b, L_rgb).clone()
        s_lidar = s_lidar_base[:, None].expand(b, L_lidar).clone()

        rgb_drop_mask = torch.rand(b, device=device) < cfg.rgb_drop_p
        lidar_drop_mask = torch.rand(b, device=device) < cfg.lidar_drop_p
        ca_drop = cfg.modality_drop_mode == "cross_attn_identity"

        # --- CFG-unconditional drop (targets inference-time classifier-free guidance) ---
        # For a fraction of the samples the conditioning is dropped exactly as the CFG's uncond pass
        # would have it: the RGB branch's cross-attn towards LiDAR becomes the identity (that is what
        # lidar_drop_mask means under cross_attn_identity — the LiDAR latent stays real, the LiDAR
        # branch still reads RGB, and both losses keep running on the sample) and, when
        # cfg_uncond_drop_text, the caption becomes the null embedding at the SAME time (the two are
        # dropped TOGETHER, unlike rgb_drop_p/lidar_drop_p which are independent of each other and of
        # the text). With cfg_uncond_drop_text=False only the cross-attn is cut and the caption is
        # always kept, so the learnt guidance direction is purely "reads LiDAR vs does not" and the
        # eval keeps its usual negative prompt.
        # The null mass only goes to the regimes inference actually visits: 'joint' (diagonal,
        # nominal), 'independent' (off-diagonal neighbourhood of the lidar_lead/rgb_lead modes) and
        # 'lidar_clean' (RGB | clean LiDAR — where the annealed mode lands after u*~0.7 and where the
        # cascade's 2nd leg lives). NOT 'rgb_clean' (LiDAR | clean RGB): s_rgb=0 there, so the RGB
        # branch denoises nothing (its loss on that sample is empty), there is no RGB guidance
        # direction to learn, and inference never visits that corner — the mass would be wasted.
        # The whole block is gated on p>0 so runs with the knob off keep their exact RNG stream.
        if cfg.cfg_uncond_p > 0:
            null_embeds = getattr(self, "null_prompt_embeds", None)
            null_mask = getattr(self, "null_prompt_attention_mask", None)
            if cfg.cfg_uncond_drop_text and (null_embeds is None or null_mask is None):
                raise RuntimeError(
                    "conditioning.cfg_uncond_p > 0 with cfg_uncond_drop_text but the null prompt "
                    "embedding was never encoded (strategy.null_prompt_embeds is unset). It is built "
                    "by LtxvTrainer._maybe_setup_cfg_uncond() at init from "
                    "conditioning.cfg_uncond_prompt."
                )
            if cfg.cfg_uncond_drop_text and (
                null_embeds.shape[-2:] != prompt_embeds.shape[-2:]
                or null_mask.shape[-1] != prompt_attention_mask.shape[-1]
            ):
                raise RuntimeError(
                    f"null prompt shape mismatch: embeds {tuple(null_embeds.shape)} / mask "
                    f"{tuple(null_mask.shape)} vs batch {tuple(prompt_embeds.shape)} / "
                    f"{tuple(prompt_attention_mask.shape)}. Both must be encoded at the same T5 "
                    f"max_sequence_length (256) — check conditioning.cfg_uncond_prompt and the "
                    f"precomputed conditions/."
                )
            p_uncond = torch.where(
                is_rgb_clean, torch.zeros((), device=device), torch.full((), cfg.cfg_uncond_p, device=device)
            )
            uncond_mask = torch.rand(b, device=device) < p_uncond  # (B,)
            if cfg.cfg_uncond_drop_text:
                null_embeds = null_embeds.to(device=device, dtype=prompt_embeds.dtype)
                null_mask = null_mask.to(device=device, dtype=prompt_attention_mask.dtype)
                prompt_embeds = torch.where(uncond_mask[:, None, None], null_embeds, prompt_embeds)
                prompt_attention_mask = torch.where(uncond_mask[:, None], null_mask, prompt_attention_mask)
            lidar_drop_mask = lidar_drop_mask | uncond_mask
            self._last_cfg_uncond_frac = uncond_mask.float().mean().detach()

        # First-frame i2v on the RGB stream (RGB-generating regimes). Under the legacy null-token
        # drop the RGB stream is destroyed when rgb_drop fires, so i2v is suppressed there; under
        # cross_attn_identity the RGB latent is intact and still generated -> i2v fires independently.
        ff_fire = (torch.rand(b, device=device) < cfg.first_frame_conditioning_p) & (~is_rgb_clean)
        if not ca_drop:
            ff_fire = ff_fire & (~rgb_drop_mask)
        # Multi-cam: the frozen first frame is PER CAMERA — each view's own first H*W tokens, at
        # offset cam*L_cam in the (cam, t, h, w) layout. Freezing only the leading H*W tokens would
        # condition camera 0 alone and leave the other five free-running.
        first_frame_end = rgb_h * rgb_w
        L_cam = rgb_nf * rgb_h * rgb_w
        ff_token = torch.zeros(b, L_rgb, dtype=torch.bool, device=device)
        if first_frame_end < L_cam:
            for _c in range(n_cams):
                ff_token[ff_fire, _c * L_cam: _c * L_cam + first_frame_end] = True
        s_rgb = torch.where(ff_token, torch.zeros_like(s_rgb), s_rgb)


        eps_rgb = torch.randn_like(x0_rgb)
        eps_lidar = torch.randn_like(x0_lidar)
        noisy_rgb = (1 - s_rgb.unsqueeze(-1)) * x0_rgb + s_rgb.unsqueeze(-1) * eps_rgb
        noisy_lidar = (1 - s_lidar.unsqueeze(-1)) * x0_lidar + s_lidar.unsqueeze(-1) * eps_lidar


        targets_rgb = eps_rgb - x0_rgb
        targets_lidar = eps_lidar - x0_lidar
        timesteps_rgb = torch.round(s_rgb * 1000.0).long()
        timesteps_lidar = torch.round(s_lidar * 1000.0).long()

        return TrainingBatch(
            latents=noisy_rgb,
            targets=targets_rgb,
            prompt_embeds=prompt_embeds,
            prompt_attention_mask=prompt_attention_mask,
            timesteps=timesteps_rgb,
            sigmas=s_rgb,
            conditioning_mask=ff_token,
            num_frames=rgb_nf,
            height=rgb_h,
            width=rgb_w,
            fps=fps,
            rope_interpolation_scale=get_rope_scale_factors(fps),
            video_coords=None,
            latents_lidar=noisy_lidar,
            targets_lidar=targets_lidar,
            timesteps_lidar=timesteps_lidar,
            rays_rgb=rays_rgb,
            rays_lidar=rays_lidar,
            lidar_num_frames=lidar_nf,
            lidar_height=lidar_h,
            lidar_width=lidar_w,
            lidar_rope_interpolation_scale=get_rope_scale_factors(lidar_fps),
            rgb_drop_mask=rgb_drop_mask,
            lidar_drop_mask=lidar_drop_mask,
            raxel_context=raxel_context,
            rabeam_context=rabeam_context,
            num_cameras=n_cams,
            num_cameras_lidar=n_cams_l,
        )


    def _wan_model_inputs(self, batch: TrainingBatch) -> dict[str, Any]:
        """Forward kwargs of ``joli_pipeline.wan_dual_branch_patch`` (Wan backbone).

        Wan modulates by latent FRAME: the per-token timesteps built above are constant within a frame
        (regime per sample, i2v freezes all of latent frame 0), so each frame's value is read off its
        first token. Checked on the first calls only (the check syncs the device).
        """
        T, H, W = batch.num_frames, batch.height, batch.width
        Tl, Hl, Wl = batch.lidar_num_frames, batch.lidar_height, batch.lidar_width
        check = getattr(self, "_wan_checks_left", 3) > 0
        self._wan_checks_left = getattr(self, "_wan_checks_left", 3) - 1

        def per_frame(ts: Tensor, t: int, hw: int) -> Tensor:
            f = ts.view(ts.shape[0], t, hw)
            if check and not torch.equal(f, f[:, :, :1].expand_as(f)):
                raise RuntimeError("Wan backbone: the timesteps vary inside a latent frame (per-token "
                                   "masking such as Self-Flow is not supported)")
            return f[:, :, 0].float()

        inputs = {
            "hidden_states_rgb": batch.latents,
            "hidden_states_lidar": batch.latents_lidar,
            "encoder_hidden_states": batch.prompt_embeds,
            "timestep_rgb": per_frame(batch.timesteps, T, H * W),
            "timestep_lidar": per_frame(batch.timesteps_lidar, Tl, Hl * Wl),
            "rays_rgb": batch.rays_rgb,
            "rays_lidar": batch.rays_lidar,
            "grid_rgb": (int(T), int(H), int(W)),
            "grid_lidar": (int(Tl), int(Hl), int(Wl)),
            "lidar_drop_mask": batch.lidar_drop_mask,
            "return_dict": False,
        }
        if batch.raxel_context is not None:
            inputs["raxel_context"] = batch.raxel_context
        return inputs

    def prepare_model_inputs(self, batch: TrainingBatch) -> dict[str, Any]:  # type: ignore[override]
        """Build the dual-branch transformer's forward kwargs (NOT the base single-stream set)."""
        if getattr(self, "backbone", "ltx") != "ltx":
            return self._wan_model_inputs(batch)
        inputs = {
            "hidden_states_rgb": batch.latents,
            "hidden_states_lidar": batch.latents_lidar,
            "encoder_hidden_states": batch.prompt_embeds,
            "encoder_attention_mask": batch.prompt_attention_mask,
            "timestep_rgb": batch.timesteps,
            "timestep_lidar": batch.timesteps_lidar,
            "rays_rgb": batch.rays_rgb,
            "rays_lidar": batch.rays_lidar,
            "num_frames": batch.num_frames,
            "height": batch.height,
            "width": batch.width,
            "lidar_num_frames": batch.lidar_num_frames,
            "lidar_height": batch.lidar_height,
            "lidar_width": batch.lidar_width,
            "rope_interpolation_scale": batch.rope_interpolation_scale,
            "lidar_rope_interpolation_scale": batch.lidar_rope_interpolation_scale,
            "rgb_drop_mask": batch.rgb_drop_mask,
            "lidar_drop_mask": batch.lidar_drop_mask,
            "return_dict": False,
        }
        # Multi-camera ring: only passed when actually multi-cam, so the SINGLE-branch forward (which
        # this same strategy also serves, and which has no such kwarg) keeps its exact signature.
        if batch.num_cameras > 1:
            inputs["num_cameras"] = batch.num_cameras
        if batch.num_cameras_lidar > 1:
            inputs["num_cameras_lidar"] = batch.num_cameras_lidar
        if batch.raxel_context is not None:
            inputs["raxel_context"] = batch.raxel_context
        if batch.rabeam_context is not None:
            inputs["rabeam_context"] = batch.rabeam_context
        return inputs

    @staticmethod
    def _masked_loss(squared_error: Tensor, gen_token_mask: Tensor, drop_sample_mask: Tensor | None) -> Tensor:
        """Per-element MSE over GENERATED (token, channel) entries only.

        ``squared_error`` is (B, L, C). ``gen_token_mask`` (B, L) is True where the
        stream is being generated (its per-token timestep > 0); clean/conditioning
        tokens (s=0: full-clean regime or i2v first frame) are excluded. Samples in
        ``drop_sample_mask`` (B,) (CFG null) are excluded too. Averages over BOTH the
        kept tokens and the C channels so the scale matches StandardTrainingStrategy's
        per-element ``.mean()`` (NOT a per-token sum-over-channels, which is C times
        larger). Divisor clamped >=1 so an all-clean stream contributes 0 without NaN.
        """
        c = squared_error.shape[-1]
        w = gen_token_mask.unsqueeze(-1).to(squared_error.dtype)  # (B, L, 1)
        if drop_sample_mask is not None:
            w = w * (~drop_sample_mask).view(-1, 1, 1).to(squared_error.dtype)
        return (squared_error * w).sum() / (w.sum() * c).clamp(min=1.0)

    def compute_loss(self, model_pred: Any, batch: TrainingBatch) -> Tensor:  # type: ignore[override]
        """loss_rgb + lidar_loss_coeff*loss_lidar; each MSE over GENERATED tokens (s>0), fp32.

        ``model_pred`` is the dual forward's ``(out_rgb, out_lidar)`` tuple.
        """
        out_rgb, out_lidar = model_pred
        # Under modality_drop_mode='cross_attn_identity' a dropped modality keeps its real latent
        # and is STILL generated (only the other branch's cross-attn towards it is the identity),
        # so BOTH losses run on every sample -> no drop-based sample exclusion.
        ca_drop = self.conditioning_config.modality_drop_mode == "cross_attn_identity"
        rgb_loss_drop = None if ca_drop else batch.rgb_drop_mask
        lidar_loss_drop = None if ca_drop else batch.lidar_drop_mask

        se_rgb = (out_rgb.float() - batch.targets.float()).pow(2)
        gen_rgb = batch.timesteps > 0
        loss_rgb = self._masked_loss(se_rgb, gen_rgb, rgb_loss_drop)

        # LiDAR-branch drop (train-time rgb_only ablation): the LiDAR branch was skipped this step, so
        # out_lidar is a meaningless dummy -> do NOT evaluate the LiDAR loss (gate it at the source, no
        # compute-then-mask). _last_loss_lidar=None -> the trainer simply omits train/loss_lidar this
        # step, so the drop pattern is visible in W&B.
        if getattr(self, "_lidar_branch_dropped", False):
            self._last_loss_rgb = loss_rgb.detach()
            self._last_loss_lidar = None
            return loss_rgb

        se_lidar = (out_lidar.float() - batch.targets_lidar.float()).pow(2)
        gen_lidar = batch.timesteps_lidar > 0
        loss_lidar = self._masked_loss(se_lidar, gen_lidar, lidar_loss_drop)
        self._last_loss_rgb = loss_rgb.detach()
        self._last_loss_lidar = loss_lidar.detach()
        return loss_rgb + self.conditioning_config.lidar_loss_coeff * loss_lidar


def get_training_strategy(conditioning_config: ConditioningConfig) -> JointRgbLidarTrainingStrategy:
    if conditioning_config.mode != "joint_rgb_lidar":
        raise ValueError("JoLI trains on paired RGB and LiDAR inputs.")
    return JointRgbLidarTrainingStrategy(conditioning_config)


def _selftest_lidar_branch_drop() -> None:
    """CPU gate for the train-time LiDAR-branch-drop ablation (no 2B model needed).

    Run with ``python -m ltxv_trainer.training_strategies``. Covers (a) the per-opt-step drop
    decision (determinism, p-edges, resume-stability of the absolute-step key, empirical rate) and
    (b) the JointRgbLidar compute_loss gating (drop -> loss_rgb only, LiDAR never evaluated).
    """
    from types import SimpleNamespace

    print("== LiDAR-branch-drop CPU gate ==")

    # (a) decision: determinism + p-edges
    assert lidar_branch_drop_decision(42, 7, 0.2) == lidar_branch_drop_decision(42, 7, 0.2)
    assert all(not lidar_branch_drop_decision(42, k, 0.0) for k in range(1, 1000))
    assert all(lidar_branch_drop_decision(42, k, 1.0) for k in range(1, 1000))
    print("  determinism + p in {0,1} edges OK")

    # (a) resume-stability: the decision for absolute opt-step N is identical whether N is reached in
    # one 30k pass or across 3 chained 10k segments (pure function of the absolute step).
    one_pass = [lidar_branch_drop_decision(42, k, 0.2) for k in range(1, 30001)]
    chained = (
        [lidar_branch_drop_decision(42, k, 0.2) for k in range(1, 10001)]
        + [lidar_branch_drop_decision(42, k, 0.2) for k in range(10001, 20001)]
        + [lidar_branch_drop_decision(42, k, 0.2) for k in range(20001, 30001)]
    )
    assert one_pass == chained, "drop sequence not resume-stable across chained segments"
    rate = sum(one_pass) / len(one_pass)
    assert 0.18 < rate < 0.22, f"empirical drop rate {rate:.3f} far from 0.20"
    print(f"  resume-stability OK; empirical rate {rate:.3f} ~ 0.20 over 30k steps")

    # (b) compute_loss gating: dropped step returns loss_rgb only and NEVER evaluates out_lidar
    # (a NaN dummy LiDAR output must not leak into the loss).
    cfg = ConditioningConfig(mode="joint_rgb_lidar", lidar_branch_drop_p=0.2, lidar_loss_coeff=0.5)
    strat = JointRgbLidarTrainingStrategy(cfg)
    b, ln, c = 2, 4, 3
    batch = SimpleNamespace(
        targets=torch.randn(b, ln, c),
        targets_lidar=torch.randn(b, ln, c),
        timesteps=torch.ones(b, ln),         # all generated
        timesteps_lidar=torch.ones(b, ln),
        rgb_drop_mask=torch.zeros(b, dtype=torch.bool),
        lidar_drop_mask=torch.zeros(b, dtype=torch.bool),
    )
    out_rgb = torch.randn(b, ln, c)
    out_lidar_nan = torch.full((b, ln, c), float("nan"))

    strat._lidar_branch_dropped = True
    loss_drop = strat.compute_loss((out_rgb, out_lidar_nan), batch)
    assert torch.isfinite(loss_drop), "dropped step leaked the (NaN) LiDAR output into the loss"
    assert strat._last_loss_lidar is None, "dropped step should not log loss_lidar"

    strat._lidar_branch_dropped = False
    loss_full = strat.compute_loss((out_rgb, out_lidar_nan), batch)
    assert torch.isnan(loss_full), "non-dropped step must evaluate the LiDAR output (NaN here)"
    assert strat._last_loss_lidar is not None
    print("  compute_loss gating OK (drop -> loss_rgb only, LiDAR never evaluated)")

    print("ALL OK")


def _selftest_modality_drop_mode() -> None:
    """CPU gate for ``conditioning.modality_drop_mode`` on the dual-branch loss side.

    The forward-side semantics (per-sample identity cross-attn) are gated in
    ``joli_pipeline.ltx_dual_branch_patch.__main__``; here we only check the trainer-side
    consequence: under ``cross_attn_identity`` the masked modality is STILL generated, so its
    sample must stay in the loss (the legacy ``null_token`` mode excludes it).
    """
    from types import SimpleNamespace

    print("== modality_drop_mode CPU gate ==")
    b, ln, c = 2, 4, 3
    torch.manual_seed(0)
    # Sample 0 is masked on BOTH streams and carries a huge error; sample 1 is clean.
    out_rgb = torch.zeros(b, ln, c)
    out_lidar = torch.zeros(b, ln, c)
    tgt_rgb = torch.zeros(b, ln, c)
    tgt_lidar = torch.zeros(b, ln, c)
    tgt_rgb[0] = 10.0
    tgt_lidar[0] = 10.0
    tgt_rgb[1] = 1.0
    tgt_lidar[1] = 1.0
    batch = SimpleNamespace(
        targets=tgt_rgb, targets_lidar=tgt_lidar,
        timesteps=torch.ones(b, ln), timesteps_lidar=torch.ones(b, ln),   # all tokens generated
        rgb_drop_mask=torch.tensor([True, False]), lidar_drop_mask=torch.tensor([True, False]),
    )

    s_null = JointRgbLidarTrainingStrategy(
        ConditioningConfig(mode="joint_rgb_lidar", lidar_loss_coeff=0.5, modality_drop_mode="null_token"))
    s_ca = JointRgbLidarTrainingStrategy(
        ConditioningConfig(mode="joint_rgb_lidar", lidar_loss_coeff=0.5,
                           modality_drop_mode="cross_attn_identity"))
    l_null = s_null.compute_loss((out_rgb, out_lidar), batch).item()
    l_ca = s_ca.compute_loss((out_rgb, out_lidar), batch).item()
    # null_token: only sample 1 counts -> 1.0 (+0.5*1.0). cross_attn_identity: both -> (100+1)/2.
    assert abs(l_null - 1.5) < 1e-5, f"null_token loss should ignore the dropped sample (got {l_null})"
    assert abs(l_ca - 1.5 * (100.0 + 1.0) / 2) < 1e-4, \
        f"cross_attn_identity loss should include the masked sample (got {l_ca})"
    assert s_ca._last_loss_rgb is not None and s_ca._last_loss_lidar is not None
    print(f"  loss masking OK (null_token {l_null:.3f} excludes the drop; cross_attn_identity {l_ca:.3f} keeps it)")

    # The i2v first-frame draw is decoupled from rgb_drop under cross_attn_identity (the RGB stream
    # is intact there); it stays suppressed under null_token (the RGB latent is destroyed).
    import inspect

    src = inspect.getsource(JointRgbLidarTrainingStrategy.prepare_batch)
    assert "if not ca_drop:" in src and "ff_fire = ff_fire & (~rgb_drop_mask)" in src, \
        "prepare_batch no longer conditions the i2v/rgb_drop coupling on the drop mode"
    print("  i2v coupling gated on the drop mode OK")
    print("ALL OK")


def _cfg_uncond_synthetic_batch(b: int, s: int = 8, d: int = 16) -> dict[str, Any]:
    """Minimal dual-branch batch for the cfg_uncond gate (2 frames of a 2x3 latent grid)."""
    nf, h, w = 2, 2, 3
    ln = nf * h * w
    return {
        "latents": {
            "latents": torch.randn(b, ln, 4),
            "num_frames": torch.full((b,), nf),
            "height": torch.full((b,), h),
            "width": torch.full((b,), w),
        },
        "lidar_latents": {
            "latents": torch.randn(b, ln, 4),
            "num_frames": torch.full((b,), nf),
            "height": torch.full((b,), h),
            "width": torch.full((b,), w),
        },
        "ray_geom_rgb": {"rays": torch.randn(b, ln, 6)},
        "ray_geom_lidar": {"rays": torch.randn(b, ln, 6)},
        "conditions": {
            "prompt_embeds": torch.randn(b, s, d),
            "prompt_attention_mask": torch.ones(b, s, dtype=torch.bool),
        },
    }


def _selftest_cfg_uncond() -> None:
    """CPU gate for the joint CFG-unconditional drop (``conditioning.cfg_uncond_p``).

    Checks (a) what the drop does to a sample (null text + RGB-branch cross-attn identity via
    lidar_drop_mask, latents untouched), (b) the regime gate — no null mass on ``rgb_clean``, full
    mass on ``joint`` / ``lidar_clean`` / ``independent``, (c) that the knob at 0 leaves the RNG
    stream (and therefore every existing run) bit-identical, and (d) the empirical rate under the
    default regime mix.
    """
    from ltxv_trainer.timestep_samplers import ShiftedLogitNormalTimestepSampler

    print("== cfg_uncond (joint text + inter-modal) CPU gate ==")
    b, s, d = 64, 8, 16

    def strategy(
        p: float, regimes: dict[str, float] | None = None, with_null: bool = True, drop_text: bool = True
    ) -> "JointRgbLidarTrainingStrategy":
        kwargs = {"mode": "joint_rgb_lidar", "modality_drop_mode": "cross_attn_identity",
                  "rgb_drop_p": 0.0, "lidar_drop_p": 0.0, "cfg_uncond_p": p,
                  "cfg_uncond_drop_text": drop_text}
        if regimes is not None:
            kwargs["dual_regime_probs"] = regimes
        st = JointRgbLidarTrainingStrategy(ConditioningConfig(**kwargs))
        if with_null:
            st.null_prompt_embeds = torch.full((1, s, d), 7.0)          # distinctive null
            st.null_prompt_attention_mask = torch.zeros(1, s, dtype=torch.bool)
            st.null_prompt_attention_mask[0, 0] = True
        return st

    def run(st: "JointRgbLidarTrainingStrategy", seed: int = 0) -> tuple[dict[str, Any], TrainingBatch]:
        torch.manual_seed(seed)
        batch = _cfg_uncond_synthetic_batch(b, s, d)
        torch.manual_seed(seed + 1)  # decouple the batch draw from prepare_batch's own RNG stream
        return batch, st.prepare_batch(batch, ShiftedLogitNormalTimestepSampler())

    # (a) + (b) full mass on the diagonal regime: every sample is unconditional.
    batch, tb = run(strategy(1.0, {"joint": 1.0}))
    assert torch.equal(tb.prompt_embeds, torch.full((b, s, d), 7.0)), "text not replaced by the null"
    assert tb.prompt_attention_mask[:, 0].all() and not tb.prompt_attention_mask[:, 1:].any(), \
        "null attention mask not applied"
    assert tb.lidar_drop_mask.all(), "RGB-branch cross-attn towards LiDAR not cut (lidar_drop_mask)"
    assert not tb.rgb_drop_mask.any(), "the joint uncond must NOT touch the LiDAR->RGB direction"
    # the LiDAR latent stays real: noisy_lidar must depend on x0_lidar (never a null token)
    assert not torch.allclose(tb.latents_lidar, torch.zeros_like(tb.latents_lidar)), "LiDAR latent destroyed"
    print("  drop semantics OK (null text + lidar_drop_mask, rgb_drop untouched, latents intact)")

    # (b) regime gate: rgb_clean (LiDAR | clean RGB) gets NO null mass, even at p=1.
    _, tb_rc = run(strategy(1.0, {"rgb_clean": 1.0}))
    assert not tb_rc.lidar_drop_mask.any(), "rgb_clean must be excluded from the joint uncond"
    assert not torch.equal(tb_rc.prompt_embeds, torch.full((b, s, d), 7.0)), \
        "rgb_clean samples must keep their real caption"
    for name in ("lidar_clean", "independent"):
        _, tb_r = run(strategy(1.0, {name: 1.0}))
        assert tb_r.lidar_drop_mask.all(), f"regime {name} should receive the null mass"
    print("  regime gate OK (rgb_clean excluded; joint / lidar_clean / independent eligible)")

    # (c) knob off -> no RNG consumption: everything is bit-identical to the p=0 reference.
    _, tb_off = run(strategy(0.0, with_null=False))
    _, tb_ref = run(JointRgbLidarTrainingStrategy(
        ConditioningConfig(mode="joint_rgb_lidar", modality_drop_mode="cross_attn_identity",
                           rgb_drop_p=0.0, lidar_drop_p=0.0)))
    assert torch.equal(tb_off.latents, tb_ref.latents) and torch.equal(tb_off.latents_lidar, tb_ref.latents_lidar)
    assert torch.equal(tb_off.timesteps, tb_ref.timesteps) and torch.equal(tb_off.sigmas, tb_ref.sigmas)
    assert torch.equal(tb_off.conditioning_mask, tb_ref.conditioning_mask)
    assert torch.equal(tb_off.prompt_embeds, tb_ref.prompt_embeds), "captions altered while the knob is off"
    assert not tb_off.lidar_drop_mask.any()
    print("  cfg_uncond_p=0 OK (bit-identical to the reference run: RNG stream untouched)")

    # (d) empirical rate under the default regime mix: p * P(regime != rgb_clean) = 0.2 * 0.7 = 0.14.
    st = strategy(0.2)
    fired = elig = 0
    for k in range(60):
        _, tb_k = run(st, seed=100 + 2 * k)
        fired += int(tb_k.lidar_drop_mask.sum())
        elig += int((tb_k.sigmas.amax(dim=1) > 0).sum())  # non-rgb_clean == RGB actually denoising
    rate = fired / (60 * b)
    rate_elig = fired / max(elig, 1)
    assert 0.11 < rate < 0.17, f"global uncond rate {rate:.3f} far from 0.14 (= 0.2 x 0.7)"
    assert 0.16 < rate_elig < 0.24, f"per-eligible uncond rate {rate_elig:.3f} far from 0.20"
    print(f"  empirical rate OK (global {rate:.3f} ~ 0.14; among eligible {rate_elig:.3f} ~ 0.20)")

    # (e) cross-attn-only variant (cfg_uncond_drop_text=False): the cut still fires and still skips
    # rgb_clean, but the caption is NEVER replaced -> the eval keeps its usual negative prompt.
    _, tb_nt = run(strategy(1.0, {"joint": 1.0}, with_null=False, drop_text=False))
    _, tb_nt_ref = run(strategy(0.0, with_null=False))
    assert tb_nt.lidar_drop_mask.all(), "drop_text=False must still cut the RGB-branch cross-attn"
    assert not torch.equal(tb_nt.prompt_embeds, torch.full((b, s, d), 7.0)), "captions must survive"
    assert torch.equal(tb_nt.prompt_embeds, tb_nt_ref.prompt_embeds), "drop_text=False altered the captions"
    _, tb_nt_rc = run(strategy(1.0, {"rgb_clean": 1.0}, with_null=False, drop_text=False))
    assert not tb_nt_rc.lidar_drop_mask.any(), "drop_text=False must keep the rgb_clean regime gate"
    print("  cfg_uncond_drop_text=False OK (cross-attn cut only, captions untouched, gate kept)")

    # (f) knob on without the trainer-side null -> loud, actionable failure.
    st_bad = strategy(1.0, {"joint": 1.0}, with_null=False)
    try:
        run(st_bad)
    except RuntimeError as e:
        assert "null prompt" in str(e).lower()
        print("  missing-null guard OK (explicit RuntimeError)")
    else:
        raise AssertionError("cfg_uncond_p > 0 without null_prompt_embeds must raise")

    print("ALL OK")


if __name__ == "__main__":
    _selftest_lidar_branch_drop()
    _selftest_modality_drop_mode()
    _selftest_cfg_uncond()
