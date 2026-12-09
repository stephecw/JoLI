# Modified for JoLI from Lightricks/LTX-Video-Trainer (Apache-2.0).

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from ltxv_trainer.datasets import RING_CAMERAS
from ltxv_trainer.model_loader import LtxvModelVersion
from ltxv_trainer.quantization import QuantizationOptions


class ConfigBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(ConfigBaseModel):
    """Configuration for the base model and training mode"""

    model_source: str | Path | LtxvModelVersion = Field(
        default=LtxvModelVersion.latest(),
        description="Model source - can be a HuggingFace repo ID, local path, or LtxvModelVersion",
    )

    training_mode: Literal["lora", "full"] = Field(
        default="lora",
        description="Training mode - either LoRA fine-tuning or full model fine-tuning",
    )

    backbone: Literal["ltx", "wan2.1_t2v_1.3b"] = Field(
        default="ltx",
        description="DiT backbone. 'ltx' = LTX-Video (model_source). 'wan2.1_t2v_1.3b' = Wan2.1-T2V-1.3B "
        "(official weights from wan_ckpt_dir), dual-branch RGB+LiDAR only, through "
        "joli_pipeline.wan_dual_branch_patch (packed 2x2 tokens of 64 dims, per-latent-frame timesteps, "
        "the cfg_cadrop feature set). No VAE / text encoder is loaded: training reads precomputed Wan "
        "latents and umT5 conditions (see LtxvTrainerConfig.validate_wan_backbone).",
    )
    wan_ckpt_dir: str | None = Field(
        default=None,
        description="Official Wan2.1-T2V-1.3B folder (diffusion_pytorch_model.safetensors). None = "
        "$WAN_CKPT_DIR or vid_gen/ckpts/wan_models/Wan2.1-T2V-1.3B.",
    )
    wan_random_init: bool = Field(
        default=False,
        description="Wan backbone with RANDOM weights (tests / throughput only, never a real run).",
    )
    wan_config_overrides: dict = Field(
        default_factory=dict,
        description="Overrides of the Wan transformer config (tests only: e.g. a tiny model on CPU).",
    )

    load_checkpoint: str | Path | None = Field(
        default=None,
        description="Path to a checkpoint file or directory to load from. "
        "If a directory is provided, the latest checkpoint will be used.",
    )

    resume_from_step: int | None = Field(
        default=None,
        description="When resuming a training mid-run, set this to the global step number that "
        "``load_checkpoint`` represents. The trainer initializes ``_global_step`` to this value, "
        "runs only ``optimization.steps - resume_from_step`` new optimization iterations, sizes "
        "the LR scheduler over the remaining iterations, and saves new checkpoints with absolute "
        "step numbers (e.g. ``step_07000`` after 2000 new steps when resuming from 5000).",
        ge=0,
    )


    raxel_dim: int = Field(
        default=128,
        description="Per-token raxel context dim. Must match the channel count of the "
        "precomputed raxel latents on disk; defaults to 128 (the LTX VAE latent dim).",
    )

    raxel_hidden_multiplier: int = Field(
        default=1,
        description="SwiGLURaxelMLP hidden_dim = raxel_hidden_multiplier * transformer_hidden_dim. "
        "Only used when raxel_mode='pre_residual'.",
    )

    raxel_mode: Literal["pre_residual", "cross_attn", "ada"] = Field(
        default="pre_residual",
        description="How raxel_context is injected when raxel_conditioning is True. "
        "'pre_residual': per-block SwiGLU MLP added to hidden_states before norm1. "
        "'cross_attn': per-block cross-attention from video tokens (Q) to raxel tokens (K, V), "
        "RoPE-aligned with attn1, inserted between attn2 and the FFN, output zero-initialised. "
        "'ada': token-wise global SwiGLU(raxel_dim->H->shared_dim) shared across blocks, "
        "then per-block Linear(shared_dim->6*d, zero-init) summed into AdaLN modulation "
        "alongside frozen (temb + scale_shift_table_i).",
    )

    raxel_shared_dim: int = Field(
        default=768,
        description="Output dim of the global SwiGLU in raxel_mode='ada' (shared across "
        "all transformer blocks, applied token-wise). Each block's per-block "
        "Linear(shared_dim -> 6*d) lifts it into AdaLN modulation space. Ignored for "
        "pre_residual / cross_attn modes.",
    )


    dual_branch_rgb_lidar: bool = Field(
        default=False,
        description="If True, build a DUAL-BRANCH RGB+LiDAR joint generator (Rays-as-Pixels style): "
        "two independent LTX DiTs (RGB branch = this transformer, LiDAR branch = a deepcopy attached "
        "as transformer.lidar_branch), coupled block-by-block by a NEW inter-modal cross-attention "
        "(self-attn -> inter-modal cross-attn -> text cross-attn -> FFN), with UCPE Relative Ray "
        "Encoding (see joli_pipeline.ray_encoding) as the inter-modal positional encoding. Both branches "
        "are LoRA-finetuned; the inter-modal cross-attn is full-rank and zero-init (warm-starts at "
        "independent-LTX behaviour). Raxels condition the RGB branch only (ada). Must be paired with "
        "conditioning.mode='joint_rgb_lidar'. Patch lives in joli_pipeline.ltx_dual_branch_patch. "
        "Mutually exclusive with joint_raxel_generation and the other forward-replacing patches; "
        "iREPA (a hook) is currently NOT supported with it.",
    )

    rre_geom_dim: int | None = Field(
        default=None,
        description="Per-head channels carrying the RRE ray-geometry rotation in the inter-modal "
        "cross-attn; the rest carry a temporal RoPE. Must be divisible by 4. Defaults to "
        "attention_head_dim // 2. Ignored unless dual_branch_rgb_lidar is True.",
    )

    multi_cam_rgb: bool = Field(
        default=False,
        description="If True, the RGB branch generates the FULL nuScenes camera ring jointly instead "
        "of CAM_FRONT alone. Per RGB block: LTX's self-attn becomes INTRA-camera (the views are folded "
        "into the batch dim -> block-diagonal at zero attention cost), then a NEW inter-camera "
        "self-attention lets the num_cameras views AT ONE LATENT FRAME attend to each other, with the "
        "same UCPE RRE positional encoding as the inter-modal cross-attn (LTX's native 3D RoPE cannot "
        "be used: two cameras' tokens at the same (f,h,w) would get the IDENTICAL encoding). That "
        "module is warm-started from the block's attn1, kept frozen + tied onto it, LoRA-wrapped like "
        "any attention, and its residual is gated by tanh(inter_cam_gate(temb)) with the gate zero-init "
        "(exact warm-start) and timestep-DEPENDENT. The LiDAR branch is untouched (one 360° sensor) and "
        "the inter-modal cross-attn sees all cameras' tokens at once. Requires dual_branch_rgb_lidar "
        "and data.multi_cam. Patch: joli_pipeline.ltx_dual_branch_patch.InterCamSelfAttention.",
    )

    num_cameras: int = Field(
        default=1,
        description="Number of camera views generated jointly when multi_cam_rgb is True (6 for the "
        "full nuScenes ring). Must match len(data.cameras) and the per-camera stacking done by "
        "MultiCamPrecomputedDataset. 1 = ordinary single-view training.",
        ge=1,
    )

    inter_cam_rre_geom_dim: int | None = Field(
        default=None,
        description="Per-head channels carrying the RRE ray-geometry rotation in the INTER-CAMERA "
        "self-attn; the rest carry a temporal RoPE. Must be divisible by 4. Defaults to "
        "attention_head_dim // 2 — i.e. the same split as rre_geom_dim, literally the same encoding as "
        "the inter-modal cross-attn. Do NOT raise it to the full head_dim on the theory that the "
        "temporal half is wasted because all tokens of a group share a latent frame: at dt=0 that half "
        "applies the SAME rotation to Q and K, which cancels in the dot product and leaves plain q.k — "
        "content matching, i.e. the cross-view APPEARANCE channels. Keeping the split also means those "
        "channels wake up unchanged if the inter-cam window is later widened across latent frames. "
        "Ignored unless multi_cam_rgb or multi_cam_lidar is True.",
    )

    rgb_inter_cam_neighbors: int | None = Field(
        default=None,
        description="Ring neighbours on EACH side that an RGB view attends to in its inter-camera pass "
        "(the ring is cyclic in data.cameras order). 1 = itself + its two adjacent views (the user's "
        "design of 2026-09-18, run ..._vae_v2_ring6_local); null = every view, the original ring. Only "
        "the allowed pairs are computed, so the restriction also costs less than the dense pass. "
        "Recorded in the checkpoint, so inference rebuilds the same pattern. Requires multi_cam_rgb.",
        ge=1,
    )

    rgb_inter_cam_time_radius: int = Field(
        default=0, ge=0,
        description="RGB inter-camera latent-time radius: 0 = same time; 1 = t-1,t,t+1. "
        "Time boundaries are clipped. Saved in the checkpoint; requires multi_cam_rgb.",
    )
    rgb_inter_cam_gate_init: float = Field(
        default=0.0, ge=0.0, lt=1.0,
        description="Initial effective RGB inter-camera gate: W=0, b=atanh(value). "
        "Only for new modules; loading a ring checkpoint restores its learned gates.",
    )

    camera_sector_cross_attn: bool = Field(
        default=False,
        description="Connectivity of the INTER-MODAL cross-attn when the RGB branch carries the camera "
        "ring (user design, 2026-09-18). False = dense: every RGB token reads every LiDAR token. True = "
        "tokens only exchange information when they look at the SAME PART OF THE WORLD: an RGB token of "
        "camera c reads the LiDAR tokens of its own latent frame whose azimuth column falls inside c's "
        "field of view, and a LiDAR token reads, at its own latent frame, the cameras whose field of "
        "view contains its column (two of them where neighbouring cameras overlap). The "
        "camera-to-column table is frozen from the nuScenes calibration by joli_pipeline.camera_sectors. "
        "Same module and weights; only which pairs are computed changes. Recorded in the checkpoint. "
        "Requires multi_cam_rgb=True and multi_cam_lidar=False.",
    )

    lidar_latent_width: int = Field(
        default=32,
        ge=1,
        description="Width of the LiDAR latent grid (columns of azimuth), needed BEFORE the first batch "
        "to build the camera_sector_cross_attn table: 32 for the v2 range-image latents (8x8x32 from the "
        "native 32x1024 range image, i.e. 11.25° per column). A wrong value fails loud at the first "
        "forward (the table's shape is asserted against the batch). Ignored unless "
        "camera_sector_cross_attn is True.",
    )

    load_checkpoint_new_inter_cam: bool = Field(
        default=False,
        description="Allow model.load_checkpoint to warm-start a camera-ring run from a SINGLE-CAMERA "
        "checkpoint, whose inter-camera modules do not exist yet: they start from their zero-init gate "
        "(the views begin independent and couple as training opens the gate). Without this flag such a "
        "load is refused, because the same situation normally means a ring model was handed the wrong "
        "checkpoint and would train with silently independent views. Does NOT relax anything else: a "
        "checkpoint that does describe a ring must still match the model exactly.",
    )

    multi_cam_lidar: bool = Field(
        default=False,
        description="If True, the 2nd branch (named 'lidar' internally) generates a per-camera modality "
        "over the camera ring: the OccAny+ DEPTH of the num_cameras_lidar views, while the RGB branch "
        "may stay the single front camera (..._joint_rgb_depth_ring6). Per 2nd-branch block: LTX's "
        "self-attn becomes INTRA-camera (each view attends to all the latent frames of its own camera; "
        "views folded into the batch dim), then an inter-camera self-attn lets each view attend, AT THE "
        "SAME LATENT FRAME, to itself and its ring neighbours (lidar_inter_cam_neighbors), with the UCPE "
        "RRE as positional encoding; same module and timestep-gated zero-init ReZero as multi_cam_rgb. "
        "The inter-modal cross-attn sees all the depth views at once (dense), unless "
        "lidar_cross_attn_front_local_time restricts it. Requires dual_branch_rgb_lidar and "
        "data.multi_cam. Patch: joli_pipeline.ltx_dual_branch_patch.",
    )

    num_cameras_lidar: int = Field(
        default=1,
        description="Number of camera views carried by the 2nd branch when multi_cam_lidar is True (6 for "
        "the depth of the full nuScenes ring). Must match len(data.cameras). 1 = ordinary 2nd branch.",
        ge=1,
    )

    lidar_inter_cam_neighbors: int | None = Field(
        default=1,
        description="Ring neighbours on EACH side that a 2nd-branch view attends to in its inter-camera "
        "pass (the ring is cyclic in data.cameras order). 1 = itself + its two adjacent views (the "
        "user's design, 2026-09-11); null = every view. Recorded in the checkpoint, so inference "
        "rebuilds the same mask. Ignored unless multi_cam_lidar is True.",
        ge=1,
    )

    lidar_cross_attn_front_local_time: bool = Field(
        default=False,
        description="Connectivity of the INTER-MODAL cross-attn when the 2nd branch carries the camera "
        "ring and the RGB branch is the single front camera (user design, 2026-09-12). False = dense: "
        "the front RGB attends to every depth token of every view and every latent frame, and back. "
        "True = the front depth view (data.cameras[0]) keeps that dense cross-attn with the RGB over "
        "the whole clip, while each of the other views exchanges information with the RGB only AT THE "
        "SAME LATENT FRAME, in both directions. Same module and weights; only the attention mask "
        "changes. Recorded in the checkpoint. Requires multi_cam_lidar=True and multi_cam_rgb=False.",
    )

    lidar_other_views_downsample: int = Field(
        default=1,
        ge=1,
        description="Resolution reduction of the 2nd-branch ring views OTHER than the front (user decision, "
        "2026-09-12): the front depth view (data.cameras[0]) keeps the RGB latent grid, the others are "
        "encoded at 1/f of its height and width (f=2: 448x768 -> 224x384 px, 14x24 -> 7x12 latent), same "
        "latent frames, to cut the depth token count. The views are then CONCATENATED on the token axis "
        "(no longer stacked): conditioning.lidar_range_latents_dir and ray_geom_lidar_dir must be mixed-"
        "resolution per-view dirs, and ray_geom_lidar_dir must differ from ray_geom_rgb_dir (the RGB "
        "rays stay the front's full-resolution ones). Recorded in the checkpoint. 1 = uniform ring. "
        "Requires multi_cam_lidar=True and multi_cam_rgb=False.",
    )

    dual_branch_cross_attn_rope: bool = Field(
        default=False,
        description="ABLATION: if True, replace the UCPE Relative Ray Encoding in the inter-modal "
        "cross-attn with LTX's native 3D RoPE (the same image_rotary_emb the self-attention layers "
        "use), applied to Q and K only (V and the attention output untouched). The module structure, "
        "save/load, frozen-base tie and LoRA are identical to the RRE path — only the per-forward "
        "positional transform differs — so rre_geom_dim and the precomputed ray geometry are unused "
        "(the ray_geom dirs are still loaded by the strategy but ignored). Lets us A/B whether RRE's "
        "ray-relative encoding beats a naive 3D-RoPE baseline. Ignored unless dual_branch_rgb_lidar.",
    )

    dual_branch_cross_attn_ray_rope: bool = Field(
        default=False,
        description="ABLATION (Plan A): if True, replace the UCPE Relative Ray Encoding in the "
        "inter-modal cross-attn with a PURE 4-axis rotary on c=(d_x,d_y,d_z,tau) — the token's 3 unit "
        "ray-direction components + its latent frame index — applied to Q and K only (V and the "
        "attention output untouched). Unlike RRE it drops the SE(3) frame and the V/output transform; "
        "unlike dual_branch_cross_attn_rope it uses the token's ray DIRECTION (not the LTX pixel grid) "
        "as the rotary position. Mirrors LTX's interleaved per-axis rotary (theta=10000 log-spaced "
        "bank, repeat_interleave(2)); the 3 direction axes use the raw unit component (no rescale, at "
        "dual_branch_ray_rope_theta_dir), the time axis uses LTX's theta + time scaling. The module "
        "structure, save/load, frozen-base tie and LoRA are identical to the RRE path. MUTUALLY "
        "EXCLUSIVE with dual_branch_cross_attn_rope. rre_geom_dim is unused (the full head_dim is "
        "rotated); the precomputed ray geometry (directions + frame index) IS used. Ignored unless "
        "dual_branch_rgb_lidar.",
    )

    dual_branch_ray_rope_theta_dir: float = Field(
        default=10000.0,
        description="Direction-axis RoPE bank base for dual_branch_cross_attn_ray_rope. Default 10000 "
        "= the same LTX bank as the time axis (most literal 'same frequencies as LTX'). Exposed only "
        "so a lower value (milder high-frequency aliasing over unit directions in [-1,1]) can be A/B'd "
        "later. Ignored unless dual_branch_cross_attn_ray_rope is True.",
    )

    dual_branch_drop_rgb_cross_attn: bool = Field(
        default=False,
        description="ABLATION: if True, set the RGB-branch inter-modal cross-attn to the IDENTITY "
        "(h_rgb_i = h_rgb_s) -> the RGB branch NO LONGER reads the LiDAR branch; the LiDAR branch "
        "STILL reads RGB (h_lidar_i unchanged). Isolates whether the RGB stream benefits from "
        "attending to LiDAR. The RGB-branch inter_cross_attn modules are kept (instantiated, "
        "zero-init out) but FROZEN (requires_grad=False) so they leave the optimizer and don't trip "
        "the DDP/DeepSpeed unused-parameter check; save/load stay strict-compatible (they're still "
        "saved/loaded at their frozen values, so the resume chain works). Orthogonal to the rope/"
        "ray_rope PE flags (the unused RGB->LiDAR PE just doesn't matter). LOAD-BEARING at inference "
        "(same weights either way -> silent mismatch): pass generate_val_dual.py --drop_rgb_cross_attn "
        "(auto-enabled by the *_no_rgb_ca* run-name marker). Ignored unless dual_branch_rgb_lidar.",
    )

    dual_branch_qk_norm: bool = Field(
        default=False,
        description="If True, add an across-heads RMSNorm on the projected Q/K of EVERY inter-modal "
        "cross-attn (LTX's qk_norm='rms_norm_across_heads', identity init), which the fresh "
        "cross-attn otherwise lacks while LTX norms Q/K everywhere else — it bounds the attention "
        "logits in long training. Warm-start preserved (the zero-init out / ReZero gate still zeroes "
        "the residual at step 0). Self-describing: saved in the inter_cross_attn state and detected "
        "from the checkpoint at inference. Ignored unless dual_branch_rgb_lidar (also applies to "
        "single_branch_rgb_lidar's shared inter_cross_attn when that path is used).",
    )

    dual_branch_cross_attn_gate: bool = Field(
        default=False,
        description="If True, gate every inter-modal cross-attn residual by a learnable scalar "
        "tanh(alpha) per block (ReZero/LayerScale; alpha zero-init) -> h + tanh(alpha)*ca(...). "
        "Gives an interpretable, continuous per-block coupling-vs-depth profile (the continuous "
        "generalisation of dual_branch_drop_rgb_cross_attn's binary limit) and later lets us "
        "instantiate the cross-attn only every k blocks. ⚠️ With the gate the cross-attn out-proj "
        "uses its STANDARD init, not zero-init (a zero gate x zero out-proj = dead gradients); the "
        "zero-init gate alone provides the warm-start. Self-describing at inference. Ignored unless "
        "dual_branch_rgb_lidar.",
    )

    dual_branch_tie_frozen_base: bool = Field(
        default=True,
        description="If True (default), tie the LiDAR branch's frozen base weights to the RGB "
        "branch's so only ONE copy of the ~2B frozen LTX base lives in memory (saves ~3.8 GB/GPU "
        "in bf16). Always exact: both branches' base is frozen for the whole run and starts "
        "bit-identical (the lidar_branch deepcopy), diverging only via independent LoRA + the "
        "inter-modal cross-attn -- so the dual forward is bit-identical with the tie on. Applied "
        "after accelerator.prepare (final device/dtype). Set False only to A/B the memory saving. "
        "Ignored unless dual_branch_rgb_lidar is True.",
    )


    # noinspection PyNestedDecorators
    @field_validator("model_source", mode="before")
    @classmethod
    def validate_model_source(cls, v):  # noqa: ANN001, ANN206
        """Try to convert model source to LtxvModelVersion if possible."""
        if isinstance(v, (str, LtxvModelVersion)):
            try:
                return LtxvModelVersion(v)
            except ValueError:
                return v
        return v

    @model_validator(mode="after")
    def _validate_dual_branch_cross_attn_pe(self):
        """The inter-modal cross-attn PE modes are mutually exclusive."""
        n_pe = (int(self.dual_branch_cross_attn_rope) + int(self.dual_branch_cross_attn_ray_rope)
               )
        if n_pe > 1:
            raise ValueError(
                "dual_branch_cross_attn_rope / dual_branch_cross_attn_ray_rope / cross_attn_lg_rope "
                "are mutually exclusive (pick at most one inter-modal cross-attn positional encoding)."
            )
        if self.dual_branch_drop_rgb_cross_attn and not self.dual_branch_rgb_lidar:
            raise ValueError(
                "dual_branch_drop_rgb_cross_attn requires model.dual_branch_rgb_lidar=True "
                "(it ablates the dual-branch RGB->LiDAR inter-modal cross-attn)."
            )
        # --- multi-camera ring -------------------------------------------------------------
        if self.multi_cam_rgb:
            if not self.dual_branch_rgb_lidar:
                raise ValueError(
                    "multi_cam_rgb requires model.dual_branch_rgb_lidar=True (the inter-camera "
                    "self-attn is implemented on the dual branch's RGB blocks only)."
                )
            if self.num_cameras < 2:
                raise ValueError(
                    f"multi_cam_rgb needs model.num_cameras >= 2 (got {self.num_cameras}); "
                    "6 for the full nuScenes ring."
                )
            if self.dual_branch_cross_attn_rope:
                raise ValueError(
                    "multi_cam_rgb + dual_branch_cross_attn_rope is not implemented: the native LTX "
                    "rope tables are built on the per-camera grid at batch B*num_cameras while the "
                    "inter-modal query set is all num_cameras*L_cam tokens at batch B. Use the "
                    "default RRE (or dual_branch_cross_attn_ray_rope)."
                )
            if self.camera_sector_cross_attn and self.multi_cam_lidar:
                raise ValueError(
                    "model.camera_sector_cross_attn pairs each RGB camera with its azimuth sector of "
                    "ONE 360° LiDAR; it is not defined against a per-camera 2nd branch "
                    "(multi_cam_lidar=True)."
                )
        elif self.num_cameras != 1:
            raise ValueError(
                f"model.num_cameras={self.num_cameras} is meaningless without multi_cam_rgb=True."
            )
        if self.load_checkpoint_new_inter_cam:
            if not self.load_checkpoint:
                raise ValueError(
                    "model.load_checkpoint_new_inter_cam only means something with "
                    "model.load_checkpoint set (it relaxes THAT load)."
                )
            if (self.resume_from_step or 0) > 0:
                raise ValueError(
                    "model.load_checkpoint_new_inter_cam is for warm-starting a ring from a "
                    "single-camera run (resume_from_step 0). On a segmented resume "
                    f"(resume_from_step={self.resume_from_step}) a missing inter-camera module means "
                    "the wrong checkpoint, not a warm start."
                )
        if not self.multi_cam_rgb and (self.rgb_inter_cam_neighbors is not None
                                       or self.camera_sector_cross_attn
                                       or self.rgb_inter_cam_time_radius
                                       or self.rgb_inter_cam_gate_init):
            raise ValueError(
                "RGB inter-camera neighbours / time radius / gate init / camera sectors configure the RGB "
                "ring's attention; they are meaningless without multi_cam_rgb=True."
            )
        # --- camera ring on the 2nd branch (the depth ring) ----------------------------------
        if self.multi_cam_lidar:
            if not self.dual_branch_rgb_lidar:
                raise ValueError(
                    "multi_cam_lidar requires model.dual_branch_rgb_lidar=True (the 2nd-branch ring is "
                    "implemented on the dual branch only)."
                )
            if self.num_cameras_lidar < 2:
                raise ValueError(
                    f"multi_cam_lidar needs model.num_cameras_lidar >= 2 (got {self.num_cameras_lidar}); "
                    "6 for the full nuScenes ring."
                )
            if self.dual_branch_cross_attn_rope:
                raise ValueError(
                    "multi_cam_lidar + dual_branch_cross_attn_rope / cross_attn_lg_rope is not "
                    "implemented (both assume one 2nd-branch view per sample). Use the default RRE."
                )
        elif self.num_cameras_lidar != 1:
            raise ValueError(
                f"model.num_cameras_lidar={self.num_cameras_lidar} is meaningless without "
                "multi_cam_lidar=True."
            )
        if self.lidar_other_views_downsample > 1 and (not self.multi_cam_lidar or self.multi_cam_rgb):
            raise ValueError(
                "model.lidar_other_views_downsample > 1 needs multi_cam_lidar=True and a single-view (front) "
                "RGB branch (multi_cam_rgb=False): the front depth view keeps the RGB grid."
            )
        if self.lidar_cross_attn_front_local_time:
            if not self.multi_cam_lidar:
                raise ValueError(
                    "model.lidar_cross_attn_front_local_time=True needs multi_cam_lidar=True (it restricts "
                    "how the 2nd-branch camera ring reads the RGB)."
                )
            if self.multi_cam_rgb:
                raise ValueError(
                    "model.lidar_cross_attn_front_local_time assumes a single-view (front) RGB branch; "
                    "it is not defined with multi_cam_rgb=True."
                )
        return self


class LoraConfig(ConfigBaseModel):
    """Configuration for LoRA fine-tuning"""

    rank: int = Field(
        default=64,
        description="Rank of LoRA adaptation",
        ge=2,
    )

    alpha: int = Field(
        default=64,
        description="Alpha scaling factor for LoRA",
        ge=1,
    )

    dropout: float = Field(
        default=0.0,
        description="Dropout probability for LoRA layers",
        ge=0.0,
        le=1.0,
    )

    target_modules: list[str] = Field(
        default=("to_k", "to_q", "to_v", "to_out.0"),
        description="List of modules to target with LoRA",
    )


class ConditioningConfig(ConfigBaseModel):
    """Configuration for conditioning during training"""

    mode: Literal["joint_rgb_lidar"] = "joint_rgb_lidar"

    latents_dir: str = Field(
        default="latents",
        description="Directory NAME (under .precomputed/) of the RGB video latents (the dataset's primary "
        "source: its stems define the sample list). Wan runs: e.g. latents_wan_384x224.",
    )
    conditions_dir: str = Field(
        default="conditions",
        description="Directory NAME (under .precomputed/) of the text conditions. Wan runs: conditions_umt5.",
    )

    # --- Dual-branch RGB+LiDAR generation (conditioning.mode='joint_rgb_lidar') ---
    lidar_range_latents_dir: str = Field(
        default="lidar_range_latents",
        description="Directory NAME (under .precomputed/) of the per-clip LiDAR range-image latents "
        "(second generated stream). Cross-matched against the RGB video latents by stem.",
    )
    ray_geom_rgb_dir: str = Field(
        default="ray_geom_rgb",
        description="Directory NAME (under .precomputed/) of the per-clip RGB ray-geometry tensors "
        "(L,6)=[o,d] in ego-0, for UCPE RRE. From scripts/precompute_ray_geom.py.",
    )
    ray_geom_lidar_dir: str = Field(
        default="ray_geom_lidar",
        description="Directory NAME (under .precomputed/) of the per-clip LiDAR ray-geometry tensors "
        "(L,6)=[o,d] in ego-0, for UCPE RRE.",
    )
    dual_inject_raxel: bool = Field(
        default=True,
        description="If True, condition the RGB branch on raxels (ada injection) in the dual-branch "
        "model; loads dual_raxel_latents_dir as a data source (clips lacking it are skipped).",
    )
    dual_raxel_latents_dir: str = Field(
        default="raxel_latents_s50",
        description="Directory NAME (under .precomputed/) of the raxel latents used as RGB-branch "
        "conditioning in the dual-branch model. Ignored unless dual_inject_raxel.",
    )
    dual_inject_rabeam: bool = Field(
        default=False,
        description="If True, condition the LiDAR branch on rabeams (ada injection) in the dual-branch "
        "model — the LiDAR-side analogue of raxel (per-pixel d+o LiDAR-beam map, VAE-encoded). Loads "
        "dual_rabeam_latents_dir as a data source (clips lacking it are skipped).",
    )
    dual_rabeam_latents_dir: str = Field(
        default="rabeam_latents_vae_v2",
        description="Directory NAME (under .precomputed/) of the rabeam latents used as LiDAR-branch "
        "conditioning in the dual-branch model. Ignored unless dual_inject_rabeam.",
    )
    lidar_loss_coeff: float = Field(
        default=0.5,
        description="Weight on the LiDAR flow-matching loss in the dual-branch model: "
        "loss = loss_rgb + lidar_loss_coeff * loss_lidar.",
        ge=0.0,
    )
    lidar_noise: bool = Field(
        default=False,
        description="Ablation/control: replace the precomputed range-LiDAR latents (x0_lidar) with "
        "DETERMINISTIC per-clip Gaussian noise (seeded by the clip stem), instead of the real VAE "
        "latents. Shape/meta stay those of the loaded latent; only the values become noise. Tests "
        "whether the LiDAR branch actually feeds geometry to RGB via inter-modal cross-attn. Typically "
        "paired with lidar_loss_coeff=0. Only valid with the dual-branch model "
        "(mode='joint_rgb_lidar' / dual_branch_rgb_lidar=True).",
    )
    lidar_drop_p: float = Field(
        default=0.1,
        description="Probability of replacing the LiDAR input stream with its learned null (CFG dropout) "
        "in the dual-branch model. The dropped sample is excluded from the LiDAR loss.",
        ge=0.0,
        le=1.0,
    )
    modality_drop_mode: Literal["null_token", "cross_attn_identity"] = Field(
        default="null_token",
        description="How rgb_drop_p / lidar_drop_p mask a modality in the joint RGB+LiDAR model (dual or "
        "single branch).\n"
        "* 'null_token' (default, legacy): the dropped stream's INPUT latent is replaced by its "
        "learned null (rgb_null / lidar_null) before proj_in — the modality is destroyed for "
        "everyone, including its own branch, so the dropped sample is excluded from that "
        "modality's loss.\n"
        "* 'cross_attn_identity': the dropped ('masked') modality keeps its real noisy latent and "
        "is still generated — only the OTHER ('healthy') branch's inter-modal cross-attn TOWARDS it "
        "becomes the identity for that sample (lidar_drop -> the RGB branch's cross-attn is the "
        "identity; rgb_drop -> the LiDAR branch's is). The masked branch still reads the healthy "
        "one, and BOTH losses are computed on every sample (no drop-based loss exclusion). "
        "rgb_null / lidar_null are then unused -> the trainer freezes them (kept instantiated so "
        "save/load stay strict-compatible). Train-time counterpart of the inference "
        "--drop_rgb_cross_attn flag, but per-sample and in both directions. On the single branch the "
        "cut applies to one direction of the shared inter_cross_attn (same semantics).",
    )
    cfg_uncond_p: float = Field(
        default=0.0,
        description="Probability (per SAMPLE) of the JOINT unconditional drop targeted at inference-time "
        "CFG: the text is replaced by the null prompt embedding AND the RGB branch's inter-modal "
        "cross-attn towards LiDAR becomes the identity (i.e. the sample's lidar_drop_mask is set, which "
        "under modality_drop_mode='cross_attn_identity' blinds RGB to LiDAR while keeping the LiDAR "
        "latent intact and BOTH losses evaluated). Gives the CFG's uncond pass an IN-DISTRIBUTION "
        "training signal in which text and inter-modal conditioning are dropped TOGETHER — unlike "
        "rgb_drop_p / lidar_drop_p, which are independent of each other and of the text.\n"
        "The null mass is allocated ONLY to the noise regimes inference actually visits: 'joint' "
        "(diagonal, the nominal regime), 'independent' (the off-diagonal neighbourhood of the "
        "lidar_lead / rgb_lead modes) and 'lidar_clean' (RGB | clean LiDAR — where the annealed mode "
        "lands after u*~0.7 and where the whole 2nd leg of the cascade lives). It is NOT applied to "
        "'rgb_clean' (LiDAR | clean RGB): s_rgb=0 there, so the RGB branch denoises nothing, there is "
        "no RGB guidance direction to learn, and inference never visits that corner. Joint RGB+LiDAR "
        "model (dual or single branch); requires modality_drop_mode='cross_attn_identity'.",
        ge=0.0,
        le=1.0,
    )
    cfg_uncond_drop_text: bool = Field(
        default=True,
        description="Whether the cfg_uncond_p drop ALSO nulls the caption.\n"
        "* True (default): full joint uncond — null text + RGB->LiDAR cross-attn identity. Inference "
        "counterpart: --cfg_drop_cross_attn WITH --negative_prompt <cfg_uncond_prompt>.\n"
        "* False: the caption is ALWAYS kept and only the cross-attn is cut, so the guidance direction "
        "learnt is 'reads LiDAR vs does not', with the text present on both sides. Inference "
        "counterpart: --cfg_drop_cross_attn with the USUAL negative prompt (the uncond pass keeps a "
        "real caption, which is what the model saw at training). No null prompt is encoded.",
    )
    cfg_uncond_prompt: str = Field(
        default="",
        description="Text encoded ONCE at trainer init (T5, max_sequence_length=256) and cached as the "
        "null prompt embedding used by cfg_uncond_p. The empty string is the PixArt/LTX caption-dropout "
        "convention. MUST match the --negative_prompt passed to the eval script, otherwise the CFG's "
        "uncond pass is again out-of-distribution. Ignored when cfg_uncond_drop_text is False.",
    )
    lidar_branch_drop_p: float = Field(
        default=0.0,
        description="Probability (per OPTIMIZATION step) of DROPPING the whole LiDAR branch: the forward "
        "runs in rgb_only mode (LiDAR transformer blocks + BOTH inter-modal cross-attns skipped -> the two "
        "cross-attns become the identity, the RGB stream is decoupled from LiDAR that step), and the LiDAR "
        "loss is NOT evaluated. The decision is constant across the gradient-accumulation window and "
        "synchronized across all ranks. Distinct from lidar_drop_p (which CFG-nulls the LiDAR input but "
        "keeps the branch running). Train-time counterpart of the inference --rgb_only ablation. Only valid "
        "with the dual-branch model (mode='joint_rgb_lidar' / dual_branch_rgb_lidar=True).",
        ge=0.0,
        le=1.0,
    )
    dual_regime_probs: dict[str, float] = Field(
        default_factory=lambda: {
            "rgb_clean": 0.3,
            "lidar_clean": 0.3,
            "joint": 0.3,
            "independent": 0.1,
        },
        description="Per-sample noise-regime probabilities for joint_rgb_lidar training: 'rgb_clean' "
        "(s_rgb=0 -> lidar_from_rgb), 'lidar_clean' (s_lidar=0 -> rgb_from_lidar), 'joint' (diagonal), "
        "'independent'. Normalized at use.",
    )


    raxel_loss_coeff: float = Field(
        default=0.5,
        description="Weight on the raxel flow-matching loss in joint generation: "
        "loss = loss_rgb + raxel_loss_coeff * loss_raxel. Single-stream so a higher coeff is safe; "
        "0.5 targets forward/inverse/joint mode parity (0.2 would under-train the inverse mode).",
        ge=0.0,
    )

    rgb_drop_p: float = Field(
        default=0.1,
        description="Probability of replacing the RGB input stream with the learned rgb_null during "
        "joint training (CFG dropout). Enables classifier-free guidance for raxels|video p(r|x). The "
        "dropped sample is excluded from the RGB loss. Ignored unless conditioning.mode='joint_raxel'.",
        ge=0.0,
        le=1.0,
    )

    raxel_drop_p: float = Field(
        default=0.1,
        description="Probability of replacing the raxel input stream with the learned raxel_null during "
        "joint training (CFG dropout). Enables classifier-free guidance for video|raxels p(x|r). The "
        "dropped sample is excluded from the raxel loss. Ignored unless conditioning.mode='joint_raxel'.",
        ge=0.0,
        le=1.0,
    )

    regime_probs: dict[str, float] = Field(
        default_factory=lambda: {
            "video_clean": 0.3,
            "raxel_clean": 0.3,
            "joint": 0.3,
            "independent": 0.1,
        },
        description="Per-sample noise-regime sampling probabilities for joint_raxel training, aligned with "
        "the 3 inference trajectories + an independent-noise tail for regularization: 'video_clean' "
        "(s_x=0 everywhere, raxel noised -> raxel_from_video), 'raxel_clean' (s_r=0 everywhere, RGB noised "
        "-> video_from_raxel), 'joint' (diagonal s_x=s_r), 'independent' (s_x, s_r independent). "
        "Normalized at use. Ignored unless conditioning.mode='joint_raxel'.",
    )

    first_frame_conditioning_p: float = Field(
        default=0.1,
        description="Probability of conditioning on the first frame during training",
        ge=0.0,
        le=1.0,
    )

    reference_latents_dir: str = Field(
        default="ref_latents",
        description="Directory name for latents of reference videos when using reference_video mode",
    )


    raxel_ucg_rate: float = Field(
        default=0.15,
        description="Probability of zeroing out raxel_context during training to enable "
        "classifier-free guidance on the raxel conditioning. Ignored if "
        "model.raxel_conditioning is False.",
        ge=0.0,
        le=1.0,
    )


class OptimizationConfig(ConfigBaseModel):
    """Configuration for optimization parameters"""

    learning_rate: float = Field(
        default=5e-4,
        description="Learning rate for optimization",
    )

    steps: int = Field(
        default=3000,
        description="Number of training steps",
    )

    lr_schedule_steps: int | None = Field(
        default=None,
        description="Horizon (in global optimizer steps) over which the LR warmup+decay is sized. "
        "If null, the LR schedule spans `steps` (the default). Set it LARGER than `steps` to train "
        "for `steps` but have the LR evolve as if heading to `lr_schedule_steps` — e.g. steps=15000, "
        "lr_schedule_steps=30000 stops at 15k with the LR only ~halfway down its 30k decay. "
        "The training loop still stops at `steps`; only the scheduler horizon changes.",
    )

    batch_size: int = Field(
        default=2,
        description="Batch size for training",
    )

    gradient_accumulation_steps: int = Field(
        default=1,
        description="Number of steps to accumulate gradients",
    )

    max_grad_norm: float = Field(
        default=1.0,
        description="Maximum gradient norm for clipping",
    )

    optimizer_type: Literal["adamw", "adamw8bit"] = Field(
        default="adamw",
        description="Type of optimizer to use for training",
    )

    fused_optimizer: bool = Field(
        default=True,
        description="Use the fused CUDA implementation of the optimizer (AdamW) when a GPU is "
        "available. Fewer kernel launches per optimizer step; numerically equivalent. Ignored on CPU.",
    )

    scheduler_type: Literal[
        "constant",
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "trapezoid",
    ] = Field(
        default="linear",
        description="Type of scheduler to use for training. 'trapezoid' is the WSD shape: linear "
        "warmup over `lr_warmup_steps`, then a CONSTANT plateau at `learning_rate`, then a linear "
        "decay to `scheduler_params.end_factor` (default 0.0) starting at "
        "`scheduler_params.decay_start_step`. That step is an ABSOLUTE global optimizer step, so a "
        "segmented (chained) run renders the same curve as an uninterrupted one.",
    )

    scheduler_params: dict = Field(
        default_factory=dict,
        description="Parameters for the scheduler",
    )

    lr_warmup_steps: int = Field(
        default=0,
        description="Linear LR warmup from ~0 to learning_rate over this many optimizer steps. "
        "Applied as a SequentialLR prefix to the chosen scheduler. 0 disables warmup.",
        ge=0,
    )

    enable_gradient_checkpointing: bool = Field(
        default=False,
        description="Enable gradient checkpointing to save memory at the cost of slower training",
    )

    # --- Weight EMA (evaluation shadow) — joli_pipeline.weight_ema -------------------------
    # A passive fp32 EMA of the TRAINABLE params only (LoRA + the new modules; the frozen backbone
    # is excluded by construction since the shadow is built from the requires_grad filter). Never
    # used in the forward: it is written as a PARALLEL checkpoint (`*_ema_step_N.safetensors`, same
    # format/keys as the raw one) and evaluated in its place. Its reason to exist is to replace an
    # LR decay — with `scheduler_type: constant` the last-iterate weights sit at the SGD noise
    # floor, and the EMA is what averages that noise out.
    ema_enabled: bool = Field(
        default=False,
        description="Maintain an fp32 EMA of the trainable weights and save it as a parallel "
        "checkpoint (`lora_weights_ema_step_*.safetensors` + the matching module files). Pairs "
        "with scheduler_type='constant': the EMA plays the role the LR decay would have played.",
    )

    ema_decay: float = Field(
        default=0.9999,
        description="Target EMA decay. The decay actually applied at step k after `ema_start_step` "
        "is min(ema_decay, (1+k)/(10+k)) when `ema_ramp` is on, so this is an upper bound reached "
        "asymptotically (at 30k steps the effective decay is ~0.9997, i.e. an average over the "
        "last ~3.2k steps).",
        gt=0.0,
        lt=1.0,
    )

    ema_start_step: int | None = Field(
        default=None,
        description="Global optimizer step at which the EMA starts averaging. Before it, the "
        "shadow simply TRACKS the weights (so the LR-warmup transient is never averaged in). "
        "null = start at `lr_warmup_steps`.",
        ge=0,
    )

    ema_ramp: bool = Field(
        default=True,
        description="Ramp the decay as min(ema_decay, (1+k)/(10+k)). Keep it on: without it an EMA "
        "at 0.9999 still carries 41% of its init at step 10000, which makes every intermediate EMA "
        "checkpoint junk.",
    )

    ema_shard: bool = Field(
        default=True,
        description="Shard the fp32 shadow across ranks (whole tensors, greedy-balanced). Params "
        "stay REPLICATED and bit-identical under DDP / DeepSpeed ZeRO-1/2, so each rank EMA-ing its "
        "own subset gives bit-identical numbers at 1/world_size of the VRAM (2.44 G params: 9.8 GB "
        "replicated -> 1.2 GB per rank on 8 GPUs) and 1/world_size of the HBM traffic. The premise "
        "is verified at runtime when `ema_verify_replicated` is on. false = one full shadow per "
        "rank (simpler, no gather at checkpoint time, +8.6 GB/GPU here).",
    )

    ema_verify_replicated: bool = Field(
        default=True,
        description="Check (twice: at build, and after the first EMA step) that the params really "
        "are bit-identical across ranks — the premise the sharded shadow rests on. One broadcast "
        "pass over the trainable params, ~1 s, twice per run. Ignored when `ema_shard` is off.",
    )

    ema_checkpoint_steps: list[int] | None = Field(
        default=None,
        description="Steps at which the EMA weights are written. null = every step that saves an "
        "ordinary checkpoint. Use a SUBSET of `checkpoints.steps` to halve the disk cost (an EMA "
        "checkpoint weighs as much as the raw one — ~4.9 GB for the dual-branch run). The final "
        "step of training always writes one.",
    )


class AccelerationConfig(ConfigBaseModel):
    """Configuration for hardware acceleration and compute optimization"""

    mixed_precision_mode: Literal["no", "fp16", "bf16"] | None = Field(
        default="bf16",
        description="Mixed precision training mode",
    )

    quantization: QuantizationOptions | None = Field(
        default=None,
        description="Quantization precision to use",
    )

    load_text_encoder_in_8bit: bool = Field(
        default=False,
        description="Whether to load the text encoder in 8-bit precision to save memory",
    )

    compile_with_inductor: bool = Field(
        default=True,
        description="Compile the model with Torch Inductor",
    )

    compilation_mode: Literal["default", "reduce-overhead", "max-autotune"] = Field(
        default="reduce-overhead",
        description="Compilation mode for Torch Inductor",
    )

    allow_tf32: bool = Field(
        default=True,
        description="Allow TF32 tensor-core matmuls on Ampere+ GPUs (cuda.matmul + cudnn + "
        "float32_matmul_precision='high'). Free speedup for any fp32 matmul. ⚠️ Changes numerics "
        "slightly — set to false for bit-exact reproducibility / debugging.",
    )

    deepspeed_zero_stage: Literal[0, 1, 2] | None = Field(
        default=None,
        description="DeepSpeed ZeRO stage for sharding optimizer states (1) / + gradients (2) "
        "across GPUs, no CPU offload. None or 0 = off (plain DDP). Parameters stay REPLICATED "
        "(only optimizer states / gradients are sharded), so it is compatible with the dual-branch "
        "frozen-base tie and the custom forward — unlike FSDP, which flattens params and breaks the "
        "tie. Frees ~11 GB (stage 1) / ~16 GB (stage 2) per GPU on the ~2.1B-trainable dual-branch "
        "run. Requires the `deepspeed` package and a single trainable model (no Plücker encoder / "
        "iREPA projectors, which would each need their own engine); effective only with >1 process.",
    )


class DataConfig(ConfigBaseModel):
    """Configuration for data loading and processing"""

    preprocessed_data_root: str | list[str] = Field(
        description="Path to folder containing preprocessed training data. May also be a LIST of "
        "roots (e.g. [nuscenes_clips/train, ncore_clips/train]) — they are concatenated into a "
        "single training set (each root must expose the same .precomputed/ subdir layout). A "
        "single string (or 1-element list) keeps the original single-dataset behaviour.",
    )

    num_dataloader_workers: int = Field(
        default=2,
        description="Number of background processes for data loading (0 means synchronous loading)",
        ge=0,
    )

    persistent_workers: bool = Field(
        default=True,
        description="Keep dataloader worker processes alive across epochs (avoids respawn + "
        "dataset re-init each epoch). Machine-dependent — tune per node. Ignored when "
        "num_dataloader_workers == 0.",
    )

    prefetch_factor: int = Field(
        default=2,
        description="Number of batches each dataloader worker prefetches ahead. Deepens the "
        "prefetch queue to hide per-step .pt I/O behind GPU compute. Ignored when "
        "num_dataloader_workers == 0.",
        ge=1,
    )

    multi_cam: bool = Field(
        default=False,
        description="If True, build a MultiCamPrecomputedDataset instead of a PrecomputedDataset: one "
        "sample = one clip across the whole camera ring. Per-camera sources (latents, raxel_latents, "
        "ray_geom_rgb — files named <stem>_<cam>.pt) are stacked on a new axis 1 in `cameras` order; "
        "bare-stem sources (the LiDAR ones) are passed through; `conditions` is read once from the "
        "first camera (the ring shares ONE caption by design). Must be paired with "
        "model.multi_cam_rgb and/or model.multi_cam_lidar. When only the 2nd branch carries the ring "
        "(depth ring), the RGB-branch sources (latents, raxel latents) are read for the first camera "
        "only, like `conditions`. Single-root only.",
    )

    cameras: list[str] = Field(
        default_factory=lambda: list(RING_CAMERAS),
        description="Ordered camera short names of the ring (file-stem suffixes). The order is "
        "arbitrary for the model — the RRE ray geometry is what identifies a view — but it MUST be "
        "identical between training and inference, so it is pinned here. Ignored unless multi_cam.",
    )


    raxel_latents_dir: str | None = Field(
        default=None,
        description="Path to a directory of precomputed per-clip raxel latents (one ``<stem>.pt`` "
        "per clip, schema matching scripts/precompute_raxel_latents.py). Required when "
        "model.raxel_conditioning is True. The trainer eagerly loads everything at init and "
        "looks up per-clip latents by sample stem.",
    )

    ray_geom_rgb_dir: str | None = Field(
        default=None,
        description="Path to a directory of precomputed per-clip RGB ray-geometry tensors (one "
        "``<stem>.pt`` holding {'rays': (L, 6) fp32 [o, d] in ego-0, 'num_frames', 'height', "
        "'width'}, from joli_pipeline/scripts/precompute_ray_geom.py --modalities rgb). Required when "
        "model.ucpe_self_attn is True. Eagerly loaded at init and looked up by sample stem (mirrors "
        "raxel_latents_dir). NB: distinct from the dual-strategy basename "
        "conditioning.ray_geom_rgb_dir — this is a full path for the single-branch trainer lookup.",
    )


    class_labels_json: str | list[str] | None = Field(
        default=None,
        description="Path to a clip-class JSON (produced by joli_pipeline/scripts/classify_clips.py). "
        "Schema: {\"classes\": [...], \"by_split\": {\"<split>\": {\"<stem>\": \"<class>\"}}}. "
        "Required when class_balanced_sampling is True; the trainer flattens by_split into a "
        "single stem -> class map. May also be a LIST of JSONs (e.g. clip_classes.json + "
        "ncore_clip_classes.json) which are merged — use this when preprocessed_data_root is a "
        "list so the labels cover every dataset's stems.",
    )

    class_balanced_sampling: bool = Field(
        default=False,
        description="If True, replace shuffle=True by a WeightedRandomSampler that mixes "
        "50% natural distribution + 50% uniform-per-class (rebalances rare maneuvers like "
        "turns/lane-changes). Requires class_labels_json.",
    )

    class_sampling_weights: dict[str, float] | None = Field(
        default=None,
        description="Multiplicative factors on the natural distribution, keyed by class label "
        "(e.g. ``{straight: 0.1, stop: 0.1}`` to sample those clips 10x less often). Unlisted "
        "classes default to 1.0. Per-sample sampler weight is just ``factor[class_i]`` — "
        "PyTorch's WeightedRandomSampler normalizes internally. Requires class_labels_json. "
        "Mutually exclusive with class_balanced_sampling.",
    )

    resume_continues_sample_order: bool = Field(
        default=True,
        description="On a segmented resume (model.resume_from_step > 0), fast-forward the training "
        "sampler past the samples the earlier segment already consumed, so the resumed segment "
        "CONTINUES the data order instead of replaying it from the dataset's start. Without it, a "
        "25000->30000 resume re-trains on exactly the batches of steps 0->5000 (see errors.md). "
        "It also pins the shuffle stream to an explicitly seeded generator, making the data order a "
        "pure function of (seed, epoch) rather than of an accelerate-internal derived seed. "
        "Set False ONLY to bit-reproduce a run trained before this fix.",
    )

    @model_validator(mode="after")
    def _validate_class_sampling(self) -> "DataConfig":
        if self.class_balanced_sampling and self.class_sampling_weights:
            raise ValueError(
                "class_balanced_sampling and class_sampling_weights are mutually exclusive — "
                "set at most one."
            )
        if self.class_sampling_weights is not None:
            if self.class_labels_json is None:
                raise ValueError("class_sampling_weights requires class_labels_json to be set.")
            for k, v in self.class_sampling_weights.items():
                if v < 0:
                    raise ValueError(
                        f"class_sampling_weights[{k!r}] = {v} must be >= 0 (got a negative weight)."
                    )
        if self.class_balanced_sampling and self.class_labels_json is None:
            raise ValueError("class_balanced_sampling requires class_labels_json to be set.")
        return self


class ValidationConfig(ConfigBaseModel):
    """Configuration for validation during training"""

    prompts: list[str] = Field(
        default_factory=list,
        description="List of prompts to use for validation",
    )

    negative_prompt: str = Field(
        default="worst quality, inconsistent motion, blurry, jittery, distorted",
        description="Negative prompt to use for validation examples",
    )

    images: list[str] | None = Field(
        default=None,
        description="List of image paths to use for validation. "
        "One image path must be provided for each validation prompt",
    )

    reference_videos: list[str] | None = Field(
        default=None,
        description="List of reference video paths to use for validation. "
        "One video path must be provided for each validation prompt",
    )

    video_dims: tuple[int, int, int] = Field(
        default=(704, 480, 161),
        description="Dimensions of validation videos (width, height, frames)",
    )

    fps: int = Field(
        default=24,
        description="Frames per second used both for the pipeline's temporal encoding "
        "(frame_rate) and for the exported MP4. Should match the fps of the training "
        "clips to avoid a temporal-RoPE mismatch.",
        gt=0,
    )

    seed: int = Field(
        default=42,
        description="Random seed used when sampling validation videos",
    )

    inference_steps: int = Field(
        default=50,
        description="Number of inference steps for validation",
        gt=0,
    )

    interval: int | None = Field(
        default=100,
        description="Number of steps between validation runs. If None, validation is disabled.",
        gt=0,
    )

    videos_per_prompt: int = Field(
        default=1,
        description="Number of videos to generate per validation prompt",
        gt=0,
    )

    guidance_scale: float = Field(
        default=3.5,
        description="Guidance scale to use during validation",
        ge=1.0,
    )

    skip_initial_validation: bool = Field(
        default=False,
        description="Skip validation video sampling at step 0 (beginning of training)",
    )

    @field_validator("images")
    @classmethod
    def validate_num_images(cls, v: list[str] | None, info: ValidationInfo) -> list[str] | None:
        """Validate that number of images (if provided) matches number of prompts."""
        num_prompts = len(info.data.get("prompts", []))
        if v is not None and len(v) != num_prompts:
            raise ValueError(f"Number of images ({len(v)}) must match number of prompts ({num_prompts})")
        return v

    @field_validator("reference_videos")
    @classmethod
    def validate_num_reference_videos(cls, v: list[str] | None, info: ValidationInfo) -> list[str] | None:
        """Validate that number of reference videos (if provided) matches number of prompts."""
        num_prompts = len(info.data.get("prompts", []))
        if v is not None and len(v) != num_prompts:
            raise ValueError(f"Number of reference videos ({len(v)}) must match number of prompts ({num_prompts})")
        return v


class CheckpointsConfig(ConfigBaseModel):
    """Configuration for model checkpointing during training"""

    interval: int | None = Field(
        default=None,
        description="Number of steps between checkpoint saves. If None, intermediate checkpoints are disabled.",
        gt=0,
    )

    steps: list[int] | None = Field(
        default=None,
        description="Explicit list of global steps at which to save a checkpoint. When non-null, "
        "takes precedence over ``interval`` (which is then ignored).",
    )

    keep_last_n: int = Field(
        default=1,
        description="Number of most recent checkpoints to keep. Set to -1 to keep all checkpoints.",
        ge=-1,
    )


class HubConfig(ConfigBaseModel):
    """Configuration for Hugging Face Hub integration"""

    push_to_hub: bool = Field(default=False, description="Whether to push the model weights to the Hugging Face Hub")
    hub_model_id: str | None = Field(
        default=None, description="Hugging Face Hub repository ID (e.g., 'username/repo-name')"
    )

    @model_validator(mode="after")
    def validate_hub_config(self) -> "HubConfig":
        """Validate that hub_model_id is not None when push_to_hub is True."""
        if self.push_to_hub and not self.hub_model_id:
            raise ValueError("hub_model_id must be specified when push_to_hub is True")
        return self


class WandbConfig(ConfigBaseModel):
    """Configuration for Weights & Biases logging"""

    enabled: bool = Field(
        default=False,
        description="Whether to enable W&B logging",
    )

    project: str = Field(
        default="ltxv-trainer",
        description="W&B project name",
    )

    entity: str | None = Field(
        default=None,
        description="W&B username or team",
    )

    tags: list[str] = Field(
        default_factory=list,
        description="Tags to add to the W&B run",
    )

    log_validation_videos: bool = Field(
        default=True,
        description="Whether to log validation videos to W&B",
    )


class FlowMatchingConfig(ConfigBaseModel):
    """Configuration for flow matching training"""

    timestep_sampling_mode: Literal["uniform", "shifted_logit_normal", "fixed_logit_normal"] = Field(
        default="shifted_logit_normal",
        description="Mode to use for timestep sampling. 'fixed_logit_normal' = sigmoid(N(mean, std)) with a "
        "FIXED mean per branch (params: mean, lidar_mean, std), independent of the token count — required "
        "by the Wan backbone, whose 5k-20k-token sequences would push the LTX shift formula to t~1.",
    )

    timestep_sampling_params: dict = Field(
        default_factory=dict,
        description="Parameters for timestep sampling",
    )


class LtxvTrainerConfig(ConfigBaseModel):
    """Unified configuration for LTXV training"""

    # Sub-configurations
    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoraConfig | None = Field(default=None)
    conditioning: ConditioningConfig = Field(default_factory=ConditioningConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    acceleration: AccelerationConfig = Field(default_factory=AccelerationConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    checkpoints: CheckpointsConfig = Field(default_factory=CheckpointsConfig)
    hub: HubConfig = Field(default_factory=HubConfig)
    flow_matching: FlowMatchingConfig = Field(default_factory=FlowMatchingConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    # General configuration
    seed: int = Field(
        default=42,
        description="Random seed for reproducibility",
    )

    output_dir: str = Field(
        default="outputs",
        description="Directory to save model outputs",
    )

    # noinspection PyNestedDecorators
    @model_validator(mode="before")
    @classmethod
    def read_previous_release(cls, value):
        """Read inactive defaults serialized in older JoLI release recipes."""
        if not isinstance(value, dict):
            return value
        data = dict(value)
        old_defaults = {
            "model": {"joint_raxel_generation": False, "single_branch_rgb_lidar": False,
                      "single_branch_modality_gate": True, "ucpe_self_attn": False,
                      "ucpe_attn_compress": 8, "ucpe_geom_dim": None, "ucpe_qk_norm": False},
            "conditioning": {"joint_raxel_latents_dir": "raxel_latents_s50"},
        }
        for section, defaults in old_defaults.items():
            if isinstance(data.get(section), dict):
                values = dict(data[section])
                for name, default in defaults.items():
                    if name in values and values[name] == default:
                        del values[name]
                data[section] = values
        return data

    @field_validator("output_dir")
    @classmethod
    def expand_output_path(cls, v: str) -> str:
        """Expand user home directory in output path."""
        return str(Path(v).expanduser().resolve())

    @model_validator(mode="after")
    def validate_wan_backbone(self) -> "LtxvTrainerConfig":
        """The Wan backbone supports exactly the ..._vae_v2_cfg_cadrop feature set (wan_dual_branch_patch)."""
        if self.model.backbone == "ltx":
            return self
        m, c = self.model, self.conditioning
        errs = []
        if m.training_mode != "lora":
            errs.append("training_mode must be 'lora'")
        if not (m.dual_branch_rgb_lidar and c.mode == "joint_rgb_lidar"):
            errs.append("needs model.dual_branch_rgb_lidar=true and conditioning.mode='joint_rgb_lidar'")
        for flag in ("multi_cam_rgb", "multi_cam_lidar", "dual_branch_cross_attn_rope",
                     "dual_branch_cross_attn_ray_rope", "dual_branch_drop_rgb_cross_attn", "dual_branch_qk_norm",
                     "dual_branch_cross_attn_gate"):
            if getattr(m, flag, False):
                errs.append(f"model.{flag} is LTX-only")
        for flag in ("dual_inject_rabeam", "lidar_noise", "cfg_uncond_drop_text"):
            if getattr(c, flag, False):
                errs.append(f"conditioning.{flag} is not supported with the Wan backbone")
        if getattr(c, "lidar_branch_drop_p", 0.0) or getattr(c, "rgb_drop_p", 0.0):
            errs.append("conditioning.lidar_branch_drop_p and rgb_drop_p must be 0 (not implemented for Wan)")
        if c.modality_drop_mode != "cross_attn_identity":
            errs.append("conditioning.modality_drop_mode must be 'cross_attn_identity' (no null tokens in the Wan patch)")
        if c.dual_inject_raxel and m.raxel_dim != 64:
            errs.append(f"model.raxel_dim must be 64 (packed 2x2 tokens of the 16-channel Wan VAE), got {m.raxel_dim}")
        if self.flow_matching.timestep_sampling_mode != "fixed_logit_normal":
            errs.append("flow_matching.timestep_sampling_mode must be 'fixed_logit_normal' (the LTX shift "
                        "formula collapses t to ~1 at Wan's token counts)")
        if self.acceleration.compile_with_inductor:
            errs.append("acceleration.compile_with_inductor is not supported with the Wan backbone")
        if self.lora is not None and any(t in ("ff.net.2", "ff.net.0.proj") for t in self.lora.target_modules):
            errs.append("lora.target_modules: Wan's FFN is 'ffn.net.*' — 'ff.net.*' (LTX) would match nothing")
        if errs:
            raise ValueError("model.backbone='wan2.1_t2v_1.3b': " + "; ".join(errs))
        return self

    @model_validator(mode="after")
    def validate_conditioning_compatibility(self) -> "LtxvTrainerConfig":
        """Validate that conditioning and validation configurations are compatible."""

        # Check that reference videos are provided when using reference_video conditioning
        if self.conditioning.mode == "reference_video" and self.validation.reference_videos is None:
            raise ValueError(
                "reference_videos must be provided in validation config when conditioning.mode is 'reference_video'"
            )

        # Check that LoRA config is provided when training mode is lora
        if self.model.training_mode == "lora" and self.lora is None:
            raise ValueError("LoRA configuration must be provided when training_mode is 'lora'")

        # Check that LoRA config is provided when using reference_video conditioning with LoRA training mode
        if self.conditioning.mode == "reference_video" and self.model.training_mode != "lora":
            raise ValueError("Training mode must be 'lora' when using reference_video conditioning")

        if self.data.class_balanced_sampling and not self.data.class_labels_json:
            raise ValueError(
                "data.class_labels_json must be set when data.class_balanced_sampling is True"
            )

        # Multi-camera ring: the model flag and the dataset flag must agree (one without the other
        # is a silent no-op or a shape crash), num_cameras must match the pinned camera list, and the
        # inter-camera RRE needs the per-token ray geometry.
        any_ring = self.model.multi_cam_rgb or self.model.multi_cam_lidar
        if any_ring != self.data.multi_cam:
            raise ValueError(
                "model.multi_cam_rgb / model.multi_cam_lidar and data.multi_cam must be set together: "
                "data.multi_cam exactly when a branch carries the camera ring (got "
                f"multi_cam_rgb={self.model.multi_cam_rgb}, multi_cam_lidar={self.model.multi_cam_lidar}, "
                f"multi_cam={self.data.multi_cam}): the model flags build the inter-camera attention, "
                "the data flag makes the dataset stack the views."
            )
        if self.model.multi_cam_lidar:
            if self.model.num_cameras_lidar != len(self.data.cameras):
                raise ValueError(
                    f"model.num_cameras_lidar={self.model.num_cameras_lidar} != len(data.cameras)="
                    f"{len(self.data.cameras)} ({self.data.cameras})."
                )
            if not self.conditioning.ray_geom_lidar_dir:
                raise ValueError(
                    "multi_cam_lidar requires conditioning.ray_geom_lidar_dir (the per-camera rays of the "
                    "2nd branch, i.e. ray_geom_rgb for depth on the camera grid): the inter-camera RRE is "
                    "the ONLY positional encoding that tells the views apart."
                )
            if not self.model.multi_cam_rgb and self.data.cameras[0] != "front":
                # The single-view RGB branch reads data.cameras[0] (MultiCamPrecomputedDataset's
                # front-only sources + the strategy's rays[:, 0]). Any other first camera would train
                # the RGB branch on a side view without a word.
                raise ValueError(
                    f"multi_cam_lidar with a single-view RGB branch needs data.cameras[0] == 'front' "
                    f"(the RGB branch is data.cameras[0]); got {self.data.cameras}."
                )
            if self.model.lidar_other_views_downsample > 1 and (
                self.conditioning.ray_geom_lidar_dir == self.conditioning.ray_geom_rgb_dir
            ):
                raise ValueError(
                    "model.lidar_other_views_downsample > 1 needs conditioning.ray_geom_lidar_dir != "
                    "ray_geom_rgb_dir: the 2nd branch reads mixed-resolution per-view rays (e.g. "
                    "ray_geom_rgb_mixres) while the RGB branch keeps the front's full-resolution rays."
                )
        if self.model.multi_cam_rgb:
            if self.model.num_cameras != len(self.data.cameras):
                raise ValueError(
                    f"model.num_cameras={self.model.num_cameras} != len(data.cameras)="
                    f"{len(self.data.cameras)} ({self.data.cameras})."
                )
            if not self.conditioning.ray_geom_rgb_dir:
                raise ValueError(
                    "multi_cam_rgb requires conditioning.ray_geom_rgb_dir: the inter-camera "
                    "self-attention's RRE is the ONLY positional encoding that tells the views "
                    "apart (LTX's native 3D RoPE gives two cameras' tokens at the same (f,h,w) the "
                    "identical encoding)."
                )

        # Joint RGB+raxel generation: the model flag and the conditioning mode must agree,
        # the patch is mutually exclusive with the other forward-replacing patches, and
        # in-trainer t2v validation (LTXConditionPipeline) cannot run the 256-channel model.
        if not self.model.dual_branch_rgb_lidar:
            raise ValueError("JoLI requires the dual-branch RGB and LiDAR architecture.")

        if self.model.dual_branch_rgb_lidar:
            if self.validation.interval is not None:
                raise ValueError(
                    "In-trainer t2v validation cannot run the dual-branch model; set validation.interval: null "
                    "when dual_branch_rgb_lidar is True (use scripts/generate_val_dual.py instead)."
                )
            if self.conditioning.dual_inject_rabeam and not self.conditioning.dual_rabeam_latents_dir:
                raise ValueError(
                    "conditioning.dual_inject_rabeam=true requires conditioning.dual_rabeam_latents_dir "
                    "(directory of precomputed rabeam latents; see scripts/precompute_rabeam_latents.py)."
                )
        elif self.conditioning.dual_inject_rabeam:
            raise ValueError(
                "conditioning.dual_inject_rabeam is only valid with the dual-branch model "
                "(model.dual_branch_rgb_lidar=true / conditioning.mode='joint_rgb_lidar')."
            )

        if self.conditioning.lidar_noise and not self.model.dual_branch_rgb_lidar:
            raise ValueError(
                "conditioning.lidar_noise is only valid with the dual-branch model "
                "(model.dual_branch_rgb_lidar=true / conditioning.mode='joint_rgb_lidar')."
            )

        if self.conditioning.modality_drop_mode != "null_token":
            if not (self.model.dual_branch_rgb_lidar):
                raise ValueError(
                    "conditioning.modality_drop_mode='cross_attn_identity' gates the inter-modal "
                    "cross-attn, so it needs a joint RGB+LiDAR model (model.dual_branch_rgb_lidar or "
                    "conditioning.mode='joint_rgb_lidar')."
                )
            if self.model.dual_branch_drop_rgb_cross_attn:
                raise ValueError(
                    "conditioning.modality_drop_mode='cross_attn_identity' is incompatible with "
                    "model.dual_branch_drop_rgb_cross_attn (the RGB-branch cross-attn is already "
                    "the identity at every step AND frozen — a per-sample lidar_drop on top of it "
                    "would be a no-op)."
                )

        # The joint CFG-uncond drop needs the identity-cross-attn semantics; requiring it here also
        # inherits that mode's own checks above (joint RGB+LiDAR model, dual or single branch;
        # incompatible with model.dual_branch_drop_rgb_cross_attn).
        if self.conditioning.cfg_uncond_p > 0 and self.conditioning.modality_drop_mode != "cross_attn_identity":
            raise ValueError(
                "conditioning.cfg_uncond_p > 0 requires conditioning.modality_drop_mode="
                "'cross_attn_identity': the joint uncond drops the RGB branch's cross-attn towards "
                "LiDAR, whereas the legacy 'null_token' mode would destroy the LiDAR latent and drop "
                "the sample from the LiDAR loss — that is not an unconditional pass."
            )

        # 'trapezoid' needs its plateau/decay boundary, and the boundary must sit inside the
        # schedule horizon (lr_schedule_steps if set, else steps) and after the warmup.
        if self.optimization.scheduler_type == "trapezoid":
            params = self.optimization.scheduler_params or {}
            if "decay_start_step" not in params:
                raise ValueError(
                    "optimization.scheduler_type='trapezoid' requires "
                    "optimization.scheduler_params.decay_start_step (absolute global optimizer step "
                    "at which the constant plateau gives way to the linear decay)."
                )
            decay_start = int(params["decay_start_step"])
            horizon = self.optimization.lr_schedule_steps or self.optimization.steps
            warmup = self.optimization.lr_warmup_steps
            if not warmup <= decay_start <= horizon:
                raise ValueError(
                    f"optimization.scheduler_params.decay_start_step ({decay_start}) must satisfy "
                    f"lr_warmup_steps ({warmup}) <= decay_start_step <= LR horizon ({horizon})."
                )

        # Weight EMA: the EMA save only fires at steps that ALSO write an ordinary checkpoint
        # (that is where the collective gather is called from), so a step outside checkpoints.steps
        # would be a silent no-op — reject it instead.
        if self.optimization.ema_enabled and self.optimization.ema_checkpoint_steps is not None:
            ema_steps = set(self.optimization.ema_checkpoint_steps)
            if self.checkpoints.steps is not None:
                extra = sorted(ema_steps - set(self.checkpoints.steps))
                if extra:
                    raise ValueError(
                        f"optimization.ema_checkpoint_steps {extra} are not in checkpoints.steps: "
                        "the EMA weights are written alongside the ordinary checkpoint, so those "
                        "steps would never fire. Use a subset of checkpoints.steps."
                    )
            elif self.checkpoints.interval:
                bad = sorted(s for s in ema_steps if s % self.checkpoints.interval)
                if bad:
                    raise ValueError(
                        f"optimization.ema_checkpoint_steps {bad} are not multiples of "
                        f"checkpoints.interval ({self.checkpoints.interval}) — they would never fire."
                    )

        if self.conditioning.lidar_branch_drop_p > 0 and not (
            self.model.dual_branch_rgb_lidar
        ):
            raise ValueError(
                "conditioning.lidar_branch_drop_p > 0 is only valid with a joint RGB+LiDAR model "
                "(model.dual_branch_rgb_lidar or model.single_branch_rgb_lidar / "
                "conditioning.mode='joint_rgb_lidar')."
            )


        # UCPE parallel self-attn branch (single-branch RGB): replaces transformer.forward, so it is
        # mutually exclusive with the other forward-replacing patches; it MAY compose with
        # raxel_conditioning(mode='ada') and i2v. In-trainer t2v validation can't supply rays_rgb.


        return self
