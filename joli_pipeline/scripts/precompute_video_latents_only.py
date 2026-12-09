"""
Compute ONLY the video latents of a dataset JSON — no text encoder.

`LTX-Video-Trainer/scripts/preprocess_dataset.py` always runs both stages:
`compute_captions_embeddings` (T5) then `compute_video_latents` (VAE), with no
way to skip the first. For the rear cameras of `nuscenes_clips_aug` the captions
are INHERITED verbatim from CAM_FRONT, so their T5 embeddings are already on
disk and bit-identical — loading T5 to recompute ~18.6k of them would burn GPU
time and ~38 GB of duplicated `.pt` for nothing (a conditions file is 2050 KB,
three times a latents file).

So: this script calls `compute_video_latents` alone, with exactly the arguments
`preprocess_dataset.py` passes it, and `link_conditions_from_front.py` supplies
the `conditions/` side by symlink.

Runs in the LTX trainer venv (needs diffusers + decord + the trainer package).

Usage:
    python precompute_video_latents_only.py <chunk.json> \
        --output_dir <split>/.precomputed \
        --resolution_buckets 768x448x57 --batch_size 8
"""

import argparse
import sys
from pathlib import Path

DEFAULT_TRAINER_ROOT = Path(__file__).resolve().parents[2] / "LTX-Video-Trainer"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset_path", type=str,
                   help="Dataset JSON (caption + media_path), as preprocess_dataset.py takes.")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="The .precomputed root; latents land in <output_dir>/latents/.")
    p.add_argument("--resolution_buckets", type=str, default="768x448x57")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--video_column", type=str, default="media_path")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--vae_tiling", action="store_true")
    p.add_argument("--model_source", type=str, default="LTXV_2B_0.9.6_DEV",
                   help="PINNED, do not change without reading implementations.md "
                        "('Base LTX model & latent space — one version everywhere'). "
                        "preprocess_dataset.py defaults to LtxvModelVersion.latest(), which is "
                        "now LTXV_13B_097_DEV — same VAE today, but a moving target.")
    p.add_argument("--trainer_root", type=Path, default=DEFAULT_TRAINER_ROOT)
    args = p.parse_args()

    trainer_root = args.trainer_root.expanduser()
    assert trainer_root.exists(), f"trainer root not found: {trainer_root}"
    sys.path.insert(0, str(trainer_root))

    from ltxv_trainer.model_loader import LtxvModelVersion  # noqa: E402
    from scripts.process_videos import compute_video_latents, parse_resolution_buckets  # noqa: E402

    model_source = args.model_source

    # Latent-space guard. Only these versions share the Lightricks/LTX-Video-0.9.5 VAE
    # (load_vae special-cases them); anything else silently produces latents in a
    # DIFFERENT space from every other precompute in this project. Mirrors the VAE-id
    # assert the lidar-range latents already carry.
    SHARED_095_VAE = {
        LtxvModelVersion.LTXV_2B_095,
        LtxvModelVersion.LTXV_2B_096_DEV,
        LtxvModelVersion.LTXV_2B_096_DISTILLED,
        LtxvModelVersion.LTXV_13B_097_DEV,
        LtxvModelVersion.LTXV_13B_097_DISTILLED,
    }
    try:
        version = LtxvModelVersion(model_source)
    except ValueError:
        version = None
    assert version in SHARED_095_VAE, (
        f"--model_source {model_source!r} does not resolve to a version known to share the "
        f"Lightricks/LTX-Video-0.9.5 VAE -> the latents would land in a different latent "
        f"space than latents/, raxel_latents/ and the LiDAR latents. "
        f"Allowed: {sorted(v.value for v in SHARED_095_VAE)}"
    )

    latents_dir = args.output_dir / "latents"
    latents_dir.mkdir(parents=True, exist_ok=True)

    print(f"[latents-only] {args.dataset_path}")
    print(f"  model_source : {model_source}")
    print(f"  buckets      : {args.resolution_buckets}")
    print(f"  -> {latents_dir}   (NO text encoder loaded)")

    compute_video_latents(
        dataset_file=args.dataset_path,
        video_column=args.video_column,
        resolution_buckets=parse_resolution_buckets(args.resolution_buckets),
        output_dir=str(latents_dir),
        model_source=model_source,
        batch_size=args.batch_size,
        device=args.device,
        vae_tiling=args.vae_tiling,
    )


if __name__ == "__main__":
    main()
