#!/usr/bin/env bash
set -euo pipefail
if (( $# < 5 )); then
    echo "Usage: bash recipes/generate_ltx.sh VAL_DIR LORA DUAL_MODULES LIDAR_VAE OUTPUT [generator options]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
val=$1
pre="$val/.precomputed"
lora=$2
dual=$3
vae=$4
out=$5
shift 5
exec python "$root/joli_pipeline/scripts/generate_val_dual.py" --mode joint \
    --lora_path "$lora" --dual_modules_path "$dual" --lidar_vae_dir "$vae" \
    --dataset_json "$val/dataset.json" --conditions_dir "$pre/conditions" --latents_dir "$pre/latents" \
    --lidar_latents_dir "$pre/lidar_range_latents_vae_v2" --raxel_latents_dir "$pre/raxel_latents_s50" \
    --ray_geom_rgb_dir "$pre/ray_geom_rgb" --ray_geom_lidar_dir "$pre/ray_geom_lidar" \
    --cfg_no_first_frame --sensor_geometry native --guidance_scale 1.5 \
    --num_inference_steps 50 --fps_out 12 --output_dir "$out" "$@"
