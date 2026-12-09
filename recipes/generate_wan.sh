#!/usr/bin/env bash
set -euo pipefail
if (( $# < 6 )); then
    echo "Usage: bash recipes/generate_wan.sh VAL_DIR LORA DUAL_MODULES LIDAR_VAE OUTPUT WAN_BASE [generator options]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
val=$1
lora=$2
dual=$3
vae=$4
out=$5
base=$6
shift 6
exec python "$root/joli_pipeline/scripts/generate_val_dual_wan.py" \
    --precomputed "$val/.precomputed" --lora_path "$lora" --dual_modules_path "$dual" \
    --lidar_vae_dir "$vae" --out_dir "$out" --wan_ckpt "$base" \
    --cfg_no_first_frame --guidance_scale 1.5 "$@"
