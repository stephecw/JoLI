#!/usr/bin/env bash
set -euo pipefail
if (( $# < 4 || $# > 6 )); then
    echo "Usage: bash recipes/score_rgb.sh GENERATED MATCHED_REAL METRIC_WEIGHTS RESULTS_DIR [PROTOCOL [FRAMES]]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
scripts="$root/joli_pipeline/scripts"
protocol=${5:-nuscenes}
frames=${6:-57}
case "$protocol" in
    nuscenes) classes=clip_classes ;;
    vista5369) classes=vista_h25_clip_classes; frames=${6:-25} ;;
    waymo400) classes=waymo_orbis400_clip_classes ;;
    opendv5000) classes=opendv_mad5k_clip_classes ;;
    *) echo "Unknown protocol: $protocol" >&2; exit 2 ;;
esac
case "$frames" in 25|57) ;; *) echo "Use a 25- or 57-frame horizon" >&2; exit 2 ;; esac
if [[ $protocol == vista5369 && $frames != 25 ]]; then
    echo "VISTA starts use a 25-frame reference" >&2
    exit 2
fi
mkdir -p "$4/$protocol-$frames/cache"
common=(--fake-mp4-dir "$1" --real-mp4-dir "$2" --clip-classes-json "$root/joli_pipeline/data/$classes.json"
        --split val --max-frames "$frames" --output-txt "$4/$protocol-$frames/results.txt" --cache-dir "$4/$protocol-$frames/cache")
python "$scripts/compute_fid_kid.py" "${common[@]}" --resolution 256 448 --interp bicubic --pre-crop 448 768 --ckpt-path "$3/inception-2015-12-05.pt"
python "$scripts/compute_fvd_kvd.py" "${common[@]}" --sequence-length "$frames" --resolution 224 --interp bicubic --batch-size 32 --pre-crop 448 768 --ckpt-path "$3/i3d_torchscript.pt"
python "$scripts/compute_cd_fvd.py" "${common[@]}" --ckpt-path "$3/vit_g_hybrid_pt_1200e_ssv2_ft.pth"
python "$scripts/compute_fdd.py" "${common[@]}" --half-precision
