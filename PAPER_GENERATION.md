# Generate the paper results

Run from the repository root in Bash. Start with the [prepared caches](REPRODUCTION.md#generate).
Each output directory below holds one run. Use the matching LoRA, dual-branch weights and LiDAR VAE for each model.

| Dataset | Population | Recipe |
| --- | ---: | --- |
| nuScenes front camera | 1,348 clips | [Full validation](#nuscenes-front-camera) |
| nuScenes VISTA | 5,369 starts | [Short-horizon RGB](#nuscenes-vista) |
| Waymo | 400 clips | [RGB and trajectory](#waymo-and-opendv) |
| OpenDV | 5,000 clips | [RGB](#waymo-and-opendv) |
| nuScenes turns | 100 starts × 5 commands | [Counterfactual trajectories](#counterfactual-trajectories) |
| Waymo turns | 100 starts × 5 commands | [Counterfactual trajectories](#counterfactual-trajectories) |
| nuScenes Ring150 | 150 starts × 6 views | [Multi-camera RGB](#nuscenes-ring150) |
| nuScenes LiDAR | 1,000 starts per selection | [Scan distribution and temporal consistency](#nuscenes-lidar) |
| nuScenes LiDAR forecast | 5,000 starts per horizon | [Future scans](#nuscenes-lidar) |

The RGB recipes use 50 steps, guidance 1.5 and seed 42. For exact clip IDs, see the [frozen manifests](PROTOCOLS.md#published-guidance-and-clip-ids).

## nuScenes front camera

Set `CLIPS` to the prepared nuScenes root. Set the weight variables for the command you run.

```bash
# JoLI-LTX
bash recipes/generate_ltx.sh "$CLIPS/val" "$LORA" "$DUAL" "$LIDAR_VAE" outputs/ltx

# JoLI-Wan, step 30000
bash recipes/generate_wan.sh "$CLIPS/val" "$LORA" "$DUAL" "$LIDAR_VAE" outputs/wan "$WAN_BASE"

# JoLI-PAI, step 156000
bash recipes/generate_ltx.sh "$CLIPS/val" "$LORA" "$DUAL" "$LIDAR_VAE" outputs/pai \
    --sensor_geometry nuscenes --ray_geom_lidar_dir "$PAI_LIDAR_RAYS"
```

Generate all 57 frames. Reuse the paired RGB and LiDAR outputs for depth consistency.
Curvature and turn breakdowns use subsets of these outputs.
For seed sensitivity, repeat with `--seed 43` and `--seed 44`. Use a separate output directory for each seed.

## nuScenes VISTA

Prepare the [5,369 VISTA starts](PROTOCOLS.md#build-the-evaluation-populations) and their Wan caches.
Use JoLI-Wan step 30000 for the reported FVD of 59.24.

```bash
bash recipes/generate_wan.sh "$VISTA_CLIPS/val" "$LORA" "$DUAL" "$LIDAR_VAE" \
    outputs/vista5369-wan "$WAN_BASE" --no_lidar_output --no_psnr_ssim
```

Generate 57 frames. Score the first 25 against the matched VISTA references.

## Waymo and OpenDV

Use JoLI-PAI step 156000. Build the [Waymo and OpenDV populations](PROTOCOLS.md#build-the-evaluation-populations) first.
Use native Waymo camera calibration. For OpenDV, use the validation directory prepared with native MapAnything poses.
Set `WAYMO_GRID` and `OPENDV_GRID` to the corresponding LiDAR latent grid directories.
Each dataset needs its own camera rays, 128-beam LiDAR rays, raxels and text cache.

```bash
bash recipes/generate_ltx.sh "$WAYMO_CLIPS/val" "$LORA" "$DUAL" "$LIDAR_VAE" outputs/waymo400 \
    --sensor_geometry native --lidar_latents_dir "$WAYMO_GRID" --no_lidar_output --no_psnr_ssim

bash recipes/generate_ltx.sh "$OPENDV_GEOM_VAL" "$LORA" "$DUAL" "$LIDAR_VAE" outputs/opendv5000 \
    --sensor_geometry opendv --lidar_latents_dir "$OPENDV_GRID" --no_lidar_output --no_psnr_ssim
```

Score the same videos at 25 and 57 frames. Use the 57-frame Waymo outputs for trajectory ADE.
For the LiDAR-off comparison, add `--rgb_only` and use a separate output directory.

## Counterfactual trajectories

Each dataset has its own 100 turning starts. Generate five commands per start.
Set `WORK` to a working directory. The recipe keeps each dataset and model in its own folder.

```bash
# nuScenes: LTX, PAI or Wan. Set MODEL and the matching weights for each run.
args=(--dataset nuscenes --model "$MODEL" --work "$WORK")
wan=()
if [[ $MODEL == wan ]]; then wan=(--wan-base "$WAN_BASE"); fi
python recipes/turning100.py prepare "${args[@]}" --source-val "$CLIPS/val" "${wan[@]}"
python recipes/turning100.py generate "${args[@]}" --lora "$LORA" --dual "$DUAL" "${wan[@]}"

# Waymo: PAI. Supply the six private turning manifests in joli_pipeline/data/turning100/waymo/
# and build the PhysicalAI ring table (REPRODUCTION.md). Then extract from your validation TFRecords.
args=(--dataset waymo --model pai --work "$WORK")
python recipes/turning100.py waymo-sources "${args[@]}" --records "$WAYMO_RECORDS"
source_val="$WORK/waymo/pai/sources/val"
python LTX-Video-Trainer/scripts/preprocess_dataset.py "$source_val/dataset.json" \
    --resolution-buckets 768x448x57 --model-source LTXV_2B_0.9.6_DEV
python recipes/turning100.py prepare "${args[@]}" --source-val "$source_val"
python recipes/turning100.py generate "${args[@]}" --lora "$LORA" --dual "$DUAL"
```

## nuScenes Ring150

Use JoLI-MV step 10000 and the six-camera cache. The manifest selects one start per scene.

```bash
bash recipes/generate_ltx.sh "$RING_CLIPS/val" "$LORA" "$DUAL" "$LIDAR_VAE" outputs/ring150 \
    --num_cameras 6 --rgb_inter_cam_time_radius 1 --stems_file joli_pipeline/data/ring150.txt
```

## nuScenes LiDAR

Prepare [keyframe-aligned caches](PROTOCOLS.md#lidar-and-rgblidar-consistency) for the chosen manifest.
Set `VAL` to that validation directory. Use a six-camera cache for MV.
Set `MODEL` to `ltx`, `wan` or `mv` and select the matching weights.

| Run | Manifest under `joli_pipeline/data/` | Frames |
| --- | --- | --- |
| Scan distribution and horizon curves | `lidar1000/mmd_selection.json` | 57 |
| Temporal consistency | `lidar1000/temporal_selection.json` | 57 |
| Forecast at 2.5 s, LTX or Wan | `lidar5000/selection_h25.json` | 33 or 37 |
| Forecast at 0.5 s, MV | `lidar5000/selection_h05.json` | 9 |

Set `MANIFEST` to the full path of one row. Set `OUTPUT` to a new directory for that model and selection.

```bash
extra=()
if [[ $MODEL == wan ]]; then extra=(--wan-base "$WAN_BASE"); fi
python joli_pipeline/scripts/generate_lidar_benchmark.py --model "$MODEL" --manifest "$MANIFEST" \
    --val "$VAL" --lora "$LORA" --dual "$DUAL" --vae "$LIDAR_VAE" --output "$OUTPUT" "${extra[@]}"
```

For MV with an observed initial scan, add `--lidar0 "$LIDAR0"`. Use the encoded first scans for that selection.
See the [evaluation protocols](PROTOCOLS.md) for scoring.
