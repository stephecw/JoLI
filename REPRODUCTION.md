# JoLI reproduction guide

| Model | Training recipe | Generation |
| --- | --- | --- |
| JoLI-LTX | `configs/ltx.yaml`, nuScenes, 30,000 updates | `recipes/generate_ltx.sh` |
| JoLI-MV | `configs/mv.yaml`, initialized from JoLI-LTX step 30,000, then 10,000 updates | Same generator with six views and temporal attention radius 1 |
| JoLI-Wan | `configs/wan-low.yaml` through step 25,000, then `configs/wan-high.yaml` through 30,000 | `recipes/generate_wan.sh` |
| JoLI-PAI | `configs/pai-150k.yaml` and `configs/pai-cooldown.yaml`, PhysicalAI and NCore | LTX generator with the mixed-domain LiDAR VAE and the geometry of the target dataset |

## Install

Use Python 3.10, FFmpeg on the executable path and a CUDA-enabled PyTorch build for generation and training. Run the following from the repository root. Distributed training with the supplied recipes also uses DeepSpeed.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python recipes/prepare_trainer.py
python -m pip install -r requirements.txt
python -m pip install deepspeed==0.16.2
```

For raw nuScenes extraction, install the nuScenes devkit, OpenCV, tqdm and PyTorch in the extraction environment (`python -m pip install nuscenes-devkit opencv-python tqdm torch`). The NCore reader uses NVIDIA's `nvidia-ncore` SDK. These preprocessing environments may be separate from the trainer. The following CPU checks use small, randomly initialized networks.

```bash
python joli_pipeline/scripts/generate_val_dual.py --self_check
python joli_pipeline/scripts/generate_val_dual_wan.py --self_check
```

## Model weights

The [JoLI model repository](https://huggingface.co/stephecw/JoLI) contains the LoRA weights, dual-branch modules and fine-tuned LiDAR VAEs used in the paper. The repository is currently private. Sign in with a Hugging Face account that has read access:

```bash
hf auth login
```

Choose one row and set `MODEL`, `STEP` and `VAE` to the values shown.

| Variant | `MODEL` | `STEP` | `VAE` |
| --- | --- | ---: | --- |
| JoLI-LTX | `ltx` | 30000 | `ltx-mv` |
| JoLI-PAI | `pai` | 156000 | `pai` |
| JoLI-Wan | `wan` | 30000 | `wan` |
| JoLI-MV | `mv` | 10000 | `ltx-mv` |

For example, to download JoLI-LTX and set the paths used in the generation recipes:

```bash
MODEL=ltx
STEP=30000
VAE=ltx-mv
WEIGHTS="$PWD/checkpoints/JoLI"
hf download stephecw/JoLI --revision 6f6a8ea7a751b632f68c19ff76420745a936ef42 \
    --include "$MODEL/*" "vae/$VAE/*" --local-dir "$WEIGHTS"
export LORA="$WEIGHTS/$MODEL/lora_weights_step_${STEP}.safetensors"
export DUAL="$WEIGHTS/$MODEL/dual_branch_modules_step_${STEP}.safetensors"
export LIDAR_VAE="$WEIGHTS/vae/$VAE"
```

Keep the VAE configuration, weights and circular-padding marker together. Wan uses the original Wan2.1-T2V-1.3B checkpoint layout. The LTX model loader resolves the pretrained LTX components by version.

## Prepare nuScenes and train

Set `RAW` to the nuScenes v1.0-trainval root, including the camera and LiDAR sweeps. Set `CLIPS` to an absolute output directory and `LIDAR_VAE` to the fine-tuned LiDAR VAE directory. The extraction step writes 57-frame windows at 12 Hz and calibration and pose records keyed by clip. Training and validation both use only frame zero and the [final caption prompt](joli_pipeline/data/nuscenes_frame0_caption_instruction.txt) (protocol ID `d7afecf02131`). Its fixed opening sentence includes “at a moderate speed” for every scene. The supplied 1,348 validation captions already include this wording.

```bash
S=joli_pipeline/scripts
python "$S/extract_nuscenes_clips.py" --dataroot "$RAW" --output_dir "$CLIPS"
for sensor in cameras lidar traj; do
    python "$S/extract_nuscenes_${sensor}.py" --dataroot "$RAW" --clips_dir "$CLIPS" --output_dir "$CLIPS"
done
cp joli_pipeline/data/nuscenes_val_captions.json "$CLIPS/val/dataset.json"
python LTX-Video-Trainer/scripts/caption_videos.py "$CLIPS/train" --output "$CLIPS/train/dataset.json" \
    --captioner-type qwen_25_vl --first-frame-only --extensions mp4 --override \
    --instruction "$(cat joli_pipeline/data/nuscenes_frame0_caption_instruction.txt)"
python "$S/precompute_ray_geom.py" --clips_dir "$CLIPS" \
    --ring_lut joli_pipeline/src/nuscenes_lidar_ring_lut_legacy.npz
for split in train val; do
    dir="$CLIPS/$split"
    pre="$dir/.precomputed"
    python LTX-Video-Trainer/scripts/preprocess_dataset.py "$dir/dataset.json" \
        --resolution-buckets 768x448x57 --model-source LTXV_2B_0.9.6_DEV
    python "$S/precompute_raxel_latents.py" --raxel_scale 50 \
        --json_path "$dir/nuscenes_clips_${split}_cam.json" --out_dir "$pre/raxel_latents_s50"
    python "$S/precompute_lidar_range_latents.py" --dataroot "$RAW" --vae_dir "$LIDAR_VAE" \
        --json_path "$dir/nuscenes_clips_${split}_lidar.json" --out_dir "$pre/lidar_range_latents_vae_v2"
done
```

If training the nuScenes LiDAR VAE from scratch, run this stage after extracting the LiDAR manifests and before precomputing LiDAR latents. Use absolute paths for `RAW`, `CLIPS` and `VAE_RUNS`.

```bash
for split in train val; do
    python joli_pipeline/scripts/precompute_lidar_range_images.py --dataroot "$RAW" \
        --json_path "$CLIPS/$split/nuscenes_clips_${split}_lidar.json" \
        --out_dir "$CLIPS/$split/.precomputed/lidar_range_images"
done
(
    cd joli_pipeline
    accelerate launch --multi_gpu --num_processes 8 -m train_lidar_vae.train \
        --config train_lidar_vae/config/karolina_v2.yaml --output_root "$VAE_RUNS" \
        --train_lidar_json "$CLIPS/train/nuscenes_clips_train_lidar.json" \
        --val_lidar_json "$CLIPS/val/nuscenes_clips_val_lidar.json" --dataroot "$RAW"
)
```

Set `LIDAR_VAE` to the final checkpoint's `vae/` directory. The LTX nuScenes VAE trains for 9,000 steps with batch 2 per GPU and two accumulation steps. The Wan nuScenes VAE uses `karolina_wan.yaml`, `--wan_ckpt "$WAN_BASE"`, 17-frame windows and 9,000 steps. The PAI VAE uses `karolina_v2_mix.yaml`, the mixed-domain training manifest and 15,000 steps. Both use batch 1 per GPU and four accumulation steps. Each recipe therefore accumulates 32 examples per update.

JoLI-LTX uses the original nuScenes beam elevations for the LiDAR rays supplied to its transformer. The ray command above reproduces that training cache. Range-image decoding and point-cloud evaluation use the corrected calibration bundled with the pipeline.

For an existing training cache, rerun the train captioning command above with `--override`. Then rebuild its T5 conditions from the new manifest:

```bash
python LTX-Video-Trainer/scripts/process_captions.py "$CLIPS/train/dataset.json" \
    --output-dir "$CLIPS/train/.precomputed/conditions"
```

Both splits need text embeddings in `conditions/` encoded from their first-frame captions. For a numerical comparison across checkouts, use the same precomputed tensors, checkpoints, seed and sampler settings in both generators.

### Train the four models

Use eight GPUs. Set `data.preprocessed_data_root` and `output_dir` in each YAML. Point `model.load_checkpoint` to the previous stage when continuing a run.

**JoLI-LTX** trains for 30,000 updates on nuScenes.

```bash
python LTX-Video-Trainer/scripts/train_distributed.py configs/ltx.yaml --num_processes 8
```

**JoLI-MV** starts from LTX step 30,000. Train for 10,000 more updates with the six-camera cache.

```bash
python LTX-Video-Trainer/scripts/train_distributed.py configs/mv.yaml --num_processes 8
```

**JoLI-Wan** uses Wan2.1-T2V-1.3B. Set `model.wan_ckpt_dir` in both YAMLs. Train at 384 × 224 through step 25,000, then at 768 × 448 through step 30,000.

```bash
python LTX-Video-Trainer/scripts/train_distributed.py configs/wan-low.yaml --num_processes 8
python LTX-Video-Trainer/scripts/train_distributed.py configs/wan-high.yaml --num_processes 8
```

**JoLI-PAI** trains on PhysicalAI and NCore for 150,000 updates. Continue for 6,000 updates with the cooldown config.

```bash
python LTX-Video-Trainer/scripts/train_distributed.py configs/pai-150k.yaml --num_processes 8
python LTX-Video-Trainer/scripts/train_distributed.py configs/pai-cooldown.yaml --num_processes 8
```

## Generate

For personal inputs, follow the [generation guide](GENERATION.md).
For prepared validation datasets, use the [paper generation recipes](PAPER_GENERATION.md).

| Cache | Required inputs |
| --- | --- |
| LTX | Video and text latents, raxels, RGB rays and LiDAR rays. |
| MV | Per-camera RGB latents, raxels and rays. One shared LiDAR cache. |
| PAI on nuScenes | Mixed-domain LiDAR VAE and 128-beam PAI rays. |
| Wan | Wan video and LiDAR VAEs, umT5 conditions and a negative embedding. |

For Wan, run `precompute_wan_inputs.py` for `video`, `raxel` and `lidar`.
Use 768 × 448 for RGB and 1024 × 64 for LiDAR. Supply native range images.
Run `precompute_wan_conditions.py --special` for the negative embedding.
Build rays with `precompute_ray_geom.py`. Use RGB grid 15 × 28 × 48 and LiDAR grid 15 × 4 × 64.
The low-resolution stage uses 384 × 224 RGB and grid 15 × 14 × 24.
Use the cache names from the model YAML.

## Evaluate

### Which external repositories do I need?

Run the command for your metric from the JoLI root. Each command retrieves the tested revision into `.cache/evaluators/`, where the scorer finds it automatically. These evaluator checkouts are optional for training and generation.

| Evaluation task | Setup command | Runtime requirements |
| --- | --- | --- |
| LiDAR scan distribution (MMD, JSD) | `bash recipes/setup_eval.sh lagen` | JoLI environment with NumPy, SciPy and tqdm |
| Temporal LiDAR consistency (CTC, TTCE) | `bash recipes/setup_eval.sh lidarcrafter` | Open3D and a CUDA build environment for the Chamfer extension |
| OccAny+ trajectory or RGB–LiDAR depth | `bash recipes/setup_eval.sh occany` | The setup command applies the Pillow type correction used in the research checkout. Follow the retrieved OccAny README to install its GPU dependencies. Place `occany_plus_recon_1B.pth` in the checkout's `checkpoints/` directory, or set `OCCANY_CKPT` to its path. |
| MapAnything trajectory or OpenDV pose preparation | `bash recipes/setup_eval.sh mapanything` | Activate the pose extraction environment first. The command installs the pinned Python package there. Inference uses the `facebook/map-anything` model. |

RGB distribution scores use the detector weights listed below, the `cdfvd` package for cd-FVD and Torch Hub for DINOv2.

### Run the evaluation

See [evaluation protocols](PROTOCOLS.md) for nuScenes, Waymo, OpenDV, LiDAR, multi-view consistency and generation cost.

For the reported nuScenes distribution scores, generate all 1,348 validation clips by omitting `--num_samples 1`, then encode the real validation clips with the same crop, resolution and video encoder as the generated clips. Use separate results and cache directories for different reference populations and horizons.

```bash
python joli_pipeline/scripts/build_vista_segments.py --phase h25enc --enc_src "$CLIPS/val" \
    --enc_out "$CLIPS/matched-val" --enc_hw 448 768 --enc_fps 12
bash recipes/score_rgb.sh outputs/ltx "$CLIPS/matched-val" "$METRIC_WEIGHTS" outputs/scores/ltx
```

The RGB script uses the Inception TorchScript detector from NVIDIA StyleGAN2-ADA, the StyleGAN-V I3D TorchScript detector, the VideoMAE-v2 checkpoint used by cd-FVD and the DINOv2 backbone loaded through torch.hub. Put `inception-2015-12-05.pt`, `i3d_torchscript.pt` and `vit_g_hybrid_pt_1200e_ssv2_ft.pth` in `METRIC_WEIGHTS`.

For trajectory adherence, run the following in the OccAny environment with its reconstruction weights. The first command estimates a trajectory from each generated video using the camera extrinsics. The second compares the estimates with the matching nuScenes ego poses.

```bash
S=joli_pipeline/scripts
GT="$CLIPS/val/nuscenes_clips_val_traj.json"
mkdir -p outputs/scores/ltx
python "$S/extract_traj_from_generated.py" --video-dir outputs/ltx --gt-json "$GT" \
    --cam-json "$CLIPS/val/nuscenes_clips_val_cam.json" --output-json outputs/scores/ltx/poses.json
python "$S/compute_traj_metrics.py" --gen-json outputs/scores/ltx/poses.json --gt-json "$GT" \
    --output-txt outputs/scores/ltx/trajectory.txt
```

For LiDAR distribution and temporal consistency, follow the [MMD, JSD, CTC and TTCE protocols](PROTOCOLS.md#lidar-and-rgblidar-consistency).

## PhysicalAI LiDAR calibration

JoLI includes the PhysicalAI 128-beam table. To reproduce it, run the following command
in the PhysicalAI preprocessing environment. Use a clip UUID from your licensed
PhysicalAI-AV copy with its entry in `clip_index.parquet` and the matching
LiDAR intrinsics calibration parquet. Only the index and calibration are read.

    python recipes/build_physicalai_ring_lut.py --data-root "$PHYSICALAI_ROOT" --clip-id "$CLIP_UUID"

The recipe writes the table to the path used by training and generation.

## Reconstruct the nuScenes camera rig

JoLI includes the nuScenes rig and both beam tables. To reproduce the tables, run `python recipes/build_nuscenes_calibration.py lut --raw "$RAW"`. To reproduce the rig after the front-camera and LiDAR preparation above, point `RING` at a local
output directory. If you already have the six validation camera manifests,
only the final command is needed. The custom-input generation recipe reads
the resulting scene-0003 rig from `joli_pipeline/data/example_rig.json`.

```bash
for pair in FRONT:front FRONT_LEFT:left BACK_LEFT:backleft BACK:back BACK_RIGHT:backright FRONT_RIGHT:right; do
    python joli_pipeline/scripts/extract_nuscenes_cameras.py --dataroot "$RAW" \
        --camera "CAM_${pair%:*}" --cam_suffix "${pair#*:}" --anchor_camera CAM_FRONT \
        --skip_mp4_check --clips_dir "$RING" --output_dir "$RING"
done
python recipes/build_nuscenes_calibration.py rig --ring-val "$RING/val" --lidar-val "$CLIPS/val"
```

The counterfactual nuScenes recipe reads camera intrinsics and LiDAR/camera
extrinsics from the local source validation manifests in `--source-val`.
