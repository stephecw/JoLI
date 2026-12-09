# JoLI: Boosting Driving World Models with LiDAR Supervision

## Abstract

Driving world models have made significant progress in generating realistic future frames conditioned on ego vehicle actions. Effective approaches rely on image-derived geometric supervision, however, overlook accurate 360° LiDAR measurements available in many autonomous driving settings. We introduce JoLI, to the best of our knowledge, the first open driving world model that jointly generates RGB videos and LiDAR range images. Our dual-stream architecture uses ray-based cross-modal attention to leverage LiDAR measurements for improved video generation, without requiring LiDAR observations at inference. We further propose trajectory-aligned AdaLN with raxel-based conditioning for spatially explicit motion guidance and a ray-local coordinate system for cross-modal geometric alignment. Extensive experiments show state-of-the-art video quality and trajectory adherence on nuScenes, achieving an FVD of 59 and reducing mean ADE by 43% compared with the strongest competing baseline. Our method also demonstrates strong zero-shot generalization across driving datasets, and competitive LiDAR generation.

![Camera and LiDAR predictions from JoLI](assets/teaser.png)

| Model | Training data | Camera views |
| --- | --- | --- |
| JoLI-LTX | nuScenes | Front |
| JoLI-MV | nuScenes | Six |
| JoLI-Wan | nuScenes | Front |
| JoLI-PAI | PhysicalAI and NCore | Front |

## Model weights

Hugging Face release pending. Use [local checkpoints](REPRODUCTION.md#model-weights) for now.

## Training

Use eight GPUs. Set the cache and checkpoint paths in your YAML. [Training setup](REPRODUCTION.md#train-the-four-models)

```bash
# JoLI-LTX
python LTX-Video-Trainer/scripts/train_distributed.py configs/ltx.yaml --num_processes 8

# JoLI-MV (start from JoLI-LTX step 30,000)
python LTX-Video-Trainer/scripts/train_distributed.py configs/mv.yaml --num_processes 8

# JoLI-Wan
python LTX-Video-Trainer/scripts/train_distributed.py configs/wan-low.yaml --num_processes 8
python LTX-Video-Trainer/scripts/train_distributed.py configs/wan-high.yaml --num_processes 8

# JoLI-PAI
python LTX-Video-Trainer/scripts/train_distributed.py configs/pai-150k.yaml --num_processes 8
python LTX-Video-Trainer/scripts/train_distributed.py configs/pai-cooldown.yaml --num_processes 8
```

## Generation

Install JoLI, prepare a trajectory CSV and [build the nuScenes rig](REPRODUCTION.md#reconstruct-the-nuscenes-camera-rig) or supply your own with `--rig`. [Installation](REPRODUCTION.md#install) · [Input format](GENERATION.md#trajectory)

```bash
python recipes/generate.py --model ltx --image front.jpg --trajectory drive.csv \
    --prompt "The vehicle drives straight down a tree-lined street." \
    --lora "$LORA" --dual "$DUAL" --lidar-vae "$LIDAR_VAE" --output outputs/my-drive
```

[Generate the paper results on nuScenes, Waymo and OpenDV](PAPER_GENERATION.md).

## Evaluation

Score the 1,348 JoLI-LTX validation clips against matched nuScenes videos. Set `METRIC_WEIGHTS` to the [detector weights directory](REPRODUCTION.md#run-the-evaluation).

```bash
python joli_pipeline/scripts/build_vista_segments.py --phase h25enc --enc_src "$CLIPS/val" \
    --enc_out "$CLIPS/matched-val" --enc_hw 448 768 --enc_fps 12
bash recipes/score_rgb.sh outputs/ltx "$CLIPS/matched-val" "$METRIC_WEIGHTS" outputs/scores/ltx
```

[Trajectory ADE](PROTOCOLS.md#reproduce-counterfactual-ade) · [LiDAR metrics](PROTOCOLS.md#lidar-and-rgblidar-consistency)

## License and datasets

JoLI source code is available under the [Apache 2.0 license](LICENSE).
See [NOTICE](NOTICE) for third-party code and attributions. Dataset-derived
evaluation selections and media are subject to the applicable source terms.
Obtain data from [nuScenes](https://www.nuscenes.org/nuscenes),
[OpenDV-YouTube](https://github.com/OpenDriveLab/OpenDV),
[Waymo](https://waymo.com/open/), or
[NVIDIA PhysicalAI-AV](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles).

## Disclaimer

The code and any accompanying files are provided "AS IS", without warranties or conditions of any kind, express or implied, including without limitation any warranties of merchantability, fitness for a particular purpose, accuracy, or non-infringement, as set out in Sections 7 and 8 of the Apache License 2.0. To the maximum extent permitted by applicable law, Valeo and the contributors shall not be liable for any direct, indirect, incidental, special or consequential damages arising from the use of, or the inability to use, this repository.
