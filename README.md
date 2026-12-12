<h1 align="center">JoLI: Boosting Driving World Models with LiDAR Supervision</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.17126"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv" alt="Paper"></a>
  <a href="https://valeoai.github.io/JoLI/"><img src="https://img.shields.io/badge/Project-Page-217050" alt="Project Page"></a>
  <a href="https://huggingface.co/stephecw/JoLI"><img src="https://img.shields.io/badge/HuggingFace-Models-orange?logo=huggingface" alt="Models"></a>
</p>

JoLI takes an initial camera image and a planned driving trajectory and generates an RGB video together with a sequence of 360° LiDAR scans. This repository provides checkpoints and code to generate driving scenes, train the four JoLI variants and reproduce the paper’s evaluations.

## Table of contents

- [Installation](#installation)
- [Generation](#generation)
  - [Model weights](#model-weights)
- [Training](#training)
- [Evaluation](#evaluation)
- [License and datasets](#license-and-datasets)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

<p align="center">
  <img src="assets/teaser.png" width="720" alt="JoLI camera and LiDAR generation architecture">
</p>

<p align="center">
  <img src="assets/joli-pai-opendv.gif" width="720" alt="JoLI-PAI generates RGB video and LiDAR on OpenDV clip 10388">
</p>

## Installation

From the repository root, create a Python 3.10 environment. Generation and training require FFmpeg on the executable path and a CUDA-enabled PyTorch build.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python recipes/prepare_trainer.py
python -m pip install -r requirements.txt
```

For distributed training, also run `python -m pip install deepspeed==0.16.2`. [Full installation instructions](REPRODUCTION.md#install)

## Generation

### Model weights

| Model | Training data | Camera views | Link |
| --- | --- | --- | --- |
| JoLI-LTX | nuScenes | Front | [Hugging Face](https://huggingface.co/stephecw/JoLI/tree/main/ltx) |
| JoLI-MV | nuScenes | Six | [Hugging Face](https://huggingface.co/stephecw/JoLI/tree/main/mv) |
| JoLI-Wan | nuScenes | Front | [Hugging Face](https://huggingface.co/stephecw/JoLI/tree/main/wan) |
| JoLI-PAI | PhysicalAI and NCore | Front | [Hugging Face](https://huggingface.co/stephecw/JoLI/tree/main/pai) |

Download the checkpoint and matching LiDAR VAE for your variant, then set `LORA`, `DUAL` and `LIDAR_VAE`. The weights currently require a Hugging Face account with read access. [Download instructions](REPRODUCTION.md#model-weights)

### Generate a clip

Prepare a trajectory CSV with 57 poses at 12 Hz. This example uses a front camera image and the JoLI-LTX checkpoint. [Trajectory format](GENERATION.md#trajectory)

```bash
python recipes/generate.py --model ltx --image front.jpg --trajectory drive.csv \
    --prompt "The vehicle drives straight down a tree-lined street." \
    --lora "$LORA" --dual "$DUAL" --lidar-vae "$LIDAR_VAE" --output outputs/my-drive
```

[Generate the paper results on nuScenes, Waymo and OpenDV](PAPER_GENERATION.md).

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

## Acknowledgements

We thank IT4Innovations for providing computing time on the Karolina supercomputer through allocations EU2026D03-085 and EU2026D07-049.

## Citation

```bibtex
@misc{way2026boostingdrivingworldmodels,
      title={Boosting Driving World Models with LiDAR Supervision},
      author={Stéphane Eilles-Chan Way and Nicolas Sereyjol-Garros and Renaud Marlet and Nermin Samet and Victor Besnier},
      year={2026},
      eprint={2612.17126},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.17126},
}
```
