# Generate from your own inputs

[Install JoLI](REPRODUCTION.md#install) and select the [weights for your model](REPRODUCTION.md#model-weights).
Set `LORA` and `DUAL` to files from the same training step. Set `LIDAR_VAE` to the matching LiDAR VAE directory.

## Trajectory

Supply a CSV with the header `x_m,y_m,yaw_deg`. Include 57 poses at 12 Hz. The first pose corresponds to the input image.

Use a fixed frame with x forward and y left. Positive yaw turns left. JoLI expresses each pose relative to the first.

This example drives straight at 6 m/s.

```bash
python - <<'PYTHON'
import csv
with open("drive.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x_m", "y_m", "yaw_deg"])
    writer.writerows((i * 0.5, 0, 0) for i in range(57))
PYTHON
```

## Generate a clip

Run from the repository root. Choose a new output directory.

```bash
python recipes/generate.py --model ltx --image front.jpg --trajectory drive.csv \
    --prompt "The vehicle drives straight down a tree-lined street." \
    --lora "$LORA" --dual "$DUAL" --lidar-vae "$LIDAR_VAE" --output outputs/my-drive
```

| Model | Image and model arguments |
| --- | --- |
| JoLI-LTX | `--model ltx --image front.jpg` |
| JoLI-PAI | `--model pai --image front.jpg` |
| JoLI-Wan | `--model wan --wan-base "$WAN_BASE" --image front.jpg` |
| JoLI-MV | `--model mv --image front.jpg left.jpg backleft.jpg back.jpg backright.jpg right.jpg` |

For Wan, set `WAN_BASE` to the Wan2.1-T2V-1.3B directory. For MV, supply six synchronized images in the order shown.

The output directory contains `custom_clip000_generated.mp4` and `custom_clip000_lidar.pt`. MV writes one video per view and one shared LiDAR sequence.

## Camera calibration

JoLI-LTX, JoLI-Wan and JoLI-MV use the nuScenes scene-0003 rig and 32-beam LiDAR. JoLI-PAI uses the rectified front camera and native 128-beam LiDAR from the PhysicalAI training reference clip `ncore-pai_6a487068-b63b-483f-b3d9-6219ea2ae66a_clip001`. Both rigs and their beam tables ship with JoLI.

To override the mounting geometry and camera intrinsics, pass `--rig calibration.json`. The model still selects its beam table. The JSON contains a `cameras` object keyed by view, each with `src_hw`, `cam_intrinsics` and `T_ego_cam`, plus the top-level `T_ego_lidar` transform.

- Give pinhole intrinsics at the calibration resolution. `src_hw` lists height, then width.
- Supply undistorted images covering the calibrated field of view. JoLI resizes the full image to 768 × 448.
- Give camera-to-ego transforms with translations in metres. Camera axes point right, down and forward.
- With a custom rig, the PAI 128-beam virtual LiDAR uses the supplied mounting position, pitch and roll.
