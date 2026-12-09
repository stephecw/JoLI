"""Compute the Drive-WM-style KPM on the paper's matched JoLI-MV Ring150 videos."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from kornia.feature import LoFTR

ROOT = Path(__file__).resolve().parents[1]
# Sample uniformly from the first predicted frame through the horizon, inclusive.
HORIZONS = {
    "kpm_loftr_outdoor_8frames_future.json": np.linspace(1, 56, 8).round().astype(int).tolist(),
    "kpm_loftr_outdoor_8frames_future_2p5s.json": np.linspace(1, 30, 8).round().astype(int).tolist(),
}
FRAMES = sorted(set().union(*HORIZONS.values()))
CAMERAS = ["front", "left", "backleft", "back", "backright", "right"]


def read_frames(path):
    # Select before scaling. The input and target aspect ratios are identical.
    select = "+".join(f"eq(n\\,{frame})" for frame in FRAMES)
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
        "-filter_threads", "1", "-vf", f"select={select},scale=384:224:flags=area,format=gray",
        "-vsync", "0", "-f", "rawvideo", "-threads", "1", "pipe:1",
    ])
    return torch.from_numpy(np.frombuffer(data, np.uint8).copy().reshape(len(FRAMES), 1, 224, 384))


def adjacent_counts(model, paths, device):
    views = [read_frames(path).to(device=device, dtype=torch.float32).div_(255) for path in paths]
    counts = np.empty((len(FRAMES), 6), dtype=int)
    for c, view in enumerate(views):
        for t in range(len(FRAMES)):
            result = model({"image0": view[t:t+1], "image1": views[(c+1) % 6][t:t+1]})
            counts[t, c] = len(result["keypoints0"])
    return counts + np.roll(counts, shift=1, axis=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Local LoFTR outdoor checkpoint")
    args = parser.parse_args()
    stems = (ROOT / "data/ring150.txt").read_text().splitlines()
    if len(set(stems)) != 150:
        raise ValueError("Expected 150 distinct clip stems")
    model = LoFTR(pretrained=None if args.weights else "outdoor")
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True)["state_dict"])
    args.output.mkdir(parents=True, exist_ok=True)
    model = model.eval().to("cuda")
    ratios = {name: [] for name in HORIZONS}
    indices = {name: [FRAMES.index(t) for t in frames] for name, frames in HORIZONS.items()}
    for i, stem in enumerate(stems, 1):
        real = adjacent_counts(model, [args.real / f"{stem}_{c}.mp4" for c in CAMERAS], "cuda")
        gen = adjacent_counts(model, [args.generated / f"{stem}_{c}_generated.mp4" for c in CAMERAS], "cuda")
        for name, rows in indices.items():
            reference = real[rows]
            valid = reference > 0
            ratios[name].extend((gen[rows][valid] / reference[valid]).tolist())
        print(f"{i}/150 {stem}", flush=True)
    for name, frames in HORIZONS.items():
        values = ratios[name]
        if not values:
            raise ValueError(f"No real correspondences for {name}")
        total = len(stems) * len(CAMERAS) * len(frames)
        report = dict(kpm_percent=100 * np.mean(values), clips=len(stems), frames=frames,
                      fps=12, include_frame0=False, valid_view_instants=len(values), zero_reference_view_instants=total-len(values),
                      resolution=[384, 224], matcher="Kornia 0.7.1 LoFTR outdoor",
                      generated=str(args.generated), reference=str(args.real))
        output = args.output / name
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(output, report, flush=True)


if __name__ == "__main__":
    main()
