"""Build the JoLI-PAI ring lookup table from local PhysicalAI-AV calibration."""
import argparse
from pathlib import Path
import sys

PIPE = Path(__file__).resolve().parents[1] / "joli_pipeline"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--clip-id", required=True, help="PhysicalAI clip UUID")
    parser.add_argument("--output", type=Path, default=PIPE / "src/physicalai_lidar_ring_lut.npz")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")

    sys.path.insert(0, str(PIPE))
    import numpy as np
    from src.physicalai_io import PhysicalAIClip
    from src.range_image import save_ring_lut

    rows, elevations = PhysicalAIClip(args.clip_id, args.data_root).lidar_ring_lut()
    if elevations.shape != (128,) or not np.isfinite(elevations).all():
        parser.error("Expected 128 finite beam elevations from lidar_top_360fov")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_ring_lut(rows, elevations, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
