"""Default paths for the OccAny evaluation checkout and weights."""
import os
from pathlib import Path

DEFAULT_OCCANY_REPO = Path(os.environ.get(
    "OCCANY_REPO", Path(__file__).resolve().parents[2] / ".cache/evaluators/OccAny"
))
DEFAULT_OCCANY_CKPT = Path(os.environ.get(
    "OCCANY_CKPT", DEFAULT_OCCANY_REPO / "checkpoints/occany_plus_recon_1B.pth"
))
