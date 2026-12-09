"""Classify driving clips into 6 maneuver categories and dump the labels.

Applies the manually-calibrated thresholds (see analyze_clip_maneuvers.py and
metrics/clip_maneuver_distributions.png) to every clip in a dataset's per-split
trajectory JSONs and writes a single JSON file mapping clip stem
(e.g. "scene-0406_clip005", same key as the precomputed `.pt` file stem
exposed by `PrecomputedDataset`) to its class label.

The thresholds + features + classifier live in ``src/maneuver.py`` (shared with
``build_ncore_split.py`` so the per-scene split-stratification label and the
per-sub-clip eval label use identical logic).

Output schema (`data/clip_classes.json` for nuScenes; `data/ncore_clip_classes.json`
for NCore which adds a `test` split):
    {
      "thresholds": {"STOP_DIST_M": 1.0, "TURN_YAW_DEG": 15.0, "LANE_LATERAL_M": 2.0},
      "classes": ["stop", "turn_left", "turn_right",
                  "lane_change_left", "lane_change_right", "straight"],
      "by_split": {"<split>": {"<stem>": "<class>", ...}, ...},
      "counts":   {"<split>": {"<class>": <int>, ...}, ...}
    }

Used by the trainer (data.class_labels_json) to build a WeightedRandomSampler.

Usage:
    # nuScenes (legacy, train+val from explicit JSONs)
    python classify_clips.py
    python classify_clips.py --output data/clip_classes.json

    # NCore (or any dataset tree): read {clips_dir}/{split}/{prefix}_clips_{split}_traj.json
    python classify_clips.py --clips_dir data/ncore_clips \
        --dataset_prefix ncore --splits train val test \
        --output data/ncore_clip_classes.json
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.maneuver import CLASSES, classify, compute_features, thresholds_dict  # noqa: E402


DEFAULT_TRAIN_JSON = Path("data/nuscenes_clips/train/nuscenes_clips_train_traj.json")
DEFAULT_VAL_JSON = Path("data/nuscenes_clips/val/nuscenes_clips_val_traj.json")
DEFAULT_OUTPUT = REPO_ROOT / "data" / "clip_classes.json"


def stem_for(entry: dict) -> str:
    return Path(entry["mp4"]).stem


def label_split(entries: list[dict]) -> tuple[dict[str, str], Counter]:
    labels: dict[str, str] = {}
    for e in entries:
        cls = classify(*compute_features(e))
        labels[stem_for(e)] = cls
    return labels, Counter(labels.values())


def print_split_counts(name: str, counts: Counter) -> None:
    total = sum(counts.values())
    print(f"\n=== {name}  N={total} ===")
    for cls in CLASSES:
        n = counts.get(cls, 0)
        pct = 100 * n / total if total else 0.0
        print(f"  {cls:<20s} {n:>5d}  {pct:>5.2f}%")


def _resolve_split_jsons(args) -> dict[str, Path]:
    """Map split name -> traj JSON path.

    Two modes:
      * legacy nuScenes: --train-json / --val-json (splits train, val)
      * generic tree:    --clips_dir + --dataset_prefix + --splits
                         -> {clips_dir}/{split}/{prefix}_clips_{split}_traj.json
    """
    if args.clips_dir is not None:
        clips_dir = Path(args.clips_dir).expanduser().resolve()
        return {
            split: clips_dir / split / f"{args.dataset_prefix}_clips_{split}_traj.json"
            for split in args.splits
        }
    return {
        "train": Path(args.train_json).expanduser().resolve(),
        "val": Path(args.val_json).expanduser().resolve(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-json", type=str, default=str(DEFAULT_TRAIN_JSON))
    parser.add_argument("--val-json", type=str, default=str(DEFAULT_VAL_JSON))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--clips_dir", type=str, default=None,
                        help="Generic mode: root with {split}/{prefix}_clips_{split}_traj.json. "
                             "When set, --train-json/--val-json are ignored.")
    parser.add_argument("--dataset_prefix", type=str, default="nuscenes",
                        help="Filename prefix for the per-split traj JSONs in generic mode.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        help="Splits to classify in generic mode (e.g. train val test).")
    args = parser.parse_args()

    split_jsons = _resolve_split_jsons(args)
    output_path = Path(args.output).expanduser().resolve()

    by_split: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    for split, jp in split_jsons.items():
        print(f"Loading {jp} ...")
        entries = json.load(open(jp))
        print(f"  {len(entries)} clips")
        labels, cnt = label_split(entries)
        if len(labels) != len(entries):
            raise RuntimeError(
                f"Duplicate stems detected in {split}: {len(entries)} entries -> {len(labels)} unique stems"
            )
        print_split_counts(split, cnt)
        by_split[split] = labels
        counts[split] = {cls: cnt.get(cls, 0) for cls in CLASSES}

    payload = {
        "thresholds": thresholds_dict(),
        "classes": CLASSES,
        "by_split": by_split,
        "counts": counts,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
