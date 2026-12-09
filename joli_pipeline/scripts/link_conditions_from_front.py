"""
Point a camera's `conditions/<stem>.pt` at the CAM_FRONT one, by symlink.

The rear cameras of `nuscenes_clips_aug` inherit the CAM_FRONT caption verbatim
(`build_captions_from_front.py`), and a conditions file is nothing but the T5
embedding of that caption — so recomputing it would produce a byte-identical
2050 KB file. Symlinking instead saves the T5 pass AND ~38 GB of duplication
across the three rear cameras.

The links are **relative and same-directory** (`scene-X_clipY_back.pt` ->
`scene-X_clipY_front.pt`), so the whole tree stays relocatable: `rsync -a`,
`cp -a` and a plain `mv` all preserve them, and the target always travels in the
same directory as the link. (Beware `rsync -L` / `cp -L`, which dereference and
re-duplicate the 38 GB.)

Safe for the trainer: `PrecomputedDataset._discover_samples` enumerates
`latents/**/*.pt` and only *checks existence* of the other sources, so a link
created before its latents exist is harmless — it simply is not picked up yet.

Usage:
    python link_conditions_from_front.py \
        --dataset_json <aug>/train/dataset_back.json \
        --conditions_dir <aug>/train/.precomputed/conditions
"""

import argparse
import json
import os
import re
from pathlib import Path

STEM_RE = re.compile(r"^(?P<base>scene-\d+_clip\d+)(?:_(?P<cam>[a-z]+))?$")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_json", type=Path, required=True,
                   help="Per-camera dataset_<cam>.json — defines which stems to link.")
    p.add_argument("--conditions_dir", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true",
                   help="Replace an existing REAL file by a link (an existing link is "
                        "always refreshed).")
    args = p.parse_args()

    with open(args.dataset_json) as f:
        entries = json.load(f)

    args.conditions_dir.mkdir(parents=True, exist_ok=True)

    linked = kept = missing_front = 0
    missing_examples: list[str] = []
    for e in entries:
        stem = Path(e["media_path"]).stem
        m = STEM_RE.match(stem)
        assert m, f"unparsable stem: {stem!r}"
        if m["cam"] == "front":
            continue  # nothing to do for the source camera itself
        target = f"{m['base']}_front.pt"
        link = args.conditions_dir / f"{stem}.pt"

        if not (args.conditions_dir / target).exists():
            missing_front += 1
            if len(missing_examples) < 5:
                missing_examples.append(target)
            continue

        if link.is_symlink():
            link.unlink()
        elif link.exists():
            if not args.overwrite:
                kept += 1
                continue
            link.unlink()

        os.symlink(target, link)  # relative, same directory
        linked += 1

    print(f"{linked} symlink(s) -> front conditions in {args.conditions_dir}")
    if kept:
        print(f"  {kept} real file(s) left untouched (pass --overwrite to replace)")
    if missing_front:
        print(f"[ERROR] {missing_front} clip(s) have no front conditions .pt, "
              f"e.g. {missing_examples}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
