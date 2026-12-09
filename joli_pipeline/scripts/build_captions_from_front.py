"""
Build a camera's caption JSON by REUSING the CAM_FRONT caption of the same
(scene, clip) window — no captioner involved.

Rationale (decision 2026-07-23): the model is to receive ONE caption per video
for the whole camera ring, so per-camera captions are pointless. The existing
CAM_FRONT captions are that single caption, and the rear cameras simply inherit
them. This drops Qwen2.5-VL out of the preprocessing pipeline entirely.

⚠️ The inherited text describes a front view ("...to the left", "the camera is a
front-facing vehicle-mounted camera"). That is accepted: it IS the ring-level
caption. `joli_pipeline/data/caption_instruction_rearward.txt` is kept in the repo
for the alternative (per-camera rear captioning), which is no longer wired up.

Two modes:
  * full  (--traj_json): emit one entry per clip of that camera.
  * chunk (--stage_dir): emit one entry per .mp4 currently staged, i.e. exactly
    what `preprocess_dataset.py` is about to consume. media_path stays a bare
    basename, so the .pt files land as <stem>.pt (paths are resolved relative to
    the JSON's own directory).

The (scene, clip) key is recovered by stripping the trailing `_<cam_short>` of
the stem — which is unambiguous only because the short names carry no inner
underscore ('backleft', never 'back_left').

A handful of rear clips (~0.07%) are trailing windows the front camera does not
have, its stream being slightly shorter. --missing decides their fate:
  nearest (default) -> reuse the closest lower clip_idx of the same scene; the
                       windows overlap by 3 s of 4.75 s, so the caption still
                       describes the same stretch of road. Every substitution is
                       printed.
  skip             -> drop the clip (it then gets no latents at all).

Usage:
    python build_captions_from_front.py \
        --front_json <aug>/train/dataset_front.json \
        --traj_json  <aug>/train/nuscenes_clips_train_traj_back.json \
        --out        <aug>/train/dataset_back.json
"""

import argparse
import json
import re
from pathlib import Path

STEM_RE = re.compile(r"^(?P<scene>scene-\d+)_clip(?P<idx>\d+)(?:_(?P<cam>[a-z]+))?$")


def parse_stem(stem: str) -> tuple[str, int, str | None]:
    m = STEM_RE.match(stem)
    assert m, f"unparsable clip stem: {stem!r}"
    return m["scene"], int(m["idx"]), m["cam"]


def load_front_captions(front_json: Path) -> dict[tuple[str, int], str]:
    """(scene, clip_idx) -> caption, from dataset_front.json."""
    with open(front_json) as f:
        entries = json.load(f)
    table: dict[tuple[str, int], str] = {}
    for e in entries:
        scene, idx, cam = parse_stem(Path(e["media_path"]).stem)
        assert cam in (None, "front"), f"{front_json} holds a non-front entry: {e['media_path']}"
        table[(scene, idx)] = e["caption"]
    return table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--front_json", type=Path, required=True,
                   help="dataset_front.json holding the CAM_FRONT captions.")
    p.add_argument("--out", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--traj_json", type=Path, default=None,
                     help="Full mode: one entry per clip of this camera's traj JSON.")
    src.add_argument("--stage_dir", type=Path, default=None,
                     help="Chunk mode: one entry per .mp4 currently staged in this dir.")
    p.add_argument("--missing", choices=["nearest", "skip"], default="nearest",
                   help="What to do with a clip that has no front caption.")
    args = p.parse_args()

    front = load_front_captions(args.front_json)

    if args.stage_dir is not None:
        stems = sorted(q.stem for q in args.stage_dir.glob("*.mp4"))
    else:
        with open(args.traj_json) as f:
            entries = json.load(f)
        stems = [f"{e['scene_name']}_clip{e['clip_idx']:03d}"
                 + (f"_{e['cam_short']}" if e.get("cam_short") else "")
                 for e in entries]

    # scene -> sorted clip indices available in the front captions
    by_scene: dict[str, list[int]] = {}
    for scene, idx in front:
        by_scene.setdefault(scene, []).append(idx)
    for v in by_scene.values():
        v.sort()

    out, substituted, dropped = [], [], []
    for stem in stems:
        scene, idx, _cam = parse_stem(stem)
        caption = front.get((scene, idx))
        if caption is None:
            candidates = [i for i in by_scene.get(scene, []) if i < idx]
            if args.missing == "nearest" and candidates:
                src_idx = candidates[-1]
                caption = front[(scene, src_idx)]
                substituted.append((stem, f"{scene}_clip{src_idx:03d}"))
            else:
                dropped.append(stem)
                continue
        out.append({"caption": caption, "media_path": f"{stem}.mp4"})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f)
    tmp.replace(args.out)  # atomic: a crash mid-write cannot truncate the target

    print(f"{len(out)} entries -> {args.out}")
    if substituted:
        print(f"  {len(substituted)} clip(s) had no front caption, reused the previous window:")
        for stem, src_stem in substituted:
            print(f"    {stem}  <-  {src_stem}")
    if dropped:
        print(f"  {len(dropped)} clip(s) dropped (no front caption): {dropped}")


if __name__ == "__main__":
    main()
