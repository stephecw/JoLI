"""Build the NCore train/val/test split — STRATIFIED BY MANOEUVRE.

The ordering fix (see plan): ``classify_clips.py`` runs AFTER windowing/precompute,
so it cannot drive the carve. A random carve over ~150 mostly-"straight" val/test
scenes would drop lane-change/stop to single-digit counts, making per-manoeuvre
ADE/FVD uninterpretable. So here we read each NCore source clip's egomotion (poses
only, no image decode), compute a **per-scene coarse manoeuvre label** with the EXACT
same thresholds as ``classify_clips`` (via ``src/maneuver.py``), and stratify a seeded
800/150/150 carve per class — guaranteeing rare classes appear in val and test.

Output ``ncore_split.json``:
    {
      "targets": {"train": 800, "val": 150, "test": 150},
      "seed": 0,
      "camera": "camera_front_wide_120fov",
      "thresholds": {...},
      "by_clip": {"<clip_uuid>": {"split": "train", "maneuver": "straight"}, ...},
      "counts": {"train": {"<class>": n, ...}, "val": {...}, "test": {...}}
    }

The downstream ``extract_ncore_clips.py`` reads ``by_clip`` to place each clip's
windowed sub-clips into the right split dir.

Run inside ``ncore_venv`` (needs the NCore SDK).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.maneuver import thresholds_dict  # noqa: E402
from src.ncore_io import FRONT_WIDE, NCoreClip, list_clip_dirs  # noqa: E402
from src.split_common import coarse_label_for_clip, stratified_carve  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ncore_root", type=Path, required=True,
                   help="Raw NCore download root: one subdir per clip (each with pai_<uuid>.json).")
    p.add_argument("--out", type=Path, required=True, help="Output ncore_split.json path.")
    p.add_argument("--camera", type=str, default=FRONT_WIDE)
    p.add_argument("--n_val", type=int, default=150)
    p.add_argument("--n_test", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_clips", type=int, default=None, help="Debug: only the first N clips.")
    args = p.parse_args()

    clip_dirs = list_clip_dirs(args.ncore_root)
    if args.max_clips:
        clip_dirs = clip_dirs[: args.max_clips]
    if not clip_dirs:
        raise SystemExit(f"No NCore clip dirs found under {args.ncore_root}")
    print(f"Found {len(clip_dirs)} NCore clips under {args.ncore_root}")

    labels: dict[str, str] = {}
    failed = []
    for d in tqdm(clip_dirs, desc="coarse maneuver labels"):
        try:
            clip = NCoreClip(d, camera_id=args.camera)
            labels[clip.clip_id] = coarse_label_for_clip(clip)
        except Exception as e:  # noqa: BLE001
            failed.append((d.name, repr(e)[:160]))
    if failed:
        print(f"[warn] {len(failed)} clips failed to load (skipped): e.g. {failed[:3]}")

    N = len(labels)
    if N <= args.n_val + args.n_test:
        raise SystemExit(f"Only {N} loadable clips; need > n_val+n_test={args.n_val + args.n_test}.")

    assign = stratified_carve(labels, args.n_val, args.n_test, args.seed)

    counts: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    by_clip = {}
    for cid, cls in labels.items():
        sp = assign[cid]
        counts[sp][cls] += 1
        by_clip[cid] = {"split": sp, "maneuver": cls}

    payload = {
        "targets": {"train": N - args.n_val - args.n_test, "val": args.n_val, "test": args.n_test},
        "seed": args.seed,
        "camera": args.camera,
        "thresholds": thresholds_dict(),
        "by_clip": by_clip,
        "counts": {sp: dict(counts[sp]) for sp in ("train", "val", "test")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== NCore split ({N} clips) -> {args.out} ===")
    for sp in ("train", "val", "test"):
        tot = sum(counts[sp].values())
        print(f"  {sp:<6s} N={tot:<5d} {dict(counts[sp])}")


if __name__ == "__main__":
    main()
