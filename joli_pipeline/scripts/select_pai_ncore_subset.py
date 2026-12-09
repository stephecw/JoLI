"""Maneuver-balanced SUBSET of the PhysicalAI+NCore training pool, materialised as symlink roots.

Why
---
The `..._pai_ncore_mix_*` runs see ~907,560 windows in 30,000 steps x effective batch 32 = 960,000
samples, i.e. **~1.06 epoch**. To study the same optimisation budget on LESS data (more epochs over
fewer samples), we take a subset of N windows — default **10x the nuScenes train set** (6,288 -> N =
62,880, ~15.3 epochs) — keeping the SIX maneuver classes balanced, as the parent pool already is
(~150k per class).

How the subset is materialised
------------------------------
``PrecomputedDataset`` discovers samples by globbing ``latents/**/*.pt`` and then requires the SAME
relative name in every other source dir. So a subset needs no code change and no data copy:

    <link_root>/<tree>/train/.precomputed/
        latents/                 <- REAL dir, one symlink per selected stem
        conditions/              -> symlink to the parent tree's dir
        lidar_range_latents_*/   -> symlink to the parent tree's dir
        ray_geom_{rgb,lidar}/    -> symlink to the parent tree's dir
        raxel_latents_s50/       -> symlink to the parent tree's dir

Only the discovery dir is subset; the five others are directory symlinks (5 inodes each instead of
one per stem). One root per source tree keeps the provenance visible and the inode cost at exactly
``N`` file symlinks.

Labels
------
Window-level (NOT clip-level) maneuver labels already exist for the whole pool and are reused as-is:
  * ``physicalai_clips/physicalai_balanced_classes.json`` — 900,000 stems, 150,000 per class, covers
    BOTH PhysicalAI trees (the reused windows and the rebalanced new ones);
  * ``joli_pipeline/data/ncore_clip_classes.json`` — 7,623 NCore train stems.
Verified 2026-08-24: 907,560 / 907,560 available windows are labelled, no overlap between trees.

Balance + diversity
-------------------
Per-class quotas use the same **water-filling** rule as ``build_physicalai_split.allocate_balanced``
(equal share per round to every class that still has surplus, so a scarce class takes all it has and
its deficit is redistributed). It is re-implemented here on plain counts rather than imported:
that module pulls in ``src.physicalai_io`` -> ``pyarrow``, which the trainer venv does not have, and
we only need the quotas (it also shuffles its pools, which would destroy the clip-diverse ordering
below). ``--selftest`` checks the rule's invariants. Within a class, windows are then picked **round-robin over source
clips**, so the subset spreads over as many distinct clips (and therefore collection sessions) as
possible instead of taking ~9 near-duplicate sliding windows from the same 20 s clip.

Usage (on Karolina, where the data lives)::

    python scripts/select_pai_ncore_subset.py --dry_run          # counts only, writes nothing
    python scripts/select_pai_ncore_subset.py --link_root $SCRATCH/pai_ncore_subset10x
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUBDIRS = [
    "latents",
    "conditions",
    "lidar_range_latents_vae_v2_mix",
    "ray_geom_rgb",
    "ray_geom_lidar",
    "raxel_latents_s50",
]
DISCOVERY_DIR = "latents"  # the dir PrecomputedDataset globs; the only one that must be subset
CLIP_RE = re.compile(r"^(?P<prefix>.+)_clip\d+$")


def water_fill_quotas(avail: dict[str, int], classes: list[str], target: int) -> dict[str, int]:
    """Split ``target`` as evenly as possible over ``classes``, capped by availability.

    Same rule as ``build_physicalai_split.allocate_balanced`` (see module docstring): each round
    hands an equal share to every class that still has surplus, so a scarce class saturates and its
    deficit is redistributed to the others.
    """
    taken = {c: 0 for c in classes}
    remaining = target
    active = [c for c in classes if avail.get(c, 0) > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        progressed = False
        for c in list(active):
            add = min(share, avail[c] - taken[c], remaining)
            if add > 0:
                taken[c] += add
                remaining -= add
                progressed = True
            if taken[c] >= avail[c]:
                active.remove(c)
            if remaining <= 0:
                break
        if not progressed:
            break
    return taken


def _selftest() -> None:
    cls = ["a", "b", "c"]
    q = water_fill_quotas({"a": 100, "b": 100, "c": 100}, cls, 60)
    assert q == {"a": 20, "b": 20, "c": 20}, q
    q = water_fill_quotas({"a": 5, "b": 100, "c": 100}, cls, 60)          # scarce class saturates
    assert q["a"] == 5 and sum(q.values()) == 60, q
    assert abs(q["b"] - q["c"]) <= 1, q                                    # deficit split evenly
    q = water_fill_quotas({"a": 1, "b": 1, "c": 1}, cls, 60)               # target unreachable
    assert sum(q.values()) == 3, q
    q = water_fill_quotas({"a": 10, "b": 10, "c": 10}, cls, 62)            # not divisible
    assert sum(q.values()) == 30 and max(q.values()) - min(q.values()) <= 1, q

    rng = random.Random(0)
    stems = [f"clip{c:03d}_clip{w:03d}" for c in range(5) for w in range(9)]
    got = pick_clip_diverse(stems, 5, rng)
    assert len({clip_key(x) for x in got}) == 5, "5 windows must come from 5 distinct clips"
    got = pick_clip_diverse(stems, 12, rng)
    assert len(got) == 12 and max(Counter(clip_key(x) for x in got).values()) == 3, got
    assert len(pick_clip_diverse(stems, 999, rng)) == 45                    # cannot exceed the pool
    assert clip_key("physicalai-pai_abc_clip007") == "physicalai-pai_abc"
    assert clip_key("weird-name") == "weird-name"
    print("select_pai_ncore_subset.py: self-tests passed OK")


def clip_key(stem: str) -> str:
    """Source clip a window comes from (``…_clipNNN`` stripped). Falls back to the stem itself."""
    m = CLIP_RE.match(stem)
    return m.group("prefix") if m else stem


def load_labels(paths: list[Path]) -> tuple[dict[str, str], list[str]]:
    labels: dict[str, str] = {}
    classes: list[str] = []
    for p in paths:
        payload = json.load(open(p))
        for c in payload.get("classes", []):
            if c not in classes:
                classes.append(c)
        train = payload["by_split"]["train"]
        overlap = labels.keys() & train.keys()
        conflicting = [s for s in overlap if labels[s] != train[s]]
        if conflicting:
            raise SystemExit(f"{p}: {len(conflicting)} stems labelled differently by another file")
        labels.update(train)
    return labels, classes


def available_stems(root: Path) -> set[str]:
    """Stems present in EVERY source dir — the dataset silently drops the others, so a selection
    that ignored this would train on fewer samples than it claims."""
    per_dir = {}
    for sub in SUBDIRS:
        d = root / sub
        if not d.is_dir():
            raise SystemExit(f"missing source dir: {d}")
        per_dir[sub] = {f[:-3] for f in os.listdir(d) if f.endswith(".pt")}
    return set.intersection(*per_dir.values())


def pick_clip_diverse(stems: list[str], need: int, rng: random.Random) -> list[str]:
    """Round-robin over source clips: one window from each clip, then a second from each, ... so the
    subset touches the maximum number of distinct clips."""
    by_clip: dict[str, list[str]] = defaultdict(list)
    for s in stems:
        by_clip[clip_key(s)].append(s)
    for v in by_clip.values():
        rng.shuffle(v)
    clips = sorted(by_clip)
    rng.shuffle(clips)
    out: list[str] = []
    depth = 0
    while len(out) < need:
        progressed = False
        for c in clips:
            if depth < len(by_clip[c]):
                out.append(by_clip[c][depth])
                progressed = True
                if len(out) == need:
                    return out
        if not progressed:
            break
        depth += 1
    return out


def link_tree(src_root: Path, dst_root: Path, stems: list[str], force: bool) -> None:
    dst_root.mkdir(parents=True, exist_ok=True)
    disc = dst_root / DISCOVERY_DIR
    if disc.exists():
        if not force:
            raise SystemExit(f"{disc} exists — pass --force to rebuild it")
        for f in disc.iterdir():
            f.unlink()
    disc.mkdir(exist_ok=True)
    for stem in stems:
        (disc / f"{stem}.pt").symlink_to(src_root / DISCOVERY_DIR / f"{stem}.pt")
    for sub in SUBDIRS:
        if sub == DISCOVERY_DIR:
            continue
        link = dst_root / sub
        if link.is_symlink() or link.exists():
            if not force:
                raise SystemExit(f"{link} exists — pass --force")
            link.unlink()
        link.symlink_to(src_root / sub, target_is_directory=True)


def main() -> None:
    s = os.environ.get("SCRATCH", "data")
    here = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", default=[
        f"ncore={s}/ncore_clips/train/.precomputed",
        f"physicalai={s}/physicalai_clips/train/.precomputed",
        f"physicalai_balanced={s}/physicalai_clips_balanced/train/.precomputed",
    ], help="name=path per source tree.")
    p.add_argument("--labels", nargs="+", type=Path, default=[
        Path(f"{s}/physicalai_clips/physicalai_balanced_classes.json"),
        here / "data" / "ncore_clip_classes.json",
    ])
    p.add_argument("--target", type=int, default=62880,
                   help="Total windows (default 62880 = 10 x the 6288 nuScenes train clips).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--link_root", type=Path, default=None, help="Where to build the symlink roots.")
    p.add_argument("--out_json", type=Path, default=None,
                   help="Selection manifest (defaults to <link_root>/subset_selection.json).")
    p.add_argument("--dry_run", action="store_true", help="Select and report, write nothing.")
    p.add_argument("--force", action="store_true", help="Rebuild an existing link_root.")
    p.add_argument("--selftest", action="store_true", help="Run the CPU self-tests and exit.")
    args = p.parse_args()

    if args.selftest:
        _selftest()
        return
    if not args.dry_run and args.link_root is None:
        raise SystemExit("--link_root is required unless --dry_run")

    roots = {}
    for spec in args.roots:
        name, _, path = spec.partition("=")
        roots[name] = Path(path).expanduser().resolve()

    labels, classes = load_labels(args.labels)
    print(f"labels: {len(labels):,} stems, classes={classes}")

    # pool: stem -> (root name, class), only stems present in all 6 dirs AND labelled
    pool: dict[str, tuple[str, str]] = {}
    for name, root in roots.items():
        avail = available_stems(root)
        labelled = {st for st in avail if st in labels}
        print(f"  {name:22s} available={len(avail):>7,}  labelled={len(labelled):>7,}"
              f"  (unlabelled dropped: {len(avail) - len(labelled)})")
        for st in labelled:
            if st in pool:
                raise SystemExit(f"stem {st} appears in two roots ({pool[st][0]} and {name})")
            pool[st] = (name, labels[st])

    by_class: dict[str, list[str]] = defaultdict(list)
    for st, (_root, cls) in pool.items():
        by_class[cls].append(st)
    for cls in by_class:
        by_class[cls].sort()  # determinism: os.listdir order must not leak into the selection
    print(f"pool: {len(pool):,} windows")
    for c in classes:
        print(f"   {c:20s} {len(by_class.get(c, [])):>7,}")

    # 1) per-class QUOTAS from the shared water-filling (scarce classes redistribute their deficit).
    #    allocate_balanced shuffles its pools, so we take only its counts and do our own
    #    diversity-aware picking below.
    rng = random.Random(args.seed)
    quotas = water_fill_quotas({c: len(by_class.get(c, [])) for c in classes}, classes, args.target)
    # 2) pick each class's quota round-robin over source clips.
    selection: dict[str, str] = {}
    for c in classes:
        need = quotas.get(c, 0)
        if need <= 0:
            continue
        got = pick_clip_diverse(by_class[c], need, rng)
        if len(got) < need:
            print(f"   WARN {c}: {len(got)} < quota {need}")
        for st in got:
            selection[st] = c

    per_root = Counter(pool[st][0] for st in selection)
    per_class = Counter(selection.values())
    clips = Counter(clip_key(st) for st in selection)
    print(f"\nSELECTION: {len(selection):,} windows (target {args.target:,})")
    for c in classes:
        print(f"   {c:20s} {per_class[c]:>7,}")
    for name in roots:
        print(f"   root {name:17s} {per_root[name]:>7,}")
    print(f"   distinct source clips: {len(clips):,}  (max windows from one clip: {max(clips.values())})")
    epochs = 30000 * 32 / max(1, len(selection))
    print(f"   30000 steps x eff. batch 32 = 960,000 samples -> {epochs:.1f} epochs")

    if args.dry_run:
        print("\n[dry-run] nothing written")
        return

    out_json = args.out_json or (args.link_root / "subset_selection.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "target": args.target,
        "seed": args.seed,
        "classes": classes,
        "counts": dict(per_class),
        "per_root": dict(per_root),
        "distinct_source_clips": len(clips),
        "by_root": {n: sorted(st for st in selection if pool[st][0] == n) for n in roots},
        "by_split": {"train": selection},   # same schema as the class-label JSONs
    }
    with open(out_json, "w") as f:
        json.dump(payload, f)
    print(f"\nselection written to {out_json}")

    for name, src in roots.items():
        stems = payload["by_root"][name]
        dst = args.link_root / name / "train" / ".precomputed"
        link_tree(src, dst, stems, args.force)
        print(f"  {name:22s} {len(stems):>7,} symlinks -> {dst}")
    print("\nroots to put in the config's data.preprocessed_data_root:")
    for name in roots:
        print(f"  - \"{args.link_root / name / 'train' / '.precomputed'}\"")


if __name__ == "__main__":
    main()
