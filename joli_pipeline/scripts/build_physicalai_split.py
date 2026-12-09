"""Select PhysicalAI-AV-full source clips to ADD to the training set — maneuver-stratified.

We extend the train corpus (nuScenes + NCore) toward ~96k windows with NEW clips from the
FULL NVIDIA PhysicalAI-Autonomous-Vehicles dataset. Per the project decision, **val/test stay
NCore-only**, so EVERY selected PhysicalAI clip is assigned to ``train``.

Pipeline:
  1. Enumerate candidate clips that HAVE the front-wide camera + egomotion + calibration
     (``feature_presence`` + ``clip_index``, carrying each clip's ``chunk``), and whose files
     are actually present locally (the source snapshot is read-only / partially downloaded).
  2. Dedup: drop any clip whose UUID is already in NCore (read NCore UUIDs from
     ``ncore_clip_classes.json``) — NCore is a curated subset of this dataset.
  3. Coarse maneuver label per source clip (pose-only, no video decode), with the SAME
     thresholds as ``classify_clips`` (via ``src/split_common``).
  4. Maneuver-stratified sampling toward a window budget: take ALL clips of the rare classes
     (turn / lane-change / stop), then fill with ``straight`` up to the target — maximizing
     trajectory diversity. Target clips = target_windows / windows_per_clip * margin.
  5. Write ``physicalai_split.json`` (same schema as ``ncore_split.json``; all split=="train"),
     keyed by ``clip_id == pai_<uuid>``, carrying ``uuid`` + ``chunk`` for the extractor.

Run inside ``physicalai_venv`` (pyarrow + av + nvidia-ncore).
"""

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from src.maneuver import CLASSES, thresholds_dict  # noqa: E402
from src.physicalai_io import (  # noqa: E402
    FRONT_WIDE,
    PhysicalAIClip,
    enumerate_candidates,
    has_local_files,
)
from src.split_common import coarse_label_for_clip  # noqa: E402

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def allocate_balanced(by_class: dict[str, list[dict]], classes: list[str], target: int,
                      rng: random.Random, per_class_cap: int | None = None) -> tuple[list[dict], dict[str, int]]:
    """Pick ``target`` clips as EVENLY as possible across ``classes`` ("autant de chaque"),
    water-filling: hand out an equal share each round to classes that still have surplus, so a
    scarce class (e.g. stop) takes all it has and its deficit is redistributed to the others."""
    pools = {c: list(by_class[c]) for c in classes}
    for c in pools:
        rng.shuffle(pools[c])
        if per_class_cap is not None and len(pools[c]) > per_class_cap:
            pools[c] = pools[c][:per_class_cap]
    taken = {c: 0 for c in classes}
    remaining = target
    active = [c for c in classes if len(pools[c]) > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        progressed = False
        for c in list(active):
            avail = len(pools[c]) - taken[c]
            add = min(share, avail, remaining)
            if add > 0:
                taken[c] += add
                remaining -= add
                progressed = True
            if taken[c] >= len(pools[c]):
                active.remove(c)
            if remaining <= 0:
                break
        if not progressed:
            break
    selected = [cand for c in classes for cand in pools[c][:taken[c]]]
    return selected, taken


def load_ncore_uuids(ncore_classes_path: Path) -> set[str]:
    """Bare UUIDs already in NCore (from ``ncore_clip_classes.json`` stems like
    ``ncore-pai_<uuid>_clipNNN``)."""
    with open(ncore_classes_path) as f:
        data = json.load(f)
    uuids = set()
    for split_map in data.get("by_split", {}).values():
        for stem in split_map:
            m = _UUID_RE.search(stem)
            if m:
                uuids.add(m.group(0).lower())
    return uuids


def label_one(cand: dict, data_root: str, camera: str) -> tuple[dict, str] | None:
    """Coarse maneuver label for one candidate (pose-only). Returns (cand, label) or None."""
    try:
        clip = PhysicalAIClip(cand["uuid"], data_root, camera_id=camera, chunk=cand["chunk"])
        return cand, coarse_label_for_clip(clip)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] label failed {cand['uuid']}: {repr(e)[:140]}")
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", type=Path, required=True, help="PhysicalAI-AV root (read-only).")
    p.add_argument("--ncore_classes", type=Path, required=True,
                   help="data/ncore_clip_classes.json (dedup source).")
    p.add_argument("--out", type=Path, required=True, help="Output physicalai_split.json.")
    p.add_argument("--camera", type=str, default=FRONT_WIDE)
    p.add_argument("--target_windows", type=int, default=950000,
                   help="New windows to add to train (960k total = NCore + PhysicalAI; ~950k from here).")
    p.add_argument("--windows_per_clip", type=float, default=9.0,
                   help="Measured PhysicalAI yield (139476 mp4 / 15495 clips = 9.0 windows/clip).")
    p.add_argument("--margin", type=float, default=1.05, help="Over-provision factor on the clip budget.")
    p.add_argument("--max_scan", type=int, default=80000,
                   help="Cap on clips labeled (0 = scan all candidates; bounds GPFS cost).")
    p.add_argument("--per_class_cap", type=int, default=None,
                   help="Optional hard cap per maneuver class before balancing.")
    p.add_argument("--restrict_train_split", action="store_true",
                   help="Only use clips whose native PhysicalAI split == 'train'.")
    p.add_argument("--require_local", action="store_true", default=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    target_clips = math.ceil(args.target_windows / args.windows_per_clip * args.margin)
    print(f"[*] target_windows={args.target_windows} / W={args.windows_per_clip} * {args.margin} "
          f"=> target_clips={target_clips}")

    # 1. enumerate candidates
    cands = enumerate_candidates(args.data_root, args.camera)
    print(f"[*] candidates with {args.camera} + egomotion + calib: {len(cands)}")
    if args.restrict_train_split:
        cands = [c for c in cands if c["split"] == "train"]
        print(f"[*] restricted to native train split: {len(cands)}")

    # 2. dedup vs NCore
    ncore_uuids = load_ncore_uuids(args.ncore_classes)
    before = len(cands)
    cands = [c for c in cands if c["uuid"].lower() not in ncore_uuids]
    dedup_dropped = before - len(cands)
    print(f"[*] NCore UUIDs: {len(ncore_uuids)} | dropped {dedup_dropped} candidates as NCore dups")
    assert dedup_dropped > 0, "dedup dropped 0 clips — NCore UUIDs not matching candidate space!"
    assert all(c["uuid"].lower() not in ncore_uuids for c in cands), "NCore leak after dedup"

    # shuffle (seeded) so the scan cap + straight fill are unbiased
    rng = random.Random(args.seed)
    rng.shuffle(cands)

    # 2b. local-presence filter + scan cap
    scan = []
    for c in cands:
        if args.require_local and not has_local_files(args.data_root, c["uuid"], args.camera):
            continue
        scan.append(c)
        if args.max_scan and len(scan) >= args.max_scan:
            break
    print(f"[*] scanning {len(scan)} locally-present candidates (max_scan={args.max_scan})")

    # 3. coarse labels (pose-only, parallel I/O)
    by_class: dict[str, list[dict]] = {c: [] for c in CLASSES}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(label_one, c, str(args.data_root), args.camera) for c in scan]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="coarse labels"):
            res = fut.result()
            if res is not None:
                cand, lab = res
                cand["maneuver"] = lab
                by_class[lab].append(cand)
    print("[*] scanned class counts:", {c: len(by_class[c]) for c in CLASSES})

    # 4. balanced selection across maneuver classes ("autant de chaque")
    selected, taken = allocate_balanced(by_class, CLASSES, target_clips, rng, args.per_class_cap)
    print(f"[*] selected {len(selected)} clips (target {target_clips}); per-class: {taken}")
    short = [c for c in CLASSES if taken[c] < target_clips // len(CLASSES)]
    if short:
        print(f"[info] classes below the even share (scarce in this data, deficit redistributed): {short}")
    if len(selected) < target_clips:
        print(f"[warn] short of target by {target_clips - len(selected)} clips — raise --max_scan "
              f"or run a complementary pass (gate F5).")

    # 5. write split (everything -> train)
    by_clip = {}
    counts: Counter = Counter()
    for c in selected:
        by_clip[f"pai_{c['uuid']}"] = {
            "split": "train", "maneuver": c["maneuver"], "uuid": c["uuid"], "chunk": c["chunk"],
        }
        counts[c["maneuver"]] += 1
    payload = {
        "targets": {"train": len(selected), "val": 0, "test": 0},
        "note": "val/test are NCore-only; all PhysicalAI clips go to train.",
        "seed": args.seed,
        "camera": args.camera,
        "thresholds": thresholds_dict(),
        "selection": {
            "target_windows": args.target_windows,
            "windows_per_clip": args.windows_per_clip,
            "margin": args.margin,
            "target_clips": target_clips,
            "n_candidates": before,
            "dedup_dropped": dedup_dropped,
            "n_scanned": len(scan),
            "n_selected": len(selected),
            "max_scan": args.max_scan,
        },
        "by_clip": by_clip,
        "counts": {"train": dict(counts)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n=== PhysicalAI split -> {args.out} ===")
    print(f"  train N={len(selected)} {dict(counts)}")


if __name__ == "__main__":
    main()
