"""Compute cd-FVD + KVD-VideoMAE + MIND-VideoMAE between generated and GT mp4s.

Adds a cd-FVD/KVD/MIND block to a results.txt produced by jobs/compute_fvd.sh,
alongside the I3D-based FVD. Computes global + turns + other subgroups,
caches the real-side stats per (subgroup, T, res, seed) to a pkl so
subsequent runs only pay the fake-side cost. All three metrics share one
VideoMAE-v2 forward pass (no extra inference).

MIND = Monge Inception Distance (arXiv:2605.06797): sliced 2-Wasserstein²
averaged over 1000 random unit directions, scaled by α = 3·d (paper).

WARNING: if the GT mp4 set changes (re-encode, add/remove clips) at equal
hyperparams, delete cache-dir/cdfvd_real_stats_*.pkl manually before re-running.

Usage:
    python compute_cd_fvd.py \\
        --fake-mp4-dir <dir of *_generated.mp4> \\
        --real-mp4-dir <dir of scene-*.mp4> \\
        --clip-classes-json <path> --split val \\
        --output-txt <results.txt to append to> \\
        --cache-dir <eval_cache dir for pkl caches>
"""

from _eval_utils import (  # noqa: I001 -- must precede torch
    PairedRandomOffsetVideoDataset, match_size, safe_ratio, setup_determinism,
    splice_block, subgroup_stems,
)
from _poly_mmd import poly_mmd2
from _sliced_wasserstein import mind

import argparse
import json
import os
import pathlib
import uuid
import re
import sys
import tempfile

import torch

# cd-fvd 0.1.1 calls torch.load without weights_only=False, which fails on torch>=2.6
# (default flipped to True). The checkpoint is downloaded from the package's own
# trusted URL, so disabling the restriction is safe here.
_orig_torch_load = torch.load
def _torch_load_compat(*a, **kw):  # noqa: ANN001, ANN202
    kw.setdefault("weights_only", False)
    return _orig_torch_load(*a, **kw)
torch.load = _torch_load_compat

from cdfvd import fvd  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

RESOLUTION = 224
SEQUENCE_LENGTH = 16
GLOBAL_SEED = 42
FAKE_SUFFIX = "_generated"
MAX_FRAMES = None
PRE_HW = None
INTERP = "bilinear"


def make_loader(mp4_dir: str, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        PairedRandomOffsetVideoDataset(
            mp4_dir, t=SEQUENCE_LENGTH, resolution=RESOLUTION, seed=GLOBAL_SEED,
            max_frames=MAX_FRAMES, pre_hw=PRE_HW, interp=INTERP,
        ),
        batch_size=batch_size, num_workers=num_workers, shuffle=False,
        pin_memory=True,  # cdfvd's internal .to(device) benefits from async H2D
    )


def cache_path(cache_dir: pathlib.Path, subgroup: str,
               t: int = SEQUENCE_LENGTH, res: int = RESOLUTION,
               seed: int = GLOBAL_SEED, tag: str = "") -> pathlib.Path:
    # `_v2` invalidates the pre-KVD caches that stored only (mu, cov); the v2
    # caches additionally hold raw VideoMAE-v2 features (via compute_feats=True)
    # which KVD-VideoMAE consumes. First run after this change pays one extra
    # real-side encoding pass per subgroup; subsequent runs are fully cached.
    suffix = f"_{tag}" if tag else ""
    return cache_dir / f"cdfvd_real_stats_{subgroup}{suffix}_T{t}_res{res}_seed{seed}_v2.pkl"


def link_clips(src_dir: pathlib.Path, clip_stems: list[str], suffix: str,
               dst_dir: pathlib.Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for stem in clip_stems:
        src = src_dir / f"{stem}{suffix}.mp4"
        if src.is_file():
            (dst_dir / src.name).symlink_to(src.resolve())
            n += 1
    return n


def list_fake_stems(fake_dir: pathlib.Path, suffix: str = FAKE_SUFFIX) -> set[str]:
    return {p.stem.removesuffix(suffix) for p in fake_dir.glob(f"*{suffix}.mp4")}


def run_one(subgroup: str, real_dir: pathlib.Path, fake_dir: pathlib.Path,
            args: argparse.Namespace, tag: str = "") -> tuple[float, float, float]:
    """Returns (cdfvd_score, kvd_videomae_score, mind_videomae_score).
    All three computed from the same VideoMAE-v2 features (no extra forward pass)."""
    # compute_feats=True flips capture_all=True on both real_stats/fake_stats
    # so .get_all() returns the raw (N_clips, D) feature tensor needed by KVD/MIND.
    ev = fvd.cdfvd(
        model="videomae", n_real="full", n_fake="full",
        ckpt_path=args.ckpt_path, seed=GLOBAL_SEED, device=args.device,
        half_precision=args.half_precision, compute_feats=True,
    )
    pkl = cache_path(args.cache_dir, subgroup, t=SEQUENCE_LENGTH, tag=tag)
    if pkl.is_file():
        print(f"[{subgroup}] loading cached real stats+feats from {pkl.name}", flush=True)
        ev.load_real_stats(str(pkl))
    else:
        print(f"[{subgroup}] computing real stats+feats from {real_dir}", flush=True)
        ev.compute_real_stats(make_loader(str(real_dir), args.batch_size, args.num_workers))
        # Atomic (cf. compute_fid_kid.save_feats): cd-fvd writes the pkl itself, so it goes to a
        # tmp name first and is renamed into place, which keeps a concurrent job from reading half.
        _tmp = pkl.with_name(f".{pkl.name}.{uuid.uuid4().hex}.tmp")
        ev.save_real_stats(str(_tmp))
        os.replace(_tmp, pkl)
        print(f"[{subgroup}] cached -> {pkl.name}", flush=True)
    print(f"[{subgroup}] computing fake stats+feats from {fake_dir}", flush=True)
    ev.compute_fake_stats(make_loader(str(fake_dir), args.batch_size, args.num_workers))
    cdfvd_score = float(ev.compute_fvd_from_stats())

    real_x = ev.real_stats.get_all()
    fake_x = ev.fake_stats.get_all()
    if real_x.shape[0] < 2 or fake_x.shape[0] < 2:
        print(f"[{subgroup}] too few clips for KVD/MIND (n_real={real_x.shape[0]}, "
              f"n_fake={fake_x.shape[0]}); kvd_videomae & mind_videomae -> NaN",
              flush=True)
        return cdfvd_score, float("nan"), float("nan")
    kvd_score = poly_mmd2(real_x, fake_x)
    mind_score = mind(real_x, fake_x, device=args.device)
    return cdfvd_score, kvd_score, mind_score


# Tolerant of the legacy "=== cd-FVD ===" block (cdfvd_* lines only), the
# "=== cd-FVD + KVD-VideoMAE ===" merged block, and the new
# "=== cd-FVD + KVD-VideoMAE + MIND-VideoMAE ===" merged block. Lets a single
# re-run after this PR cleanly replace any historical block.
_CDFVD_BLOCK_RE = re.compile(
    r"\n?={46}\n=== cd-FVD(?: \+ KVD-VideoMAE(?: \+ MIND-VideoMAE)?)? .*?\n={46}\n"
    r"(?:(?:cdfvd|kvd_videomae|mind_videomae)_.*\n)+\n?",
)


def write_results_block(output_txt: pathlib.Path,
                        cdfvd_scores: dict[str, float],
                        kvd_scores: dict[str, float],
                        mind_scores: dict[str, float],
                        cdfvd_ratio: float | None,
                        kvd_ratio: float | None,
                        mind_ratio: float | None) -> None:
    """Replace any prior cd-FVD/KVD-VideoMAE/MIND-VideoMAE block in output_txt
    with the new merged one (idempotent). Lets the script be re-run via
    `compute_fvd.sh --only-cd-fvd` without accumulating duplicates.
    """
    lines = [
        "",
        "==============================================",
        f"=== cd-FVD + KVD-VideoMAE + MIND-VideoMAE "
        f"(VideoMAE-v2, T={SEQUENCE_LENGTH} consecutive, "
        f"paired random offset, res={RESOLUTION}, max_frames={MAX_FRAMES}, "
        f"pre_crop={PRE_HW}, interp={INTERP}) ===",
        "==============================================",
    ]
    for k in ("global", "turns", "other"):
        cv = cdfvd_scores.get(k)
        kv = kvd_scores.get(k)
        mv = mind_scores.get(k)
        cval = "nan" if cv is None else f"{cv:.4f}"
        kval = "nan" if kv is None else f"{kv:.4f}"
        mval = "nan" if mv is None else f"{mv:.4f}"
        lines.append(f"{f'cdfvd_{k}:':35s}{cval}")
        lines.append(f"{f'kvd_videomae_{k}:':35s}{kval}")
        lines.append(f"{f'mind_videomae_{k}:':35s}{mval}")
    cr = "nan" if cdfvd_ratio is None else f"{cdfvd_ratio:.4f}"
    kr = "nan" if kvd_ratio is None else f"{kvd_ratio:.4f}"
    mr = "nan" if mind_ratio is None else f"{mind_ratio:.4f}"
    lines.append(f"{'cdfvd_ratio_turns_other:':35s}{cr}")
    lines.append(f"{'kvd_videomae_ratio_turns_other:':35s}{kr}")
    lines.append(f"{'mind_videomae_ratio_turns_other:':35s}{mr}")
    lines.append("")
    new_block = "\n".join(lines)
    splice_block(output_txt, _CDFVD_BLOCK_RE, new_block)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fake-mp4-dir", type=pathlib.Path, required=True)
    p.add_argument("--real-mp4-dir", type=pathlib.Path, required=True)
    p.add_argument("--clip-classes-json", type=pathlib.Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--fake-split", default=None,
                   help="clip_classes split for the fake side. Defaults to --split "
                        "(generated-vs-val). Set to e.g. 'train' for the train-vs-val "
                        "reference: each side is subgrouped by its own split and the "
                        "fake (train) side is size-matched to the real (val) subgroups.")
    p.add_argument("--fake-suffix", default=FAKE_SUFFIX,
                   help=f"Filename suffix identifying fake clips (default {FAKE_SUFFIX!r}). "
                        f"Pass '' for raw dataset clips (e.g. train scene-*.mp4).")
    p.add_argument("--global-only", action="store_true",
                   help="Train-vs-val reference WITHOUT the manoeuvre split (OpenDV floor): only the "
                        "global subgroup is scored, turns/other are written as nan, and the fake "
                        "(train) side needs no class labels -- its clips are taken as they are, "
                        "size-matched to the real global set. Requires --fake-split.")
    p.add_argument("--output-txt", type=pathlib.Path, required=True)
    p.add_argument("--cache-dir", type=pathlib.Path, required=True)
    p.add_argument("--batch-size", type=int, default=32,
                   help="Clip batch size sent to VideoMAE-v2. Default 32 targets "
                        "~30 GB on A100-40GB (vit_g hybrid bf16 is heavier per "
                        "sample than ViT-L). Drop to 8-16 for a 16 GB GPU.")
    p.add_argument("--num-workers", type=int, default=8,
                   help="DataLoader workers for parallel mp4 decode (forwarded to "
                        "cdfvd). Default 8 matches a typical 8-CPU job allocation. "
                        "Reduce on smaller allocations to avoid contention.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--half-precision", action="store_true")
    p.add_argument(
        "--ckpt-path", type=str, default=None,
        help="VideoMAE-v2 vit_g_hybrid_pt_1200e_ssv2_ft.pth path. "
             "Default downloads from cd-fvd's URL (currently broken: bucket gone).",
    )
    p.add_argument("--sequence-length", type=int, default=16)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--pre-crop", type=int, nargs=2)
    p.add_argument("--interp", choices=["bilinear", "bicubic"], default="bilinear")
    args = p.parse_args()
    if args.sequence_length < 2 or (args.max_frames is not None and args.max_frames < args.sequence_length):
        p.error("VideoMAE requires >=2 frames and max-frames >= sequence-length")
    return args


def main() -> int:
    global SEQUENCE_LENGTH, MAX_FRAMES, PRE_HW, INTERP
    setup_determinism()
    args = parse_args()
    SEQUENCE_LENGTH, MAX_FRAMES = args.sequence_length, args.max_frames
    PRE_HW, INTERP = args.pre_crop, args.interp
    if MAX_FRAMES is not None or PRE_HW is not None or INTERP != "bilinear":
        crop = "x".join(map(str, PRE_HW)) if PRE_HW else "none"
        args.cache_dir = args.cache_dir / f"prefix{MAX_FRAMES}_pre{crop}_{INTERP}"
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    with args.clip_classes_json.open() as f:
        payload = json.load(f)
    fake_split = args.fake_split or args.split
    reference = fake_split != args.split
    by_split = payload.get("by_split", {})
    mapping = by_split.get(args.split, {})
    if not mapping:
        print(f"[ERROR] no clips for split={args.split!r} in {args.clip_classes_json}",
              file=sys.stderr)
        return 1
    fake_mapping = by_split.get(fake_split, {})
    if args.global_only and not reference:
        print("[ERROR] --global-only is only defined for the train-vs-val reference (--fake-split)",
              file=sys.stderr)
        return 1
    if not fake_mapping and not args.global_only:
        print(f"[ERROR] no clips for fake split={fake_split!r} in {args.clip_classes_json}",
              file=sys.stderr)
        return 1

    fake_stems = list_fake_stems(args.fake_mp4_dir, args.fake_suffix)
    if not fake_stems:
        glob_pat = f"*{args.fake_suffix}.mp4" if args.fake_suffix else "*.mp4"
        print(f"[ERROR] no {glob_pat} in {args.fake_mp4_dir}", file=sys.stderr)
        return 1

    # Subgroup each side independently. Default flow: both sides share the (val)
    # mapping + fake stems → real_groups == fake_groups, empty cache tag, behavior
    # unchanged. Reference flow (fake_split != split): val and train subgrouped by
    # their own split; train (fake) size-matched to the val (real) subgroups.
    if reference:
        real_stems = {p.stem for p in args.real_mp4_dir.glob("*.mp4")}
        real_groups = subgroup_stems(mapping, real_stems)
        if args.global_only:
            # No manoeuvre split (OpenDV floor, user decision 2026-09-10): the train clips carry no
            # class label, so they form the global set as they are, size-matched to the real one.
            # The real global set is the one generated runs are scored against, so its caches are
            # reused; turns/other stay empty, are skipped, and come out as nan.
            real_groups = {"global": real_groups["global"], "turns": [], "other": []}
            fake_groups = {"global": match_size(sorted(fake_stems), len(real_groups["global"]),
                                                salt="global"),
                           "turns": [], "other": []}
        else:
            fake_groups = subgroup_stems(fake_mapping, fake_stems)
            fake_groups["turns"] = match_size(fake_groups["turns"],
                                              len(real_groups["turns"]), salt="turns")
            fake_groups["other"] = match_size(fake_groups["other"],
                                              len(real_groups["other"]), salt="other")
            fake_groups["global"] = sorted(set(fake_groups["turns"]) | set(fake_groups["other"]))
        # Real side is the val split in both the generated and reference flows, and
        # generated runs compare against the full val set — so the cached val features
        # are the same pool. Reuse the untagged caches (empty tag) instead of recomputing.
        cache_tag = ""
    else:
        real_groups = fake_groups = subgroup_stems(mapping, fake_stems)
        cache_tag = ""

    print(f"[subgroups] real(global={len(real_groups['global'])} "
          f"turns={len(real_groups['turns'])} other={len(real_groups['other'])}) "
          f"fake(global={len(fake_groups['global'])} "
          f"turns={len(fake_groups['turns'])} other={len(fake_groups['other'])})", flush=True)

    cdfvd_scores: dict[str, float] = {}
    kvd_scores: dict[str, float] = {}
    mind_scores: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="cdfvd_links_") as td:
        td = pathlib.Path(td)
        for subgroup in real_groups:
            if not real_groups[subgroup] or not fake_groups[subgroup]:
                print(f"[{subgroup}] empty, skipping", flush=True)
                continue
            real_link = td / f"real_{subgroup}"
            fake_link = td / f"fake_{subgroup}"
            n_real = link_clips(args.real_mp4_dir, real_groups[subgroup], "", real_link)
            n_fake = link_clips(args.fake_mp4_dir, fake_groups[subgroup], args.fake_suffix, fake_link)
            print(f"[{subgroup}] real={n_real} fake={n_fake}", flush=True)
            if n_real == 0 or n_fake == 0:
                print(f"[{subgroup}] missing one side, skipping", flush=True)
                continue
            cdfvd_scores[subgroup], kvd_scores[subgroup], mind_scores[subgroup] = run_one(
                subgroup, real_link, fake_link, args, tag=cache_tag,
            )
            print(f"[{subgroup}] cdfvd = {cdfvd_scores[subgroup]:.4f}  "
                  f"kvd_videomae = {kvd_scores[subgroup]:.4f}  "
                  f"mind_videomae = {mind_scores[subgroup]:.4f}", flush=True)

    cdfvd_ratio = safe_ratio(cdfvd_scores["turns"], cdfvd_scores["other"]) \
        if "turns" in cdfvd_scores and "other" in cdfvd_scores else None
    kvd_ratio = safe_ratio(kvd_scores["turns"], kvd_scores["other"]) \
        if "turns" in kvd_scores and "other" in kvd_scores else None
    mind_ratio = safe_ratio(mind_scores["turns"], mind_scores["other"]) \
        if "turns" in mind_scores and "other" in mind_scores else None

    write_results_block(args.output_txt, cdfvd_scores, kvd_scores, mind_scores,
                        cdfvd_ratio, kvd_ratio, mind_ratio)
    print(f"[done] cd-FVD + KVD-VideoMAE + MIND-VideoMAE block appended to "
          f"{args.output_txt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
