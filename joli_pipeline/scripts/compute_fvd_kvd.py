"""Compute FVD + KVD-I3D + MIND-I3D between generated and GT mp4s.

Clip-level metrics using the I3D Kinetics-400 torchscript (400-d pooled features)
that stylegan-v shipped, but extracted by this script directly so all three
metrics share one feature pass (no recomputation). Replaces the FVD half of
stylegan-v's `calc_metrics_for_dataset.py` invocation.

T=16 consecutive frames per clip with a deterministic per-clip random offset
(`crc32(seed:stem)`), so real and fake see the same window for a given stem.
Real-side raw features are cached per subgroup so subsequent runs only pay
the fake side.

KVD = single-shot polynomial-kernel MMD² on the full clip-level feature pool
(×1000), matching the convention in stylegan-v's compute_kid.
MIND = Monge Inception Distance (arXiv:2605.06797): sliced 2-Wasserstein²
averaged over 1000 random unit directions, scaled by α = 3·d (paper). Same
I3D features as the FVD/KVD siblings, no extra forward pass.

WARNING: if the GT mp4 set changes (re-encode, add/remove clips), delete
cache-dir/fvdkvd_i3d_real_feats_*.pkl manually before re-running.

Usage:
    python compute_fvd_kvd.py \\
        --fake-mp4-dir <dir of *_generated.mp4> \\
        --real-mp4-dir <dir of scene-*.mp4> \\
        --clip-classes-json <path> --split val \\
        --output-txt <results.txt to append to> \\
        --cache-dir <eval_cache dir for pkl caches>
"""

from _eval_utils import (  # noqa: I001 -- must precede torch
    PairedRandomOffsetVideoDataset, as_hw, frechet_distance, match_size, mu_cov,
    pad_size, res_tag, safe_ratio, setup_determinism, splice_block, subgroup_stems,
)
from _poly_mmd import poly_mmd2
from _sliced_wasserstein import mind

import argparse
import hashlib
import json
import os
import pathlib
import uuid
import pickle
import re
import sys

import numpy as np
import torch
from _video_io import count_frames  # decord-preferred, imageio fallback
from torch.utils.data import DataLoader

# Both are DEFAULTS, overridable from the CLI (--resolution / --sequence-length) and then rebound as
# module globals by main(). The pkl cache key already carries T and res, so two protocols can share a
# cache dir. The only other protocol in use is VISTA's (arXiv:2405.17398), which scores whole 25-frame
# clips instead of a 16-frame window -- see jobs/compute_fvd_vista_protocol.sh.
RESOLUTION = 256       # spatial size of decoded frames; I3D resize=True scales internally to 224
RES_HW = (RESOLUTION, RESOLUTION)  # (H, W): two values keep a landscape frame's field of view
SEQUENCE_LENGTH = 16
MAX_FRAMES = None      # cap each clip to its first N frames; with MAX_FRAMES == SEQUENCE_LENGTH the
                       # paired random offset is forced to 0, i.e. the window is the clip's opening
PRE_HW = None          # map every clip onto the generator's grid first — see _eval_utils.apply_pre_crop
INTERP = "bilinear"    # 'bicubic' matches what the training preprocessing used
GLOBAL_SEED = 42
FAKE_SUFFIX = "_generated"
DEFAULT_CKPT = pathlib.Path(__file__).resolve().parents[1] / "models" / "i3d_torchscript.pt"


def make_loader(mp4_dir: str, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        PairedRandomOffsetVideoDataset(
            mp4_dir, t=SEQUENCE_LENGTH, resolution=RES_HW, seed=GLOBAL_SEED,
            max_frames=MAX_FRAMES, pre_hw=PRE_HW, interp=INTERP,
        ),
        batch_size=batch_size, num_workers=num_workers, shuffle=False,
    )


def list_fake_stems(fake_dir: pathlib.Path, suffix: str = FAKE_SUFFIX) -> set[str]:
    return {p.stem.removesuffix(suffix) for p in fake_dir.glob(f"*{suffix}.mp4")}


def load_i3d(ckpt_path: pathlib.Path, device: str) -> torch.nn.Module:
    if not ckpt_path.is_file():
        raise SystemExit(
            f"[ERROR] missing I3D torchscript: {ckpt_path}\n"
            f"        the stylegan-v project ships this file at "
            f"stylegan-v/i3d_torchscript.pt; symlink or copy it to {ckpt_path}."
        )
    return torch.jit.load(str(ckpt_path)).eval().to(device)


@torch.inference_mode()
def encode_dir(model: torch.nn.Module, mp4_dir: pathlib.Path, device: str,
               batch_size: int, num_workers: int,
               label: str,
               allowed_stems: set[str] | None = None,
               ) -> tuple[dict[str, np.ndarray], list[str]]:
    """Encode each mp4 in `mp4_dir` to a 400-d I3D feature vector.

    Uses a DataLoader with `num_workers` parallel CPU decoders so mp4 decode
    overlaps with GPU forward (essential at the new batch sizes — 128 clips
    decoded serially before each forward would starve the GPU). Clips with
    fewer than SEQUENCE_LENGTH frames are pre-filtered via a quick metadata
    probe (decord.len() reads headers only, ~ms per file), because the
    DataLoader workers would otherwise crash on RuntimeError mid-iteration.

    If `allowed_stems` is given, only clips whose (suffix-stripped) stem is in
    the set are encoded — used by the train-vs-val reference flow to encode just
    the size-matched train subset instead of the whole directory.

    Returns ({stem: (400,) ndarray}, [skipped_stem, ...]).
    """
    feats_by_stem: dict[str, np.ndarray] = {}
    skipped: list[str] = []
    ds = PairedRandomOffsetVideoDataset(
        str(mp4_dir), t=SEQUENCE_LENGTH, resolution=RES_HW, seed=GLOBAL_SEED,
        max_frames=MAX_FRAMES, pre_hw=PRE_HW, interp=INTERP,
    )
    if allowed_stems is not None:
        ds.paths = [p for p in ds.paths
                    if p.stem.removesuffix(FAKE_SUFFIX) in allowed_stems]

    # Pre-filter short clips. Serial metadata probe is cheap (~ms/file vs.
    # the multi-second forward batches we're trying to keep busy).
    valid_paths: list[pathlib.Path] = []
    for p in ds.paths:
        stem = p.stem.removesuffix(FAKE_SUFFIX)
        try:
            n_avail = count_frames(p)
            if MAX_FRAMES is not None:
                n_avail = min(n_avail, MAX_FRAMES)
            if n_avail >= SEQUENCE_LENGTH:
                valid_paths.append(p)
            else:
                print(f"[{label}] skip {p.name}: < {SEQUENCE_LENGTH} frames", flush=True)
                skipped.append(stem)
        except Exception as e:
            print(f"[{label}] skip {p.name}: probe failed: {e}", flush=True)
            skipped.append(stem)

    if not valid_paths:
        return feats_by_stem, skipped

    ds.paths = valid_paths
    n = len(valid_paths)
    print(f"[{label}] {n} valid clips, {len(skipped)} skipped; "
          f"encoding with batch_size={batch_size}, num_workers={num_workers}",
          flush=True)

    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=False,
        pin_memory=True,
    )

    processed = 0
    for batch in loader:
        videos = batch["video"]                                         # (B, C, T, H, W)
        B = videos.shape[0]
        # shuffle=False → DataLoader iterates ds in order, so indices [processed,
        # processed+B) map directly to valid_paths entries.
        stems = [valid_paths[processed + k].stem.removesuffix(FAKE_SUFFIX)
                 for k in range(B)]
        x = videos.to(device, non_blocking=True) * 255.0                # I3D wants [0, 255]
        feats = model(x, rescale=True, resize=True, return_features=True)
        feats = feats.float().cpu().numpy()
        for stem, f in zip(stems, feats):
            feats_by_stem[stem] = f
        processed += B
        if processed % (batch_size * 4) < batch_size or processed == n:
            print(f"[{label}] {processed}/{n} clips encoded", flush=True)

    return feats_by_stem, skipped


def feats_from_subset(feats_by_stem: dict[str, np.ndarray],
                      stems: list[str]) -> np.ndarray | None:
    arrays = [feats_by_stem[s] for s in stems if s in feats_by_stem]
    if not arrays:
        return None
    return np.stack(arrays, axis=0)


def stems_hash(stems: list[str]) -> str:
    """Short stable digest of a subgroup's real-stem set. Embedding it in the
    cache filename prevents cache poisoning: a partial --fake-mp4-dir (e.g. a
    50-clip debug run) restricts the real pool and would otherwise overwrite the
    full-run pkl under an identical {subgroup,T,res,seed} key. Different stem set
    -> different file; an identical set (full generated run vs reference flow) ->
    same file, so legitimate reuse still hits."""
    return hashlib.sha1("\n".join(sorted(stems)).encode()).hexdigest()[:12]


def cache_path(cache_dir: pathlib.Path, subgroup: str,
               t: int | None = None, hw: tuple[int, int] | None = None,
               seed: int = GLOBAL_SEED, tag: str = "", shash: str = "") -> pathlib.Path:
    # Resolved at CALL time, not at def time, so a --sequence-length / --resolution / --max-frames
    # override reaches the cache key too (otherwise two protocols would share one pkl).
    t = SEQUENCE_LENGTH if t is None else t
    hw = RES_HW if hw is None else hw
    parts = [x for x in (tag, shash) if x]
    suffix = ("_" + "_".join(parts)) if parts else ""
    cap = "" if MAX_FRAMES is None else f"_f{MAX_FRAMES}"
    pre = "" if PRE_HW is None else f"_pre{res_tag(PRE_HW)}"
    itp = "" if INTERP == "bilinear" else f"_{INTERP}"
    return (cache_dir /
            f"fvdkvd_i3d_real_feats_{subgroup}{suffix}_T{t}_res{res_tag(hw)}{cap}{pre}{itp}_seed{seed}.pkl")


def save_feats(path: pathlib.Path, feats: np.ndarray) -> None:
    # Atomic: several scoring jobs share one cache dir, and two of them starting on a cold cache
    # would otherwise interleave their writes into the SAME pkl and leave it truncated. Both write
    # identical content, so a tmp file plus os.replace makes the loser harmless.
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("wb") as f:
        pickle.dump({"feats": feats.astype(np.float32, copy=False)}, f)
    os.replace(tmp, path)


def load_feats(path: pathlib.Path) -> np.ndarray:
    with path.open("rb") as f:
        return pickle.load(f)["feats"]


# Same legacy stripping helper as compute_fid_kid.py — the old stylegan-v block
# carries both FID and FVD lines, so either new script can be the one that
# scrubs it on first run.
_LEGACY_STYLEGANV_BLOCK_RE = re.compile(
    r"\n?={46}\n FID/FVD for:.*?(?=\n={46}\n=== |\Z)",
    re.DOTALL,
)
_FVD_KVD_BLOCK_RE = re.compile(
    r"\n?={46}\n=== FVD \+ KVD-I3D(?: \+ MIND-I3D)? .*?\n={46}\n"
    r"(?:(?:fvd|kvd_i3d|mind_i3d)_.*\n)+\n?",
)


def write_results_block(output_txt: pathlib.Path,
                        fvd_scores: dict[str, float],
                        kvd_scores: dict[str, float],
                        mind_scores: dict[str, float],
                        fvd_ratio: float | None,
                        kvd_ratio: float | None,
                        mind_ratio: float | None) -> None:
    """Replace any prior FVD/KVD-I3D/MIND-I3D block (and any legacy stylegan-v
    block) in output_txt with the new merged one (idempotent).
    """
    lines = [
        "",
        "==============================================",
        f"=== FVD + KVD-I3D + MIND-I3D "
        f"(I3D Kinetics-400, T={SEQUENCE_LENGTH} consecutive, "
        + ("clip opening" if MAX_FRAMES == SEQUENCE_LENGTH else "paired random offset")
        + (f", first {MAX_FRAMES} frames" if MAX_FRAMES not in (None, SEQUENCE_LENGTH) else "")
        + f", res={res_tag(RES_HW)}"
        + ("" if PRE_HW is None else f", pre-crop {res_tag(PRE_HW)}")
        + f", {INTERP}) ===",
        "==============================================",
    ]
    for k in ("global", "turns", "other"):
        fv = fvd_scores.get(k)
        kv = kvd_scores.get(k)
        mv = mind_scores.get(k)
        fval = "nan" if fv is None else f"{fv:.4f}"
        kval = "nan" if kv is None else f"{kv:.4f}"
        mval = "nan" if mv is None else f"{mv:.4f}"
        lines.append(f"{f'fvd_{k}:':35s}{fval}")
        lines.append(f"{f'kvd_i3d_{k}:':35s}{kval}")
        lines.append(f"{f'mind_i3d_{k}:':35s}{mval}")
    fr = "nan" if fvd_ratio is None else f"{fvd_ratio:.4f}"
    kr = "nan" if kvd_ratio is None else f"{kvd_ratio:.4f}"
    mr = "nan" if mind_ratio is None else f"{mind_ratio:.4f}"
    lines.append(f"{'fvd_ratio_turns_other:':35s}{fr}")
    lines.append(f"{'kvd_i3d_ratio_turns_other:':35s}{kr}")
    lines.append(f"{'mind_i3d_ratio_turns_other:':35s}{mr}")
    lines.append("")
    new_block = "\n".join(lines)

    if output_txt.is_file():
        existing = output_txt.read_text()
        cleaned = _LEGACY_STYLEGANV_BLOCK_RE.sub("", existing)
        if cleaned != existing:
            output_txt.write_text(cleaned)
    splice_block(output_txt, _FVD_KVD_BLOCK_RE, new_block)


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
    p.add_argument("--batch-size", type=int, default=128,
                   help="Clip batch size sent to I3D. Default 128 targets "
                        "~30 GB on A100-40GB (≈0.25 GB/clip empirically). "
                        "Drop to 8 for a 8-16 GB GPU.")
    p.add_argument("--num-workers", type=int, default=8,
                   help="DataLoader workers for parallel mp4 decode. Default 8 "
                        "matches a typical 8-CPU job allocation. Reduce on smaller "
                        "allocations to avoid main-process CPU contention.")
    p.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH,
                   help="Frames per clip fed to I3D. Default 16 (a paired random window). Pass the "
                        "clip length (e.g. 25) to score whole clips, as VISTA's protocol does.")
    p.add_argument("--resolution", type=int, nargs="+", default=[RESOLUTION], metavar="N",
                   help="One value = square centre-crop (default 256, the historical protocol); two "
                        "values = explicit H W. I3D resizes to 224 internally, so feeding 224 224 "
                        "skips one resample. The crop is identical on both sides either way.")
    p.add_argument("--interp", choices=["bilinear", "bicubic"], default="bilinear",
                   help="Resampling kernel, antialiased in both cases. 'bicubic' is what the training "
                        "preprocessing used, so it is the right choice when the GT is resampled onto "
                        "the generator's grid. Default keeps every past number reproducible.")
    p.add_argument("--pre-crop", type=int, nargs=2, default=None, metavar=("H", "W"),
                   help="Map every clip onto this grid BEFORE the metric crop — pass the generator's "
                        "output size (here 448 768) so the GT goes through the same crop training "
                        "applied. See _eval_utils.apply_pre_crop.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Score only the first N frames of every clip. With --sequence-length equal "
                        "to it, the paired random offset is forced to 0, i.e. the window IS the "
                        "clip's opening — how a 57-frame generation is scored on its first 25 "
                        "frames with no re-encode.")
    p.add_argument("--real-pool", choices=["matched", "all"], default="matched",
                   help="matched (default): the real side is restricted to the stems present on the "
                        "fake side. all: every clip in --real-mp4-dir. A Frechet distance compares "
                        "two DISTRIBUTIONS and pairs nothing, so a larger real pool is legitimate "
                        "and better estimated.")
    p.add_argument("--pad-fake-to-real", action="store_true",
                   help="Grow each fake subgroup to its real counterpart's size by resampling WITH "
                        "REPLACEMENT. ⚠ Adds no information: the padded pool keeps the mean, the "
                        "covariance AND the bias of the original sample size, plus resampling "
                        "variance. Provided to show that padding changes nothing.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt-path", type=pathlib.Path, default=DEFAULT_CKPT,
                   help=f"I3D torchscript path. Default: {DEFAULT_CKPT}")
    return p.parse_args()


def main() -> int:
    setup_determinism()
    args = parse_args()
    if args.sequence_length < 9:
        raise SystemExit(
            'I3D requires at least 9 input frames (final temporal pooling kernel=2). '
            'Choose a >=9-frame horizon explicitly; no automatic padding or model change is applied.')
    # Rebind the module defaults so every call-time reader (the dataset, the short-clip filter, the
    # cache key, the results header) sees the requested protocol.
    global SEQUENCE_LENGTH, RES_HW, MAX_FRAMES, PRE_HW, INTERP
    SEQUENCE_LENGTH, RES_HW, MAX_FRAMES = (args.sequence_length, as_hw(args.resolution),
                                           args.max_frames)
    PRE_HW = None if args.pre_crop is None else as_hw(args.pre_crop)
    INTERP = args.interp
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
    if args.global_only and args.pad_fake_to_real:
        print("[ERROR] --pad-fake-to-real re-draws the turns/other subgroups, which --global-only "
              "leaves empty", file=sys.stderr)
        return 1

    fake_stems = list_fake_stems(args.fake_mp4_dir, args.fake_suffix)
    if not fake_stems:
        glob_pat = f"*{args.fake_suffix}.mp4" if args.fake_suffix else "*.mp4"
        print(f"[ERROR] no {glob_pat} in {args.fake_mp4_dir}", file=sys.stderr)
        return 1

    # Subgroup each side independently. In the default generated-vs-val flow both
    # sides share the same (val) mapping and fake stems, so real_groups == fake_groups
    # and the cache tag is empty — behavior is byte-identical to before. In reference
    # mode (fake_split != split) the real (val) and fake (train) sides are subgrouped
    # by their own split, and the fake side is size-matched to the real subgroups.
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
        fake_allowed = set(fake_groups["global"])
    else:
        fake_groups = subgroup_stems(mapping, fake_stems)
        if args.real_pool == "all":
            # A Frechet distance pairs nothing, so the real side may be a superset of what was
            # generated — and a bigger real pool estimates its Gaussian better. The stems hash in
            # the cache key differs from the matched pool's, so the two never share a pkl.
            real_stems = {p.stem for p in args.real_mp4_dir.glob("*.mp4")}
            real_groups = subgroup_stems(mapping, real_stems)
        else:
            real_groups = fake_groups
        cache_tag = ""
        fake_allowed = None

    if args.pad_fake_to_real:
        for sg in ("turns", "other"):
            fake_groups[sg] = pad_size(fake_groups[sg], len(real_groups[sg]), salt=sg)
        fake_groups["global"] = sorted(fake_groups["turns"] + fake_groups["other"])
        print("[pad] fake subgroups resampled WITH REPLACEMENT up to the real sizes — the estimator "
              "still carries the bias of the unpadded sample", flush=True)

    # A reference SMALLER than the pool being scored is never legitimate: --real-pool matched makes
    # them equal, --real-pool all makes real a superset, and the reference/floor flow size-matches the
    # fake side DOWN to real. So real < fake means the reference tree is incomplete — a build still
    # running, or a partial file — and the run would otherwise produce a plausible-looking number
    # from a half-built set. Fail loudly instead.
    if len(real_groups["global"]) < len(fake_groups["global"]):
        print(f"[ERROR] the reference is SMALLER than what is being scored: "
              f"{len(real_groups['global'])} real vs {len(fake_groups['global'])} fake clips.\n"
              f"        --real-mp4-dir {args.real_mp4_dir} looks incomplete (a build still running?).\n"
              f"        Refusing to score: the result would be meaningless.", file=sys.stderr)
        return 1

    print(f"[subgroups] real(global={len(real_groups['global'])} "
          f"turns={len(real_groups['turns'])} other={len(real_groups['other'])}) "
          f"fake(global={len(fake_groups['global'])} "
          f"turns={len(fake_groups['turns'])} other={len(fake_groups['other'])}"
          + (f", {len(set(fake_groups['global']))} distinct" if args.pad_fake_to_real else "")
          + ")", flush=True)

    print(f"[model] loading I3D from {args.ckpt_path}", flush=True)
    model = load_i3d(args.ckpt_path, args.device)

    # ── Real side ─────────────────────────────────────────────────────────────
    # Per-subgroup raw-features cache. Encode only if any non-empty subgroup
    # cache is missing. Re-encodes ALL real clips in args.real_mp4_dir (the
    # DataLoader globs them); subgroup slicing is post-hoc.
    cache_paths = {sg: cache_path(args.cache_dir, sg, tag=cache_tag,
                                  shash=stems_hash(real_groups[sg])) for sg in real_groups}
    needs_real_encoding = any(stems and not cache_paths[sg].is_file()
                              for sg, stems in real_groups.items())
    real_features: dict[str, np.ndarray] = {}
    if needs_real_encoding:
        missing = [sg for sg, stems in real_groups.items()
                   if stems and not cache_paths[sg].is_file()]
        print(f"[real] missing caches for {missing}; encoding all real clips once",
              flush=True)
        real_feats_by_stem, real_skipped = encode_dir(
            model, args.real_mp4_dir, args.device, args.batch_size,
            args.num_workers, "real",
        )
        if not real_feats_by_stem:
            print(f"[ERROR] no real clips successfully encoded under {args.real_mp4_dir}",
                  file=sys.stderr)
            return 1
        for sg, stems in real_groups.items():
            if not stems:
                continue
            feats = feats_from_subset(real_feats_by_stem, stems)
            if feats is None:
                continue
            real_features[sg] = feats
            save_feats(cache_paths[sg], feats)
            print(f"[{sg}] cached real feats ({feats.shape[0]} clips) -> "
                  f"{cache_paths[sg].name}", flush=True)
        del real_feats_by_stem
    else:
        for sg, stems in real_groups.items():
            if not stems:
                continue
            real_features[sg] = load_feats(cache_paths[sg])
            print(f"[{sg}] loaded cached real feats from {cache_paths[sg].name}",
                  flush=True)

    # ── Fake side ─────────────────────────────────────────────────────────────
    print(f"[fake] encoding fake clips from {args.fake_mp4_dir}"
          f"{f' (size-matched subset of {len(fake_allowed)})' if fake_allowed else ''}",
          flush=True)
    fake_feats_by_stem, _ = encode_dir(
        model, args.fake_mp4_dir, args.device, args.batch_size,
        args.num_workers, "fake", allowed_stems=fake_allowed,
    )
    if not fake_feats_by_stem:
        print(f"[ERROR] no fake clips successfully encoded under {args.fake_mp4_dir}",
              file=sys.stderr)
        return 1

    # ── FVD + KVD-I3D + MIND-I3D per subgroup ────────────────────────────────
    fvd_scores: dict[str, float] = {}
    kvd_scores: dict[str, float] = {}
    mind_scores: dict[str, float] = {}
    for sg in real_groups:
        if not real_groups[sg] or not fake_groups[sg]:
            print(f"[{sg}] empty, skipping", flush=True)
            continue
        if sg not in real_features:
            print(f"[{sg}] missing real features, skipping", flush=True)
            continue
        fake_feats_sg = feats_from_subset(fake_feats_by_stem, fake_groups[sg])
        if fake_feats_sg is None:
            print(f"[{sg}] no fake features for this subgroup, skipping", flush=True)
            continue
        real_feats_sg = real_features[sg]
        n_r, n_f = real_feats_sg.shape[0], fake_feats_sg.shape[0]
        print(f"[{sg}] real={n_r} clips  fake={n_f} clips", flush=True)
        if n_r < 2 or n_f < 2:
            print(f"[{sg}] too few clips (n_r={n_r}, n_f={n_f}); all metrics -> NaN",
                  flush=True)
            fvd_scores[sg] = float("nan")
            kvd_scores[sg] = float("nan")
            mind_scores[sg] = float("nan")
            continue
        # mu_cov honors args.device explicitly (default 'cuda'). For I3D's small
        # clip-level pool (n~500, d=400) the GPU overhead is a few ms — well below
        # the I/O bottleneck — so we don't bother special-casing.
        mu_r, cov_r = mu_cov(real_feats_sg, device=args.device)
        mu_f, cov_f = mu_cov(fake_feats_sg, device=args.device)
        fvd_scores[sg] = frechet_distance(mu_r, cov_r, mu_f, cov_f)
        kvd_scores[sg] = poly_mmd2(real_feats_sg, fake_feats_sg)
        mind_scores[sg] = mind(real_feats_sg, fake_feats_sg, device=args.device)
        print(f"[{sg}] fvd = {fvd_scores[sg]:.4f}  "
              f"kvd_i3d = {kvd_scores[sg]:.4f}  "
              f"mind_i3d = {mind_scores[sg]:.4f}", flush=True)

    fvd_ratio = safe_ratio(fvd_scores["turns"], fvd_scores["other"]) \
        if "turns" in fvd_scores and "other" in fvd_scores else None
    kvd_ratio = safe_ratio(kvd_scores["turns"], kvd_scores["other"]) \
        if "turns" in kvd_scores and "other" in kvd_scores else None
    mind_ratio = safe_ratio(mind_scores["turns"], mind_scores["other"]) \
        if "turns" in mind_scores and "other" in mind_scores else None

    write_results_block(args.output_txt, fvd_scores, kvd_scores, mind_scores,
                        fvd_ratio, kvd_ratio, mind_ratio)
    print(f"[done] FVD + KVD-I3D + MIND-I3D block written to "
          f"{args.output_txt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
