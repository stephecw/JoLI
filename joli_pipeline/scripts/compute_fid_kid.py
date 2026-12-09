"""Compute FID + KID-Inception + MIND-Inception between generated and GT mp4s.

Frame-level metrics using the Inception-v3 torchscript (2048-d pool features)
that stylegan-v shipped, but extracted by this script directly so all three
metrics share one feature pass (no recomputation). Replaces the FID half of
stylegan-v's `calc_metrics_for_dataset.py` invocation.

Every frame of every clip contributes one sample to all three metrics.
Real-side raw features are cached per subgroup so subsequent runs only pay
the fake side.

KID = single-shot polynomial-kernel MMD² on the full feature pool (×1000),
matching the convention in mbinkowski/MMD-GAN and stylegan-v's compute_kid.
MIND = Monge Inception Distance (arXiv:2605.06797): sliced 2-Wasserstein²
averaged over 1000 random unit directions, scaled by α = 3·d (paper).

WARNING: if the GT mp4 set changes (re-encode, add/remove clips), delete
cache-dir/fidkid_inception_real_feats_*.pkl manually before re-running.

Usage:
    python compute_fid_kid.py \\
        --fake-mp4-dir <dir of *_generated.mp4> \\
        --real-mp4-dir <dir of scene-*.mp4> \\
        --clip-classes-json <path> --split val \\
        --output-txt <results.txt to append to> \\
        --cache-dir <eval_cache dir for pkl caches>
"""

from _eval_utils import (  # noqa: I001 -- must precede torch
    apply_pre_crop, as_hw, frechet_distance, match_size, mu_cov, pad_size, res_tag,
    resize_crop_cover, safe_ratio, setup_determinism,
    splice_block, subgroup_stems,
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
from _video_io import read_all_frames  # decord-preferred, imageio fallback
from torch.utils.data import DataLoader, Dataset

# DEFAULTS, overridable from the CLI (--resolution / --max-frames) and rebound as module globals by
# main(). The pkl cache key carries both, so several protocols share one cache dir; a square
# resolution with no frame cap keys exactly as before, so every pkl cached to date still hits.
RESOLUTION = 256  # matches the resolution stylegan-v consumed via the old shell ffmpeg pipeline
RES_HW = (RESOLUTION, RESOLUTION)  # (H, W): two values keep a landscape frame's field of view
MAX_FRAMES = None  # cap each clip to its first N frames (e.g. 25 = VISTA's window on a 57-frame clip)
PRE_HW = None      # map every clip onto the generator's grid first — see _eval_utils.apply_pre_crop
INTERP = "bilinear"  # 'bicubic' matches what the training preprocessing used
FAKE_SUFFIX = "_generated"
DEFAULT_CKPT = pathlib.Path(__file__).resolve().parents[1] / "models" / "inception-2015-12-05.pt"
INCEPTION_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"


class AllFramesInceptionDataset(Dataset):
    """List of mp4 paths -> __getitem__(i) returns (stem, (N_i, C, res, res)) tuple,
    uint8 in [0, 255]. N_i = full clip length. The Inception torchscript handles
    its own internal resize-to-299 and (x-128)/128 normalization, so we keep the
    raw uint8 [0, 255] range on input.
    """

    def __init__(self, paths: list[pathlib.Path], hw: tuple[int, int] | None = None,
                 max_frames: int | None = None) -> None:
        self.paths = list(paths)
        # Resolved at CALL time so a --resolution / --max-frames override reaches the dataset.
        self.hw = hw or RES_HW
        self.max_frames = MAX_FRAMES if max_frames is None else max_frames
        self.pre_hw = PRE_HW

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[str, torch.Tensor]:
        path = self.paths[i]
        stem = path.stem.removesuffix(FAKE_SUFFIX)
        # num_threads=1: each DataLoader worker decodes single-threaded so
        # num_workers ≈ CPU count gives 1:1 thread-to-core mapping. Decord's
        # default (~4 threads) over-subscribes badly at num_workers=8.
        frames = read_all_frames(path)                              # (N, H, W, C) uint8
        if self.max_frames is not None:
            frames = frames[:self.max_frames]
        v = torch.from_numpy(frames).permute(0, 3, 1, 2)            # (N, C, H, W) uint8
        # Resize+crop in float, then quantize back to uint8 to match the dtype
        # the Inception torchscript expects in stylegan-v's pipeline.
        v = resize_crop_cover(apply_pre_crop(v.float(), self.pre_hw, INTERP), self.hw, INTERP)
        return stem, v.clamp(0, 255).to(torch.uint8)


def make_loader(paths: list[pathlib.Path], num_workers: int) -> DataLoader:
    return DataLoader(
        AllFramesInceptionDataset(paths),
        batch_size=None, num_workers=num_workers, shuffle=False,
        pin_memory=True,  # enables async H2D in encode_clips' .to(non_blocking=True)
    )


def list_fake_stems(fake_dir: pathlib.Path, suffix: str = FAKE_SUFFIX) -> set[str]:
    return {p.stem.removesuffix(suffix) for p in fake_dir.glob(f"*{suffix}.mp4")}


def load_inception(ckpt_path: pathlib.Path, device: str) -> torch.nn.Module:
    if not ckpt_path.is_file():
        raise SystemExit(
            f"[ERROR] missing Inception torchscript: {ckpt_path}\n"
            f"        download with:\n"
            f"        curl -fL -o '{ckpt_path}' \\\n"
            f"          '{INCEPTION_URL}'"
        )
    model = torch.jit.load(str(ckpt_path)).eval().to(device)
    return model


@torch.inference_mode()
def encode_clips(model: torch.nn.Module, paths: list[pathlib.Path], device: str,
                 batch_size: int, num_workers: int, label: str) -> dict[str, np.ndarray]:
    """Encode every frame of every clip once. Returns {stem: (N, 2048) np.ndarray}."""
    feats_by_stem: dict[str, np.ndarray] = {}
    loader = make_loader(paths, num_workers)
    n_clips = len(loader)
    for i, (stem, clip) in enumerate(loader):  # clip: (N, C, res, res) uint8 on CPU
        chunk_feats: list[torch.Tensor] = []
        for start in range(0, clip.shape[0], batch_size):
            chunk = clip[start:start + batch_size].to(device, non_blocking=True)
            f = model(chunk, return_features=True)  # (b, 2048) float32
            chunk_feats.append(f.float().cpu())
        feats_by_stem[stem] = torch.cat(chunk_feats, 0).numpy()
        if (i + 1) % 20 == 0 or (i + 1) == n_clips:
            print(f"[{label}] {i + 1}/{n_clips} clips encoded", flush=True)
    return feats_by_stem


def feats_from_subset(feats_by_stem: dict[str, np.ndarray],
                      stems: list[str]) -> np.ndarray | None:
    arrays = [feats_by_stem[s] for s in stems if s in feats_by_stem]
    if not arrays:
        return None
    return np.concatenate(arrays, axis=0)


def stems_hash(stems: list[str]) -> str:
    """Short stable digest of a subgroup's real-stem set. Embedding it in the
    cache filename prevents cache poisoning: a partial --fake-mp4-dir (e.g. a
    50-clip debug run) restricts the real pool and would otherwise overwrite the
    full-run pkl under an identical {subgroup,res} key. Different stem set ->
    different file; an identical set (full generated run vs reference flow) ->
    same file, so legitimate reuse still hits."""
    return hashlib.sha1("\n".join(sorted(stems)).encode()).hexdigest()[:12]


def cache_path(cache_dir: pathlib.Path, subgroup: str,
               hw: tuple[int, int] | None = None, tag: str = "", shash: str = "") -> pathlib.Path:
    # Resolved at CALL time so a --resolution / --max-frames override reaches the cache key too.
    hw = RES_HW if hw is None else hw
    parts = [t for t in (tag, shash) if t]
    suffix = ("_" + "_".join(parts)) if parts else ""
    cap = "" if MAX_FRAMES is None else f"_f{MAX_FRAMES}"
    pre = "" if PRE_HW is None else f"_pre{res_tag(PRE_HW)}"
    itp = "" if INTERP == "bilinear" else f"_{INTERP}"
    return (cache_dir /
            f"fidkid_inception_real_feats_{subgroup}{suffix}_res{res_tag(hw)}{cap}{pre}{itp}_allframes.pkl")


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


# Strips the legacy stylegan-v "FID/FVD for: <run>" block AND any prior
# "=== FID + KID-Inception ===" block (with or without the "+ MIND-Inception"
# extension), so a single re-run after this PR cleanly replaces all formats
# with no orphans.
_LEGACY_STYLEGANV_BLOCK_RE = re.compile(
    r"\n?={46}\n FID/FVD for:.*?(?=\n={46}\n=== |\Z)",
    re.DOTALL,
)
_FID_KID_BLOCK_RE = re.compile(
    r"\n?={46}\n=== FID \+ KID-Inception(?: \+ MIND-Inception)? .*?\n={46}\n"
    r"(?:(?:fid|kid_inception|mind_inception)_.*\n)+\n?",
)


def write_results_block(output_txt: pathlib.Path,
                        fid_scores: dict[str, float],
                        kid_scores: dict[str, float],
                        mind_scores: dict[str, float],
                        fid_ratio: float | None,
                        kid_ratio: float | None,
                        mind_ratio: float | None) -> None:
    """Replace any prior FID/KID-Inception/MIND-Inception block (and any
    legacy stylegan-v 'FID/FVD for:' block) in output_txt with the new merged
    one (idempotent).
    """
    lines = [
        "",
        "==============================================",
        f"=== FID + KID-Inception + MIND-Inception (Inception-v3, "
        f"{'all frames' if MAX_FRAMES is None else f'first {MAX_FRAMES} frames'}, "
        f"res={res_tag(RES_HW)}"
        + ("" if PRE_HW is None else f", pre-crop {res_tag(PRE_HW)}")
        + f", {INTERP}) ===",
        "==============================================",
    ]
    for k in ("global", "turns", "other"):
        fv = fid_scores.get(k)
        kv = kid_scores.get(k)
        mv = mind_scores.get(k)
        fval = "nan" if fv is None else f"{fv:.4f}"
        kval = "nan" if kv is None else f"{kv:.4f}"
        mval = "nan" if mv is None else f"{mv:.4f}"
        lines.append(f"{f'fid_{k}:':35s}{fval}")
        lines.append(f"{f'kid_inception_{k}:':35s}{kval}")
        lines.append(f"{f'mind_inception_{k}:':35s}{mval}")
    fr = "nan" if fid_ratio is None else f"{fid_ratio:.4f}"
    kr = "nan" if kid_ratio is None else f"{kid_ratio:.4f}"
    mr = "nan" if mind_ratio is None else f"{mind_ratio:.4f}"
    lines.append(f"{'fid_ratio_turns_other:':35s}{fr}")
    lines.append(f"{'kid_inception_ratio_turns_other:':35s}{kr}")
    lines.append(f"{'mind_inception_ratio_turns_other:':35s}{mr}")
    lines.append("")
    new_block = "\n".join(lines)

    # First, strip any legacy stylegan-v block from `output_txt`. We do this
    # inline rather than through splice_block because it's a one-shot migration
    # (no need to re-anchor on every run after the first).
    if output_txt.is_file():
        existing = output_txt.read_text()
        cleaned = _LEGACY_STYLEGANV_BLOCK_RE.sub("", existing)
        if cleaned != existing:
            output_txt.write_text(cleaned)
    splice_block(output_txt, _FID_KID_BLOCK_RE, new_block)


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
    p.add_argument("--batch-size", type=int, default=512,
                   help="Intra-clip chunk size sent to GPU. Default 512 saturates "
                        "Inception (very light, frame-level, no temporal dim) on "
                        "A100-40GB while staying I/O-bound on decord. Drop to 64 "
                        "for a 8-16 GB GPU.")
    p.add_argument("--num-workers", type=int, default=8,
                   help="DataLoader workers for parallel mp4 decode. Default 8 "
                        "matches a typical 8-CPU job allocation. Reduce on smaller "
                        "allocations to avoid main-process CPU contention.")
    p.add_argument("--resolution", type=int, nargs="+", default=[RESOLUTION], metavar="N",
                   help="One value = square centre-crop (default 256, the historical protocol); two "
                        "values = explicit H W (e.g. 256 448), which keeps the landscape field of "
                        "view instead of cropping most of it away. Inception-v3 resizes to 299 "
                        "internally either way, and the crop is identical on both sides.")
    p.add_argument("--interp", choices=["bilinear", "bicubic"], default="bilinear",
                   help="Resampling kernel, antialiased in both cases. 'bicubic' is what the training "
                        "preprocessing used, so it is the right choice when the GT is resampled onto "
                        "the generator's grid. Default keeps every past number reproducible.")
    p.add_argument("--pre-crop", type=int, nargs=2, default=None, metavar=("H", "W"),
                   help="Map every clip onto this grid BEFORE the metric crop. Load-bearing when the "
                        "real and generated clips have different aspect ratios: pass the generator's "
                        "output size (here 448 768) so the GT goes through the same crop training "
                        "applied. Without it the two sides are compared on different fields of view "
                        "(measured: 24.6 dB vs 34.9 dB on the i2v anchor frame).")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Score only the first N frames of every clip (e.g. 25 = VISTA's window on a "
                        "57-frame generation). Avoids re-encoding a cut copy of the videos.")
    p.add_argument("--real-pool", choices=["matched", "all"], default="matched",
                   help="matched (default): the real side is restricted to the stems present on the "
                        "fake side. all: every clip in --real-mp4-dir. A Frechet distance compares "
                        "two DISTRIBUTIONS and pairs nothing, so a larger real pool is legitimate "
                        "and better estimated — use it when the reference set is bigger than what "
                        "was generated.")
    p.add_argument("--pad-fake-to-real", action="store_true",
                   help="Grow each fake subgroup to its real counterpart's size by resampling WITH "
                        "REPLACEMENT. ⚠ Adds no information: the padded pool keeps the mean, the "
                        "covariance AND the bias of the original sample size, plus resampling "
                        "variance. Provided to show that padding changes nothing, not to claim a "
                        "larger sample.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt-path", type=pathlib.Path, default=DEFAULT_CKPT,
                   help=f"Inception torchscript path. Default: {DEFAULT_CKPT}")
    return p.parse_args()


def main() -> int:
    setup_determinism()
    args = parse_args()
    # Rebind the module defaults so every call-time reader (the dataset, the cache key, the results
    # header) sees the requested protocol.
    global RES_HW, MAX_FRAMES, PRE_HW, INTERP
    RES_HW, MAX_FRAMES = as_hw(args.resolution), args.max_frames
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
        fake_groups = subgroup_stems(mapping, fake_stems)
        if args.real_pool == "all":
            # A Frechet distance pairs nothing, so the real side may be a superset of what was
            # generated — and a bigger real pool estimates its Gaussian better. The stems hash in the
            # cache key differs from the matched pool's, so the two never share a pkl.
            real_stems = {p.stem for p in args.real_mp4_dir.glob("*.mp4")}
            real_groups = subgroup_stems(mapping, real_stems)
        else:
            real_groups = fake_groups
        cache_tag = ""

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

    real_all_stems = sorted({s for stems in real_groups.values() for s in stems})
    fake_all_stems = sorted({s for stems in fake_groups.values() for s in stems})
    if not real_all_stems or not fake_all_stems:
        print("[ERROR] no overlap between clips and clip_classes_json",
              file=sys.stderr)
        return 1

    print(f"[model] loading Inception-v3 from {args.ckpt_path}", flush=True)
    model = load_inception(args.ckpt_path, args.device)

    # ── Real side ─────────────────────────────────────────────────────────────
    # Per-subgroup raw-features cache. Encode only if any non-empty subgroup's
    # cache is missing. Both FID stats and KID features come from the same pkl.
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
        real_paths = [args.real_mp4_dir / f"{s}.mp4" for s in real_all_stems
                      if (args.real_mp4_dir / f"{s}.mp4").is_file()]
        if not real_paths:
            print(f"[ERROR] no real mp4s under {args.real_mp4_dir} match expected stems",
                  file=sys.stderr)
            return 1
        real_feats_by_stem = encode_clips(model, real_paths, args.device,
                                          args.batch_size, args.num_workers, "real")
        for sg, stems in real_groups.items():
            if not stems:
                continue
            feats = feats_from_subset(real_feats_by_stem, stems)
            if feats is None:
                continue
            real_features[sg] = feats
            save_feats(cache_paths[sg], feats)
            print(f"[{sg}] cached real feats ({feats.shape[0]} frames) -> "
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
    fake_paths = [args.fake_mp4_dir / f"{s}{args.fake_suffix}.mp4" for s in fake_all_stems
                  if (args.fake_mp4_dir / f"{s}{args.fake_suffix}.mp4").is_file()]
    if not fake_paths:
        print(f"[ERROR] no fake mp4s under {args.fake_mp4_dir} match expected stems",
              file=sys.stderr)
        return 1
    print(f"[fake] encoding all fake clips once ({len(fake_paths)} mp4s)", flush=True)
    fake_feats_by_stem = encode_clips(model, fake_paths, args.device,
                                      args.batch_size, args.num_workers, "fake")

    # ── FID + KID-Inception + MIND-Inception per subgroup ────────────────────
    fid_scores: dict[str, float] = {}
    kid_scores: dict[str, float] = {}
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
        print(f"[{sg}] real={n_r} frames  fake={n_f} frames", flush=True)
        if n_r < 2 or n_f < 2:
            print(f"[{sg}] too few samples (n_r={n_r}, n_f={n_f}); all metrics -> NaN",
                  flush=True)
            fid_scores[sg] = float("nan")
            kid_scores[sg] = float("nan")
            mind_scores[sg] = float("nan")
            continue
        mu_r, cov_r = mu_cov(real_feats_sg, device=args.device)
        mu_f, cov_f = mu_cov(fake_feats_sg, device=args.device)
        fid_scores[sg] = frechet_distance(mu_r, cov_r, mu_f, cov_f)
        kid_scores[sg] = poly_mmd2(real_feats_sg, fake_feats_sg)
        mind_scores[sg] = mind(real_feats_sg, fake_feats_sg, device=args.device)
        print(f"[{sg}] fid = {fid_scores[sg]:.4f}  "
              f"kid_inception = {kid_scores[sg]:.4f}  "
              f"mind_inception = {mind_scores[sg]:.4f}", flush=True)

    fid_ratio = safe_ratio(fid_scores["turns"], fid_scores["other"]) \
        if "turns" in fid_scores and "other" in fid_scores else None
    kid_ratio = safe_ratio(kid_scores["turns"], kid_scores["other"]) \
        if "turns" in kid_scores and "other" in kid_scores else None
    mind_ratio = safe_ratio(mind_scores["turns"], mind_scores["other"]) \
        if "turns" in mind_scores and "other" in mind_scores else None

    write_results_block(args.output_txt, fid_scores, kid_scores, mind_scores,
                        fid_ratio, kid_ratio, mind_ratio)
    print(f"[done] FID + KID-Inception + MIND-Inception block written to "
          f"{args.output_txt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
