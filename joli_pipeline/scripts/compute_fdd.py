"""Compute FDD + KID-DINOv2 + MIND-DINOv2 between generated and GT mp4s.

Image-domain analog of cd-FVD using DINOv2 ViT-L/14 as the feature encoder
(1024-d CLS embeddings). Preprocessing matches the standard FD_DINOv2 (dgm-eval):
every frame is squashed to RESOLUTION x RESOLUTION (224x224, anisotropic, NO crop)
with bicubic + antialias, then ImageNet-normalized. This keeps the metric on the
canonical FDD definition — do NOT change RESOLUTION if you want the numbers to mean
"FD_DINOv2". Every frame of every clip contributes one independent sample; real-side
stats and features are cached per (subgroup, resolution) so subsequent runs only pay
the fake side.

Each clip is encoded **once** per run: features are kept in a {stem: array}
dict and sliced per subgroup. Since global = turns ∪ other, this avoids the
~2x re-encoding that a naive per-subgroup loop would do.

Reference: layer6ai-labs/dgm-eval (MIT). FDD is the standard Fréchet formula
||mu1-mu2||^2 + Tr(C1+C2-2*sqrt(C1@C2)) via scipy.linalg.sqrtm. MIND-DINOv2
is the Monge Inception Distance (arXiv:2605.06797) computed on the same
DINOv2 features as the FDD/KID-DINOv2 siblings.

WARNING: real-side caches are keyed by resolution + precision (bf16/fp32), so
changing RESOLUTION or precision auto-bypasses stale caches. But an *in-place*
re-encode of the GT mp4s (same names, new pixels) is NOT detected: delete
cache-dir/{fdd_real_stats,kid_dinov2_real_feats}_*.pkl manually then.

Usage:
    python compute_fdd.py \\
        --fake-mp4-dir <dir of *_generated.mp4> \\
        --real-mp4-dir <dir of scene-*.mp4> \\
        --clip-classes-json <path> --split val \\
        --output-txt <results.txt to append to> \\
        --cache-dir <eval_cache dir for pkl caches> \\
        --half-precision
"""

from _eval_utils import (  # noqa: I001 -- must precede torch
    frechet_distance, match_size, mu_cov, safe_ratio, setup_determinism,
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
import torch.nn.functional as F
from _video_io import read_all_frames  # decord-preferred, imageio fallback
from torch.utils.data import DataLoader, Dataset

RESOLUTION = 224  # standard FD_DINOv2 input: every frame squashed to 224x224 (= 16x14)
FAKE_SUFFIX = "_generated"
MAX_FRAMES = None
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class AllFramesVideoDataset(Dataset):
    """List of mp4 paths -> __getitem__(i) returns (stem, (N_i, C, res, res)) tuple,
    ImageNet-normalized. Every frame is squashed to res x res (anisotropic, no crop)
    to match the standard FD_DINOv2 preprocessing. N_i = full clip length or the requested prefix (no offset,
    no stride). Stem is the FAKE_SUFFIX-stripped basename so real/fake share a key."""

    def __init__(self, paths: list[pathlib.Path], res: int = RESOLUTION,
                 max_frames: int | None = None) -> None:
        self.paths = list(paths)
        self.res = res
        self.max_frames = max_frames
        self._mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[str, torch.Tensor]:
        path = self.paths[i]
        stem = path.stem.removesuffix(FAKE_SUFFIX)
        # num_threads=1: 1:1 worker-to-core mapping at num_workers=8 (avoids
        # decord default ~4 threads/worker oversubscription on 8-CPU jobs).
        frames = read_all_frames(path)  # (N, H, W, C) uint8
        if self.max_frames is not None:
            frames = frames[:self.max_frames]
        v = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # (N, C, H, W)
        # Squash each frame to res x res (anisotropic, NO crop), matching dgm-eval's
        # TF.Resize((224,224), BICUBIC). antialias is essential: real GT is 1600x900
        # and generated is 768x448, both heavily DOWNSCALED to 224 (without it they
        # alias differently). clamp(0,1): bicubic overshoots (negative lobes) on a
        # float input — PIL's uint8 path clips implicitly, so match it before normalize.
        v = F.interpolate(v, size=(self.res, self.res), mode="bicubic",
                          align_corners=False, antialias=True).clamp_(0, 1)
        return stem, (v - self._mean) / self._std  # stem, (N, C, res, res)


def make_loader(paths: list[pathlib.Path], num_workers: int) -> DataLoader:
    return DataLoader(
        AllFramesVideoDataset(paths, max_frames=MAX_FRAMES),
        batch_size=None,  # one (stem, clip) tuple per iter; intra-clip batching done on GPU
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,  # enables async H2D in encode_clips' .to(non_blocking=True)
    )


def list_fake_stems(fake_dir: pathlib.Path, suffix: str = FAKE_SUFFIX) -> set[str]:
    return {p.stem.removesuffix(suffix) for p in fake_dir.glob(f"*{suffix}.mp4")}


def load_dinov2(device: str, half_precision: bool) -> torch.nn.Module:
    # Offline-safe load — the eval workers (cluster GPUs) have flaky/no GitHub access:
    #   (1) point torch.hub at a repo+weights cache bundled under eval_cache/torch_hub/
    #       (available on the workers) unless TORCH_HOME/TORCH_HUB is set;
    #   (2) pin the ref ("...:main") so torch.hub does NOT urlopen github.com to detect the
    #       default branch — that probe runs in _parse_repo_info, ignores skip_validation,
    #       and 504s when GitHub is down (the exact failure we hit);
    #   (3) skip_validation=True + force_reload=False so a present cache is used as-is, no
    #       network. Pre-warm the cache on an online box (git clone the repo into
    #       <cache>/hub/facebookresearch_dinov2_main + curl the *_pretrain.pth from
    #       dl.fbaipublicfiles.com into <cache>/hub/checkpoints/).
    if not os.environ.get("TORCH_HOME") and not os.environ.get("TORCH_HUB"):
        bundled = pathlib.Path(__file__).resolve().parents[1] / "eval_cache" / "torch_hub"
        if (bundled / "hub" / "facebookresearch_dinov2_main" / "hubconf.py").exists():
            torch.hub.set_dir(str(bundled / "hub"))
    model = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitl14",
                           pretrained=True, trust_repo=True, skip_validation=True,
                           force_reload=False)
    model.eval().to(device)
    if half_precision:
        model = model.to(dtype=torch.bfloat16)
    return model


@torch.inference_mode()
def encode_clips(model: torch.nn.Module, paths: list[pathlib.Path], device: str,
                 batch_size: int, num_workers: int, half_precision: bool,
                 label: str) -> dict[str, np.ndarray]:
    """Encode every frame of every clip once. Returns {stem: (N, 1024) np.ndarray}."""
    feats_by_stem: dict[str, np.ndarray] = {}
    loader = make_loader(paths, num_workers)
    n_clips = len(loader)
    dtype = torch.bfloat16 if half_precision else torch.float32
    for i, (stem, clip) in enumerate(loader):  # clip: (N, C, res, res) float32 on CPU
        chunk_feats: list[torch.Tensor] = []
        for start in range(0, clip.shape[0], batch_size):
            chunk = clip[start:start + batch_size].to(device, dtype=dtype, non_blocking=True)
            f = model(chunk)  # (b, 1024) CLS embedding
            chunk_feats.append(f.float().cpu())
        feats_by_stem[stem] = torch.cat(chunk_feats, 0).numpy()
        if (i + 1) % 20 == 0 or (i + 1) == n_clips:
            print(f"[{label}] {i + 1}/{n_clips} clips encoded", flush=True)
    return feats_by_stem


def stats_from_subset(feats_by_stem: dict[str, np.ndarray],
                      stems: list[str]) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Concat features for the given stems and return (mu, cov, n_frames). None if empty."""
    feats = feats_from_subset(feats_by_stem, stems)
    if feats is None:
        return None
    return feats.mean(0), np.cov(feats, rowvar=False), int(feats.shape[0])


def feats_from_subset(feats_by_stem: dict[str, np.ndarray],
                      stems: list[str]) -> np.ndarray | None:
    """Concat per-clip feature arrays into a single (N_total, D) tensor. None if empty.

    Mirrors stats_from_subset without the (mu, cov) reduction so the raw
    features can be fed to poly_mmd2 for KID-DINOv2.
    """
    arrays = [feats_by_stem[s] for s in stems if s in feats_by_stem]
    if not arrays:
        return None
    return np.concatenate(arrays, axis=0)


def _prec_tag(half_precision: bool) -> str:
    """Cache token for the encode precision. Real and fake MUST share precision:
    bf16 adds ~independent noise that inflates both covariance traces (the cross
    term doesn't see it) → a small upward FD bias that only cancels if it hits
    both sides equally. A fp32-fake-vs-bf16-real mix would be asymmetric, so the
    real-side cache is keyed by precision to make that mistake impossible."""
    return "bf16" if half_precision else "fp32"


def stems_hash(stems: list[str]) -> str:
    """Short stable digest of a subgroup's real-stem set. Embedding it in the
    cache filename prevents cache poisoning: a partial --fake-mp4-dir (e.g. a
    50-clip debug run) restricts the real pool and would otherwise overwrite the
    full-run pkl under an identical {subgroup,res,prec} key. Different stem set ->
    different file; an identical set (full generated run vs reference flow) ->
    same file, so legitimate reuse still hits."""
    return hashlib.sha1("\n".join(sorted(stems)).encode()).hexdigest()[:12]


def cache_path(cache_dir: pathlib.Path, subgroup: str, res: int = RESOLUTION,
               tag: str = "", half_precision: bool = True, shash: str = "") -> pathlib.Path:
    # `res{N}_{prec}` pins the preprocessing; the legacy square-crop `_res{N}_allframes`
    # caches (no precision token) won't be matched, so a RESOLUTION / precision change
    # auto-invalidates instead of silently mixing regimes.
    parts = [x for x in (tag, shash) if x]
    suffix = ("_" + "_".join(parts)) if parts else ""
    prec = _prec_tag(half_precision)
    return cache_dir / f"fdd_real_stats_{subgroup}{suffix}_res{res}_{prec}_allframes.pkl"


def kid_cache_path(cache_dir: pathlib.Path, subgroup: str, res: int = RESOLUTION,
                   tag: str = "", half_precision: bool = True, shash: str = "") -> pathlib.Path:
    """Raw-features cache for KID-DINOv2 — separate file from the FDD stats pkl
    so the existing FDD pkl format is left intact and external readers don't
    need to handle a schema bump."""
    parts = [x for x in (tag, shash) if x]
    suffix = ("_" + "_".join(parts)) if parts else ""
    prec = _prec_tag(half_precision)
    return cache_dir / f"kid_dinov2_real_feats_{subgroup}{suffix}_res{res}_{prec}_allframes.pkl"


def save_stats(path: pathlib.Path, mu: np.ndarray, cov: np.ndarray, n: int) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")   # atomic, cf. save_feats
    with tmp.open("wb") as f:
        pickle.dump({"mu": mu, "cov": cov, "n": n}, f)
    os.replace(tmp, path)


def load_stats(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, int]:
    with path.open("rb") as f:
        d = pickle.load(f)
    return d["mu"], d["cov"], d["n"]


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


# Tolerant of the legacy "=== FDD ===" block (fdd_* lines only), the
# "=== FDD + KID-DINOv2 ===" block, and the new "=== FDD + KID-DINOv2 +
# MIND-DINOv2 ===" block. Lets a single re-run after this PR cleanly replace
# any historical block.
_FDD_BLOCK_RE = re.compile(
    r"\n?={46}\n=== FDD(?: \+ KID-DINOv2(?: \+ MIND-DINOv2)?)? .*?\n={46}\n"
    r"(?:(?:fdd|kid_dinov2|mind_dinov2)_.*\n)+\n?",
)


def write_results_block(output_txt: pathlib.Path,
                        fdd_scores: dict[str, float],
                        kid_scores: dict[str, float],
                        mind_scores: dict[str, float],
                        fdd_ratio: float | None,
                        kid_ratio: float | None,
                        mind_ratio: float | None) -> None:
    """Replace any prior FDD/KID-DINOv2/MIND-DINOv2 block in output_txt with
    the new merged one (idempotent). Lets the script be re-run without
    accumulating duplicates.
    """
    lines = [
        "",
        "==============================================",
        f"=== FDD + KID-DINOv2 + MIND-DINOv2 "
        f"(DINOv2 ViT-L/14, all frames, res={RESOLUTION}) ===",
        "==============================================",
    ]
    for k in ("global", "turns", "other"):
        fv = fdd_scores.get(k)
        kv = kid_scores.get(k)
        mv = mind_scores.get(k)
        fval = "nan" if fv is None else f"{fv:.4f}"
        kval = "nan" if kv is None else f"{kv:.4f}"
        mval = "nan" if mv is None else f"{mv:.4f}"
        lines.append(f"{f'fdd_{k}:':35s}{fval}")
        lines.append(f"{f'kid_dinov2_{k}:':35s}{kval}")
        lines.append(f"{f'mind_dinov2_{k}:':35s}{mval}")
    fr = "nan" if fdd_ratio is None else f"{fdd_ratio:.4f}"
    kr = "nan" if kid_ratio is None else f"{kid_ratio:.4f}"
    mr = "nan" if mind_ratio is None else f"{mind_ratio:.4f}"
    lines.append(f"{'fdd_ratio_turns_other:':35s}{fr}")
    lines.append(f"{'kid_dinov2_ratio_turns_other:':35s}{kr}")
    lines.append(f"{'mind_dinov2_ratio_turns_other:':35s}{mr}")
    lines.append("")
    new_block = "\n".join(lines)
    splice_block(output_txt, _FDD_BLOCK_RE, new_block)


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
                   help="Intra-clip chunk size sent to GPU. Default 32 is comfortable "
                        "at 224x224 (256 patches/frame, ~0.3 GB/sample for ViT-L bf16) "
                        "even on a 16 GB GPU; raise to 128+ on an A100.")
    p.add_argument("--num-workers", type=int, default=8,
                   help="DataLoader workers for parallel mp4 decode + preprocess. "
                        "Default 8 matches a typical 8-CPU job allocation. Reduce "
                        "on smaller allocations to avoid main-process contention.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--half-precision", action="store_true",
                   help="Run DINOv2 in bf16 (cheap at 224; precision is part of the cache key).")
    p.add_argument("--max-frames", type=int)
    args = p.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        p.error("max-frames must be positive")
    return args


def main() -> int:
    global MAX_FRAMES
    setup_determinism()
    args = parse_args()
    MAX_FRAMES = args.max_frames
    if MAX_FRAMES is not None:
        args.cache_dir = args.cache_dir / f"prefix{MAX_FRAMES}"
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

    # The union of all subgroups is global (turns and other partition it), so we only
    # ever need to encode the global set of clips, then slice per subgroup.
    real_all_stems = sorted({s for stems in real_groups.values() for s in stems})
    fake_all_stems = sorted({s for stems in fake_groups.values() for s in stems})
    if not real_all_stems or not fake_all_stems:
        print("[ERROR] no overlap between clips and clip_classes_json", file=sys.stderr)
        return 1

    print(f"[model] loading DINOv2 ViT-L/14 on {args.device} "
          f"(half_precision={args.half_precision})", flush=True)
    model = load_dinov2(args.device, args.half_precision)

    # ── Real side ─────────────────────────────────────────────────────────────
    # Two parallel per-subgroup caches: FDD stats (mu, cov, n) and KID raw
    # features (N_total, 1024). Encode only if EITHER is missing for any
    # non-empty subgroup, then (re)write both from one DINOv2 forward pass.
    fdd_cache_paths = {sg: cache_path(args.cache_dir, sg, tag=cache_tag,
                                      half_precision=args.half_precision,
                                      shash=stems_hash(real_groups[sg])) for sg in real_groups}
    kid_cache_paths = {sg: kid_cache_path(args.cache_dir, sg, tag=cache_tag,
                                          half_precision=args.half_precision,
                                          shash=stems_hash(real_groups[sg])) for sg in real_groups}
    needs_real_encoding = any(
        stems and (not fdd_cache_paths[sg].is_file() or not kid_cache_paths[sg].is_file())
        for sg, stems in real_groups.items()
    )
    real_stats: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    real_features: dict[str, np.ndarray] = {}
    if needs_real_encoding:
        missing = [sg for sg, stems in real_groups.items()
                   if stems and (not fdd_cache_paths[sg].is_file()
                                 or not kid_cache_paths[sg].is_file())]
        print(f"[real] missing caches for {missing}; encoding all real clips once",
              flush=True)
        real_paths = [args.real_mp4_dir / f"{s}.mp4" for s in real_all_stems
                      if (args.real_mp4_dir / f"{s}.mp4").is_file()]
        if not real_paths:
            print(f"[ERROR] no real mp4s under {args.real_mp4_dir} match expected stems",
                  file=sys.stderr)
            return 1
        real_feats_by_stem = encode_clips(model, real_paths, args.device,
                                          args.batch_size, args.num_workers,
                                          args.half_precision, "real")
        for sg, stems in real_groups.items():
            if not stems:
                continue
            feats = feats_from_subset(real_feats_by_stem, stems)
            if feats is None:
                continue
            real_features[sg] = feats
            mu, cov = mu_cov(feats, device=args.device)
            n = int(feats.shape[0])
            real_stats[sg] = (mu, cov, n)
            save_stats(fdd_cache_paths[sg], mu, cov, n)
            save_feats(kid_cache_paths[sg], feats)
            print(f"[{sg}] cached real stats+feats ({n} frames) -> "
                  f"{fdd_cache_paths[sg].name}, {kid_cache_paths[sg].name}", flush=True)
        del real_feats_by_stem
    else:
        for sg, stems in real_groups.items():
            if not stems:
                continue
            real_stats[sg] = load_stats(fdd_cache_paths[sg])
            real_features[sg] = load_feats(kid_cache_paths[sg])
            print(f"[{sg}] loaded cached real stats+feats from "
                  f"{fdd_cache_paths[sg].name}, {kid_cache_paths[sg].name}", flush=True)

    # ── Fake side ─────────────────────────────────────────────────────────────
    # Always re-encoded (no caching: fake mp4s change every run).
    fake_paths = [args.fake_mp4_dir / f"{s}{args.fake_suffix}.mp4" for s in fake_all_stems
                  if (args.fake_mp4_dir / f"{s}{args.fake_suffix}.mp4").is_file()]
    if not fake_paths:
        print(f"[ERROR] no fake mp4s under {args.fake_mp4_dir} match expected stems",
              file=sys.stderr)
        return 1
    print(f"[fake] encoding all fake clips once ({len(fake_paths)} mp4s)", flush=True)
    fake_feats_by_stem = encode_clips(model, fake_paths, args.device, args.batch_size,
                                      args.num_workers, args.half_precision, "fake")

    # ── FDD + KID-DINOv2 + MIND-DINOv2 per subgroup ──────────────────────────
    fdd_scores: dict[str, float] = {}
    kid_scores: dict[str, float] = {}
    mind_scores: dict[str, float] = {}
    for sg in real_groups:
        if not real_groups[sg] or not fake_groups[sg]:
            print(f"[{sg}] empty, skipping", flush=True)
            continue
        if sg not in real_stats or sg not in real_features:
            print(f"[{sg}] missing real cache, skipping", flush=True)
            continue
        fake_feats_sg = feats_from_subset(fake_feats_by_stem, fake_groups[sg])
        if fake_feats_sg is None:
            print(f"[{sg}] no fake features for this subgroup, skipping", flush=True)
            continue
        real_feats_sg = real_features[sg]
        n_r, n_f = real_feats_sg.shape[0], fake_feats_sg.shape[0]
        print(f"[{sg}] real={n_r} frames  fake={n_f} frames", flush=True)
        # Empty-subgroup guard: poly_mmd2 / np.cov / frechet / mind need >= 2 samples.
        if n_r < 2 or n_f < 2:
            print(f"[{sg}] too few samples (n_r={n_r}, n_f={n_f}); all metrics -> NaN",
                  flush=True)
            fdd_scores[sg] = float("nan")
            kid_scores[sg] = float("nan")
            mind_scores[sg] = float("nan")
            continue
        mu_r, cov_r, _ = real_stats[sg]
        mu_f, cov_f = mu_cov(fake_feats_sg, device=args.device)
        fdd_scores[sg] = frechet_distance(mu_r, cov_r, mu_f, cov_f)
        kid_scores[sg] = poly_mmd2(real_feats_sg, fake_feats_sg)
        mind_scores[sg] = mind(real_feats_sg, fake_feats_sg, device=args.device)
        print(f"[{sg}] fdd = {fdd_scores[sg]:.4f}  "
              f"kid_dinov2 = {kid_scores[sg]:.4f}  "
              f"mind_dinov2 = {mind_scores[sg]:.4f}", flush=True)

    fdd_ratio = safe_ratio(fdd_scores["turns"], fdd_scores["other"]) \
        if "turns" in fdd_scores and "other" in fdd_scores else None
    kid_ratio = safe_ratio(kid_scores["turns"], kid_scores["other"]) \
        if "turns" in kid_scores and "other" in kid_scores else None
    mind_ratio = safe_ratio(mind_scores["turns"], mind_scores["other"]) \
        if "turns" in mind_scores and "other" in mind_scores else None

    write_results_block(args.output_txt, fdd_scores, kid_scores, mind_scores,
                        fdd_ratio, kid_ratio, mind_ratio)
    print(f"[done] FDD + KID-DINOv2 + MIND-DINOv2 block written to "
          f"{args.output_txt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
