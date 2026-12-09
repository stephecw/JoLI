"""Shared helpers for joli_pipeline eval metric scripts.

Centralizes utilities that previously lived in duplicate inside both
compute_fdd.py and compute_cd_fvd.py, and are also reused by the
new compute_fid_kid.py and compute_fvd_kvd.py.

Importing this module must happen BEFORE the first `import torch` in
the calling script, because the module-top side effect below sets
`CUBLAS_WORKSPACE_CONFIG` — PyTorch reads it at the cuBLAS init point,
so a later setting has no effect. As long as each script's first import
is from `_eval_utils`, the constraint is satisfied automatically: this
module sets the env var before it imports torch itself, and Python's
import cache makes any subsequent `import torch` a no-op.
"""

import os
import tempfile

# Must run before any `import torch`, in this module or its transitive callers.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def _shorten_tmpdir_for_multiprocessing() -> None:
    """Keep the temp directory short enough for a DataLoader worker's Unix socket.

    A DataLoader with num_workers > 0 sends its tensors to the parent through a
    multiprocessing queue. Under torch's default `file_descriptor` sharing strategy
    each worker hands over the shared-memory file descriptor via a Unix domain
    socket that multiprocessing opens at

        $TMPDIR/pymp-XXXXXXXX/listener-XXXXXXXX

    A Unix socket path cannot exceed 107 bytes (sizeof sockaddr_un.sun_path - 1,
    fixed by the Linux ABI), and that template already spends 32 of them, so TMPDIR
    itself must fit in 75 characters. Past that the bind fails with
    `OSError: AF_UNIX path too long` — raised inside the queue's feeder THREAD, so
    nothing propagates to the main loop: the script does not crash, it HANGS
    forever waiting for batches that will never arrive, holding whatever lock it
    took. That is how three of the seven iREPA runs stalled on 2026-09-09.

    Switching to the `file_system` strategy does not help: `torch_shm_manager`
    binds its own socket under the same directory and fails the same way. The only
    fix is a shorter directory, so redirect there — but only when the configured one
    is actually too long, so a normal run is untouched.

    Everything large these scripts write goes to --cache-dir or --output-txt, never
    to TMPDIR, so the redirection costs nothing: what lands there is a zero-byte
    socket.
    """
    sun_path_max = 107                                    # Linux ABI, not a guess
    template = len("/pymp-XXXXXXXX") + len("/listener-XXXXXXXX")
    budget = sun_path_max - template                      # 75
    current = tempfile.gettempdir()
    if len(current) <= budget:
        return
    short = f"/tmp/ltxv-eval-{os.getuid()}"
    try:
        os.makedirs(short, mode=0o700, exist_ok=True)
        probe = tempfile.mkdtemp(prefix="pymp-", dir=short)
        os.rmdir(probe)
    except OSError as exc:
        # Fail loud rather than hang later on a socket nobody will explain.
        raise RuntimeError(
            f"TMPDIR is {len(current)} characters ({current!r}), over the {budget} a "
            f"DataLoader worker's Unix socket allows, and the short fallback {short!r} "
            f"is unusable ({exc}). Re-run with a shorter TMPDIR."
        ) from exc
    os.environ["TMPDIR"] = short          # read by torch_shm_manager, spawned later
    tempfile.tempdir = short              # read by multiprocessing in this process
    print(f"[tmpdir] {current!r} is {len(current)} characters, over the {budget} a "
          f"DataLoader worker's Unix socket allows — using {short!r} instead.")


_shorten_tmpdir_for_multiprocessing()

import math
import pathlib
import re
import zlib

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from _video_io import count_frames, read_frames_at  # decord-preferred, imageio fallback
from torch.utils.data import Dataset


SEQUENCE_LENGTH = 16
DEFAULT_PAIRED_RESOLUTION = 224
DEFAULT_PAIRED_SEED = 42
FAKE_SUFFIX = "_generated"


def as_hw(res) -> tuple[int, int]:
    """Normalise a --resolution argument to (height, width).

    One value = a square crop (the historical behaviour); two = an explicit (H, W), which keeps a
    landscape frame's field of view instead of centre-cropping most of it away.
    """
    if isinstance(res, int):
        return res, res
    vals = list(res)
    if len(vals) == 1:
        return int(vals[0]), int(vals[0])
    if len(vals) == 2:
        return int(vals[0]), int(vals[1])
    raise ValueError(f"--resolution takes 1 (square) or 2 (H W) values, got {vals}")


def res_tag(hw: tuple[int, int]) -> str:
    """Cache-key fragment for a resolution. Square stays a bare int so every pkl cached before
    rectangular support was added still hits."""
    h, w = hw
    return str(h) if h == w else f"{h}x{w}"


def resize_crop_cover(v: torch.Tensor, hw: tuple[int, int],
                      interp: str = "bilinear") -> torch.Tensor:
    """(T, C, H, W) -> (T, C, h, w): scale to COVER the target, then centre-crop to it.

    Shared by the Inception (all-frames) and I3D (windowed) datasets so the two protocols crop
    identically. With a square target and the default `interp` this is exactly the logic both used
    before, so every previously cached feature and published number stays reproducible.

    ``interp`` is 'bilinear' (historical default) or 'bicubic'. **Bicubic is what the training
    preprocessing used** (`process_videos._resize_and_crop`, InterpolationMode.BICUBIC), so it is the
    right choice whenever the GT is being brought onto the generator's grid: resampling the reference
    with a different kernel than the one that produced the training data leaves a frequency-content
    difference the Fréchet distances read as a distribution gap. Antialiasing is ON in both modes —
    without it a 3.5x downsample aliases badly and the metric measures the aliasing.
    """
    out_h, out_w = hw
    _, _, h, w = v.shape
    if (h, w) == (out_h, out_w):
        return v                      # already on the target grid: don't resample for nothing
    s = max(out_h / h, out_w / w)
    # max(..., out_*) guards the float edge where h*s lands a hair under the target and ceil would
    # leave nothing to crop.
    v = F.interpolate(v, size=(max(math.ceil(h * s), out_h), max(math.ceil(w * s), out_w)),
                      mode=interp, align_corners=False, antialias=True)
    _, _, h2, w2 = v.shape
    top, left = (h2 - out_h) // 2, (w2 - out_w) // 2
    return v[:, :, top:top + out_h, left:left + out_w]


def apply_pre_crop(v: torch.Tensor, pre_hw: tuple[int, int] | None,
                   interp: str = "bilinear") -> torch.Tensor:
    """Map a clip onto the generator's own grid before the metric crop.

    ⚠ Load-bearing whenever the real and generated clips have DIFFERENT aspect ratios. Our GT is
    1600x900 (1.778) while the model outputs 768x448 (1.714) — and that 768x448 is itself already a
    centre crop the training preprocessing applied (`process_videos._resize_and_crop`), dropping 3.5 %
    of the width. Sending both straight to a metric crop of a THIRD aspect ratio then keeps a
    different field of view on each side, and every frame is compared slightly misaligned.

    Measured on the i2v anchor frame, which should be little more than a VAE round-trip of the GT:
    PSNR 24.6 dB without this pre-crop, 34.9 dB with it, on 12/12 clips. A square metric crop happens
    to be immune (both sides keep 900 vs 900.5 px of original width, agreeing to 0.06 %), which is why
    the project's historical 256-square numbers are unaffected; a rectangular one is not.
    """
    return v if pre_hw is None else resize_crop_cover(v, pre_hw, interp)


def pad_size(stems: list[str], target_n: int, salt: str = "", seed: int = 42) -> list[str]:
    """Deterministically grow `stems` UP to `target_n` by drawing WITH REPLACEMENT (no-op if longer).

    The mirror of `match_size`, for when the generated pool is smaller than the real one and the
    caller wants the two nominally equal.

    ⚠ It adds NO information. The padded pool's empirical mean and covariance are those of the
    original stems, so the Fréchet estimator keeps the bias of the ORIGINAL sample size while the
    formula counts `target_n` — and the resampling draw adds variance on top. A Fréchet distance does
    not pair its two sides, so unequal pools are already legitimate; use this to SHOW that padding
    changes nothing, never to claim a larger sample.
    """
    stems = sorted(stems)
    if not stems or len(stems) >= target_n:
        return stems
    rng = np.random.default_rng(zlib.crc32(f"pad:{seed}:{salt}".encode()))
    extra = rng.choice(len(stems), size=target_n - len(stems), replace=True).tolist()
    return stems + [stems[i] for i in extra]


def setup_determinism() -> None:
    """Set the runtime deterministic flags on torch / cuDNN.

    Call once near the top of each script. The `CUBLAS_WORKSPACE_CONFIG`
    env var has already been set as a side effect of importing this
    module; this function adds:

      - `torch.use_deterministic_algorithms(True, warn_only=True)` — some
        ops have no deterministic implementation; `warn_only` keeps the
        run going and surfaces the offender in stderr.
      - `torch.backends.cudnn.deterministic = True`
      - `torch.backends.cudnn.benchmark = False`

    On rare hosts the env var alone is insufficient (e.g. older CUDA
    runtimes); the warnings emitted here will name the offending op.
    """
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PairedRandomOffsetVideoDataset(Dataset):
    """mp4 folder -> {'video': (C, T, H, W) float32 in [0, 1]}.

    16 consecutive frames with a per-clip random offset, deterministic from
    `crc32(seed:clip_stem)` after stripping any `_generated` suffix. Same
    clip name on real and fake side -> same offset by construction.
    """

    def __init__(self, mp4_dir: str, t: int = SEQUENCE_LENGTH,
                 resolution: int = DEFAULT_PAIRED_RESOLUTION,
                 seed: int = DEFAULT_PAIRED_SEED,
                 max_frames: int | None = None,
                 pre_hw: tuple[int, int] | None = None,
                 interp: str = "bilinear") -> None:
        self.paths = sorted(pathlib.Path(mp4_dir).glob("*.mp4"))
        self.t, self.hw, self.seed = t, as_hw(resolution), seed
        self.pre_hw = pre_hw          # see apply_pre_crop
        self.interp = interp
        # Cap each clip to its first `max_frames`. With max_frames == t the offset below is forced to
        # 0, i.e. the window is the clip's opening — which is what a fixed-horizon protocol wants,
        # and what makes a 57-frame generation scorable on its first 25 frames with no re-encode.
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        path = self.paths[i]
        # num_threads=1: each DataLoader worker decodes single-threaded so
        # num_workers ≈ CPU count gives a 1:1 thread-to-core mapping. Decord's
        # default (~4 threads) over-subscribes at num_workers=8 on an 8-CPU job.
        n = count_frames(path)
        if self.max_frames is not None:
            n = min(n, self.max_frames)
        if n < self.t:
            raise RuntimeError(f"clip {path.name} has only {n} frames, need {self.t}")
        stem = path.stem.removesuffix(FAKE_SUFFIX)
        seed = zlib.crc32(f"{self.seed}:{stem}".encode())
        start = int(np.random.default_rng(seed).integers(0, n - self.t + 1))
        idx = list(range(start, start + self.t))
        frames = read_frames_at(path, idx)                                # (T, H, W, C) uint8
        v = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)
        v = resize_crop_cover(apply_pre_crop(v, self.pre_hw, self.interp), self.hw, self.interp)
        return {"video": v.permute(1, 0, 2, 3).contiguous()}              # (C, T, H, W)


def subgroup_stems(mapping: dict[str, str], stems: set[str]) -> dict[str, list[str]]:
    """Return {subgroup: [clip_stem,...]} intersected with `stems` so both sides match.

    'turns' = turn_left + turn_right; 'other' = everything else.
    'global' = full union; used for partitioned per-metric scoring.

    `stems` is the set of clip stems available on one side (fake OR real). In the
    default generated-vs-val flow the same fake stems feed both sides; in
    train-vs-val reference mode each side passes its own split's mapping and its
    own available stems, so the two sides are subgrouped independently.
    """
    turns_classes = {"turn_left", "turn_right"}
    global_, turns, other = [], [], []
    for stem, cls in mapping.items():
        if stem not in stems:
            continue
        global_.append(stem)
        (turns if cls in turns_classes else other).append(stem)
    return {"global": sorted(global_), "turns": sorted(turns), "other": sorted(other)}


def match_size(stems: list[str], target_n: int, salt: str = "", seed: int = 42) -> list[str]:
    """Deterministically subsample `stems` down to `target_n` (no-op if fewer).

    Used by the train-vs-val reference flow to match each fake (train) subgroup
    to the corresponding real (val) subgroup size, so the Fréchet/MMD estimators
    compare equal-sized pools (these metrics are biased by sample size). The
    fixed seed + per-subgroup `salt` make the draw reproducible and identical
    across the four metric scripts, so all backbones score the same train subset.
    """
    stems = sorted(stems)
    if len(stems) <= target_n:
        return stems
    rng = np.random.default_rng(zlib.crc32(f"{seed}:{salt}".encode()))
    idx = sorted(rng.choice(len(stems), size=target_n, replace=False).tolist())
    return [stems[i] for i in idx]


# Below this d, the GPU H2D transfer + kernel-launch overhead exceeds the
# matmul speedup for the (n, d) → (d, d) covariance compute. Frame-level
# backbones (Inception d=2048, DINOv2 d=1024, VideoMAE d=1408) sit above;
# I3D (d=400) sits below and stays on numpy CPU.
_MU_COV_GPU_DIM_THRESHOLD = 1024


def mu_cov(x: np.ndarray, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and unbiased covariance of (n, d) features.

    Returns (mu, cov) as numpy float64 arrays — same outputs as
    `(x.mean(0), np.cov(x, rowvar=False))` to BLAS-roundoff precision.
    Auto-routes to torch GPU float64 when cuda is available and
    d >= 1024 (frame-level backbones); falls back to numpy otherwise
    (clip-level backbones where transfer overhead dominates).

    On Inception-sized pools (n ~ 1e5, d = 2048) this saves 3–10 s per
    call on the CPU path, with no impact on numeric values vs np.cov.

    Args:
        x: features of shape (n, d), n >= 2.
        device: 'cpu' / 'cuda' / None (auto). None picks GPU when conditions met.

    Returns:
        Tuple (mu, cov) with mu shape (d,) and cov shape (d, d), float64.
    """
    assert x.ndim == 2 and x.shape[0] >= 2, (
        f"mu_cov: expected (n, d) with n>=2, got shape {x.shape}"
    )
    n, d = x.shape
    if device is None:
        device = ("cuda"
                  if (torch.cuda.is_available() and d >= _MU_COV_GPU_DIM_THRESHOLD)
                  else "cpu")
    if device == "cpu":
        return x.mean(0).astype(np.float64, copy=False), np.cov(x, rowvar=False)
    X = torch.as_tensor(x, dtype=torch.float64, device=device)
    mu = X.mean(dim=0)
    centered = X - mu
    cov = (centered.T @ centered) / (n - 1)
    return mu.cpu().numpy(), cov.cpu().numpy()


def frechet_distance(mu_r: np.ndarray, cov_r: np.ndarray,
                     mu_f: np.ndarray, cov_f: np.ndarray) -> float:
    """||mu_r - mu_f||^2 + Tr(cov_r + cov_f - 2*sqrt(cov_r @ cov_f)).

    Falls back to (eps*I)-regularized sqrtm when the bare cov_r @ cov_f
    produces non-finite values (rare; typically a singular cov on tiny pools).
    """
    diff = mu_r - mu_f
    covmean, _ = scipy.linalg.sqrtm(cov_r @ cov_f, disp=False)
    if not np.isfinite(covmean).all():
        eps = 1e-6
        i = np.eye(cov_r.shape[0])
        covmean, _ = scipy.linalg.sqrtm((cov_r + eps * i) @ (cov_f + eps * i), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(cov_r + cov_f - 2 * covmean))


def safe_ratio(numerator: float, denominator: float, min_denom: float = 1e-3) -> float:
    """numerator / denominator, or NaN if |denominator| < min_denom.

    Use for *_ratio_turns_other on KID/KVD: the unbiased polynomial-MMD
    estimator can land near zero or slightly negative on degenerate
    subgroups, where division is ill-defined or sign-flipped. NaN is
    clearer than a misleading number. For non-negative Fréchet metrics
    the guard is a no-op in practice.
    """
    if abs(denominator) < min_denom:
        return float("nan")
    return numerator / denominator


def splice_block(output_txt: pathlib.Path, anchor_re: re.Pattern, new_block: str) -> None:
    """Idempotently replace any block matching `anchor_re` in `output_txt`
    with `new_block`. Creates the file if absent. The anchor regex must
    match the entire prior block (header bars + lines + trailing blank).
    """
    existing = output_txt.read_text() if output_txt.is_file() else ""
    stripped = anchor_re.sub("", existing)
    output_txt.write_text(stripped + new_block)
