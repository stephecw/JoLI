"""BEV MMD & JSD for LiDAR generation — computed by **RangeLDM's own code**.

X-Drive, UniScene and UniDriveDreamer all report MMD/JSD over BEV occupancy histograms
*"following RangeLDM"*. To land on the same table line, the histogram / JSD / MMD math here
is not re-implemented: ``bev_mmd`` / ``bev_jsd`` / ``point_cloud_to_bev_histogram`` **call
RangeLDM's actual functions** through ``rangeldm_metrics`` (the vendored ``RangeLDM/metrics``
checkout), so the numbers are exactly RangeLDM's by construction. What RangeLDM computes:

  - **BEV histogram** (`point_cloud_to_histogram(160, 100, pc)`): a 100×100 grid over
    [-80,80]×[-80,80] m on (x, y), 1.6 m/cell, counts via ``np.histogramdd``. nuScenes
    depth pre-filter: keep points with ``2.0 < ‖xyz‖ < 90.0`` m (strict, as RangeLDM).
  - **JSD** (``jsd_2d``): sum all per-scan histograms per side → normalize to a PMF →
    ``scipy.spatial.distance.jensenshannon(p.flatten(), q.flatten())`` (the JS *distance*,
    natural-log base; not squared — exactly what RangeLDM reports).
  - **MMD** (``compute_mmd`` + ``gaussian``): each per-scan histogram → PMF (``s/s.sum()``),
    then a Gaussian kernel ``exp(-d²/(2σ²))``, σ=0.5, where **``d = np.linalg.norm(x−y, 2)``
    is the MATRIX 2-norm of the 100×100 histogram difference = its largest singular value
    (SPECTRAL norm), NOT the flattened / Frobenius L2** — this is what RangeLDM's code
    actually does (both its CPU ``gaussian`` and its GPU ``mmd_rbf`` take the matrix 2-norm),
    and Frobenius would be ~5× larger and NOT comparable to their tables.
    ``MMD² = mean k(A,A) + mean k(B,B) − 2·mean k(A,B)`` over ALL pairs (diagonal included).

  **Same range-view pipeline both sides.** How the *point clouds* are obtained is ours: real
  *and* generated clouds are the output of the SAME projection→inversion (`range_image.py`);
  the reference is GT sweeps run through that pipeline (LiDAR-Diffusion toolbox convention).
  Only the histogram+JSD+MMD scoring is delegated to RangeLDM.

**Sample = one nuScenes 2 Hz keyframe.** ``build_keyframe_index`` selects, per clip, the
frames aligned to a true keyframe by **timestamp** (glob the keyframe LiDAR dir per log +
clip time-window) — NOT the ``samples/LIDAR_TOP/`` path prefix, which undercounts badly
because ``extract_nuscenes_lidar.py``'s nearest-sweep assignment only lands a keyframe file
on a fraction of keyframe-time frames. Keyframes are deduped across overlapping clips.

Pure numpy / scipy / glob (no diffusers, no nuscenes-devkit, no GPU) so it imports in
either env and is CPU unit-testable: ``python -m src.lidar_bev_metrics``.
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np

try:  # works under `python -m src.lidar_bev_metrics`
    from . import rangeldm_metrics as _rldm
    from .plucker import entry_stem
    from .range_image import (
        RangeImageConfig,
        build_range_image_tensor,
        filter_points,
        get_ring_lut,
        load_sweep,
        project_sweep,
        range_image_to_points,
        sweep_to_range_tensor,
    )
except ImportError:  # works when `src/` is on sys.path (the eval scripts)
    import rangeldm_metrics as _rldm
    from plucker import entry_stem
    from range_image import (
        RangeImageConfig,
        build_range_image_tensor,
        filter_points,
        get_ring_lut,
        load_sweep,
        project_sweep,
        range_image_to_points,
        sweep_to_range_tensor,
    )

# ---- Locked RangeLDM convention (do NOT change without losing comparability) ----
FIELD_SIZE = 160.0   # BEV extent in metres (full width)  -> grid spans [-80, 80]
BINS = 100           # cells per side -> 100×100, 1.6 m/cell
SIGMA = 0.5          # Gaussian-kernel bandwidth for MMD, on flattened PMF histograms
DEPTH_MIN = 2.0      # nuScenes RangeLDM depth pre-filter (metres)
DEPTH_MAX = 90.0

# Cap on the materialized (b, cq, H, W) float64 pair-difference tensor inside the MMD kernel
# (see _kernel_chunks). Purely a memory/speed knob: the kernel VALUES are independent of the
# split, so changing it never moves a metric.
PAIR_BLOCK_BYTES = 512 * 1024 ** 2

# ---- Chamfer: Genesis region + HERMES squared-averaged CD ----
# We adopt **Genesis' volume** (arXiv:2506.07497, paper text): "within a spatial volume of
# [-51.2, 51.2] m in the horizontal plane and [-3, 5] m in height". The CD *computation* follows
# HERMES' eval code (third_lib/chamfer_dist/evaluation.py ``compute_chamfer_distance`` via chamferdist
# / PyTorch3D): squared, ``0.5·(cd_fwd/N_pred + cd_bwd/N_gt)``. ⚠️ Note the HERMES *code* default
# uses a wider volume [-70,70]×[-4.5,4.5]; we deliberately match Genesis here (CLI to override).
CD_XY_RANGE = 51.2   # |x|, |y| <= 51.2 m   (Genesis; HERMES code uses 70)
CD_Z_MIN = -3.0      #                       (Genesis; HERMES code uses -4.5)
CD_Z_MAX = 5.0       #                       (Genesis; HERMES code uses  4.5)


# --------------------------------------------------------- keyframe selection ---

def _log_prefix(rel_path: str) -> str:
    """nuScenes LiDAR filename -> its log prefix (before ``__LIDAR_TOP__``)."""
    return os.path.basename(rel_path).split("__LIDAR_TOP__")[0]


def _kf_timestamp(basename: str) -> int:
    """``...__LIDAR_TOP__<ts>.pcd.bin`` -> the integer microsecond timestamp."""
    return int(basename.split("__LIDAR_TOP__")[1].split(".pcd")[0])


def build_keyframe_index(entries: list[dict], dataroot, tol_us: float = 6.0e4,
                         classes: dict[str, str] | None = None) -> dict[str, dict]:
    """Select, per unique nuScenes keyframe, the best clip frame to read it from.

    Keyframes are enumerated by TIMESTAMP, not the ``samples/`` path prefix: for each
    clip we glob ``<dataroot>/samples/LIDAR_TOP/<logprefix>__LIDAR_TOP__*.pcd.bin`` and
    keep the files whose encoded timestamp lies within the clip's ``[t0, t_last]`` window
    (± ``tol_us``). Each such keyframe is matched to the clip frame nearest its time.

    A keyframe recurs across overlapping clips; we keep ONE occurrence per keyframe
    basename, chosen by: (1) smallest |dt| bucketed to ~half a frame (so the dt≈0 ties
    every containing clip leaves are collapsed), then (2) the occurrence where the
    keyframe sits **earliest in its clip window** (smallest ``frame_idx`` — closest to the
    clean i2v conditioning ⇒ freshest / least-drifted generation), then (3) ``stem``
    lexicographically for full determinism.

    Args:
        entries: LiDAR-JSON entries (need ``lidar_filenames`` + ``lidar_timestamps``).
        dataroot: nuScenes root containing ``samples/LIDAR_TOP/``.
        tol_us: window slack (default 6e4 µs ≈ half a 10 fps frame).
        classes: optional ``{stem: manoeuvre_class}`` to tag each keyframe's subgroup.

    Returns:
        ``{kf_basename: {kf_relpath, kf_ts, stem, frame_idx, abs_dt_us, cls}}``.
    """
    dataroot = Path(dataroot)
    # ~half-frame bucket so |dt|≈0 across containing clips doesn't spuriously discriminate.
    DT_BUCKET_US = 5.0e4
    glob_cache: dict[str, list[tuple[int, str]]] = {}
    best: dict[str, dict] = {}

    for e in entries:
        fns = e["lidar_filenames"]
        ts = np.asarray(e["lidar_timestamps"], dtype=np.float64)
        if ts.size == 0:
            continue
        stem = entry_stem(e)
        cls = classes.get(stem) if classes else None
        lp = _log_prefix(fns[0])
        if lp not in glob_cache:
            paths = glob.glob(str(dataroot / "samples" / "LIDAR_TOP"
                                  / f"{lp}__LIDAR_TOP__*.pcd.bin"))
            glob_cache[lp] = sorted((_kf_timestamp(os.path.basename(p)),
                                     os.path.basename(p)) for p in paths)
        t0, t1 = float(ts[0]), float(ts[-1])
        for kf_ts, kf_base in glob_cache[lp]:
            if not (t0 - tol_us <= kf_ts <= t1 + tol_us):
                continue
            frame_idx = int(np.argmin(np.abs(ts - kf_ts)))
            abs_dt = float(abs(ts[frame_idx] - kf_ts))
            key = (round(abs_dt / DT_BUCKET_US), frame_idx, stem)
            prev = best.get(kf_base)
            if prev is None or key < prev["_key"]:
                best[kf_base] = {
                    "_key": key,
                    "kf_relpath": f"samples/LIDAR_TOP/{kf_base}",
                    "kf_ts": int(kf_ts),
                    "stem": stem,
                    "frame_idx": frame_idx,
                    "abs_dt_us": abs_dt,
                    "cls": cls,
                }
    for v in best.values():
        v.pop("_key", None)
    return best


# ------------------------------------------------------------ BEV histogram ---

def filter_points_by_depth(pts_xyz: np.ndarray, dmin: float = DEPTH_MIN,
                           dmax: float = DEPTH_MAX) -> np.ndarray:
    """Keep points with ``dmin < ‖xyz‖ < dmax`` (RangeLDM nuScenes filter, STRICT).

    RangeLDM's ``load_point_cloud_xyz_nus`` uses ``np.logical_and(depth>2.0, depth<90.0)``
    — strict inequalities — so we match that exactly.
    """
    if pts_xyz.shape[0] == 0:
        return pts_xyz
    d = np.linalg.norm(pts_xyz[:, :3], axis=1)
    return pts_xyz[(d > dmin) & (d < dmax)]


def point_cloud_to_bev_histogram(pts_xyz: np.ndarray, field_size: float = FIELD_SIZE,
                                 bins: int = BINS) -> np.ndarray:
    """BEV (x, y) occupancy histogram — RangeLDM's ``point_cloud_to_histogram`` itself.

    Even ``bins`` ⇒ symmetric grid over ``[-field_size/2, field_size/2]`` on both axes;
    points outside the grid are dropped by ``np.histogramdd`` (RangeLDM's behaviour).
    """
    return np.asarray(_rldm.point_cloud_to_histogram(field_size, bins, pts_xyz),
                      dtype=np.float64)


# ------------------------------------------------------------- MMD / JSD ---

def bev_mmd(ref_hists: list[np.ndarray], gen_hists: list[np.ndarray],
            sigma: float = SIGMA) -> float:
    """Gaussian-kernel MMD² between two sets of BEV histograms — **RangeLDM's ``compute_mmd``**.

    Delegates verbatim to ``rangeldm_metrics.compute_mmd`` (their ``compute_mmd(ref, gen,
    gaussian, is_hist=True, sigma=sigma)``): each histogram → PMF, Gaussian kernel with the
    spectral (matrix-2) norm of the 2D difference, ``MMD² = mean k(A,A)+mean k(B,B)−2·mean
    k(A,B)`` over all pairs (diagonal included). O(N²) python loop + per-pair numpy SVD —
    faithful but slow; use ``bev_mmd_batched`` for the SAME number at large N.
    """
    return _rldm.compute_mmd(ref_hists, gen_hists, sigma=sigma)


def _pmf_stack_2d(hists: list[np.ndarray]) -> np.ndarray:
    """Stack 2D histograms to ``(n, H, W)``, each normalized to a PMF (``s / s.sum()``)."""
    X = np.stack([h.astype(np.float64) for h in hists], axis=0)
    s = X.sum(axis=(1, 2), keepdims=True)
    s[s == 0] = 1.0
    return X / s


def _power_init(batch_shape, W: int, dtype, device):
    """Deterministic ``(..., W, 1)`` power-iteration start, unit-normalised per pair.

    Ones + a tiny fixed-seed perturbation so the start isn't orthogonal to the top singular
    vector. The perturbation is drawn for the WHOLE ``batch_shape`` at once and sliced by the
    Q-chunk loop in :func:`_kernel_chunks`, so each pair's start — hence every kernel value —
    is independent of how the pair grid is split.
    """
    import torch
    g = torch.Generator(device=device).manual_seed(0)
    v = torch.ones(*batch_shape, W, 1, dtype=dtype, device=device)
    v = v + 0.01 * torch.randn(v.shape, dtype=dtype, device=device, generator=g)
    return v / v.norm(dim=-2, keepdim=True).clamp_min(1e-30)


def _batched_spectral_norm(diff, method: str, power_iters: int, v0=None):
    """Largest singular value of each matrix in ``diff`` (..., H, W).

    ``method='svd'``   → exact via ``torch.linalg.svdvals`` — but batched SVD of millions of
    tiny (100×100) matrices SERIALISES badly (slow even on GPU: cuSOLVER doesn't parallelise
    small-matrix SVD), so it is the bottleneck at N in the thousands.
    ``method='power'`` → batched power iteration on ``AᵀA`` (largest eigenvalue → σ_max), i.e.
    pure batched mat-vecs, GPU-native, no SVD → orders of magnitude faster. Converges to the
    true σ_max (self-test: |ΔMMD| < 1e-6 vs svd/RangeLDM). Deterministic ones-init + a tiny
    fixed-seed perturbation so the start isn't orthogonal to the top singular vector.

    ``v0`` overrides that start (see :func:`_power_init`); ``None`` builds it for ``diff``'s
    own batch shape, which is what a single un-split block would use.
    """
    import torch
    if method == "svd":
        return torch.linalg.svdvals(diff)[..., 0]
    At = diff.transpose(-1, -2)
    W = diff.shape[-1]
    v = _power_init(diff.shape[:-2], W, diff.dtype, diff.device) if v0 is None else v0
    s = diff.new_zeros(*diff.shape[:-2], 1, 1)
    for _ in range(power_iters):
        u = diff @ v                                            # (..., H, 1)
        u = u / u.norm(dim=-2, keepdim=True).clamp_min(1e-30)
        w = At @ u                                              # (..., W, 1)
        s = w.norm(dim=-2, keepdim=True)                        # σ_max estimate
        v = w / s.clamp_min(1e-30)
    return s.squeeze(-1).squeeze(-1)


def _kernel_chunks(P, Q, inv: float, device: str, chunk: int, method: str, power_iters: int):
    """Yield ``(i, k)``: the (b, m) Gaussian-kernel block for rows ``P[i:i+chunk]`` against all ``Q``.

    Batched torch equivalent of RangeLDM's ``gaussian`` kernel (``np.linalg.norm(x−y, 2)`` =
    largest singular value). float64 to match their numpy path; diagonal included; batched
    over rows of ``P`` to bound memory. ``method`` picks svd (exact) or power (fast).

    The pair grid is split on BOTH axes: the materialized ``(b, cq, H, W)`` difference tensor is
    capped at :data:`PAIR_BLOCK_BYTES` instead of growing with the reference-set size. At the
    locked standard (``--n_ref 5000``, 100×100 float64 histograms) a P-only split at ``chunk=16``
    would allocate 6.4 GB in one go; the yielded ``(b, m)`` kernel block itself is only ~0.6 MB.
    The per-pair power-iteration start is drawn for the full ``(b, m)`` grid and sliced, so the
    kernel values do NOT depend on ``cq``.

    The single place the kernel is evaluated: every consumer below reduces THESE blocks, in this
    order, so any two of them agree bit-for-bit on a shared pair.
    """
    import torch
    Pt = torch.as_tensor(P, dtype=torch.float64, device=device)
    Qt = torch.as_tensor(Q, dtype=torch.float64, device=device)
    m = Qt.shape[0]
    H, W = Qt.shape[-2], Qt.shape[-1]
    per_pair = H * W * 8                                        # float64 difference matrix
    cq = max(1, min(m, PAIR_BLOCK_BYTES // max(1, chunk * per_pair)))
    for i in range(0, Pt.shape[0], chunk):
        Pi = Pt[i:i + chunk]
        b = Pi.shape[0]
        # Drawn for the FULL (b, m) grid, then sliced -> cq-independent (see _power_init).
        v0 = None if method == "svd" else _power_init((b, m), W, Pt.dtype, device)
        d = Pt.new_empty(b, m)                                  # (b, m) spectral norms
        for j in range(0, m, cq):
            diff = Pi.unsqueeze(1) - Qt[j:j + cq].unsqueeze(0)  # (b, cq, H, W)
            d[:, j:j + cq] = _batched_spectral_norm(
                diff, method, power_iters, None if v0 is None else v0[:, j:j + cq])
        yield i, torch.exp(-d * d * inv)


def _mean_spectral_kernel(P, Q, inv: float, device: str = "cpu", chunk: int = 16,
                          method: str = "svd", power_iters: int = 200) -> float:
    """Mean over ALL (i, j) pairs of ``exp(-d²·inv)`` with ``d`` = spectral norm of ``P_i−Q_j``."""
    total, count = 0.0, 0
    for _, k in _kernel_chunks(P, Q, inv, device, chunk, method, power_iters):
        total += float(k.sum().item())
        count += k.numel()
    return total / count


def _ref_kernel_means(A, inv: float, labels, device: str = "cpu", chunk: int = 16,
                      method: str = "svd", power_iters: int = 200) -> tuple[float, float, float, float]:
    """ONE ref↔ref pass -> ``(mean over all pairs, mean over a×a, over b×b, over a×b)``.

    The self-floor's halves are subsets of the reference set, so its three discrepancy terms are
    sub-blocks of the very Gram the MMD's ``k(ref, ref)`` term already sweeps. Accumulating them
    alongside the full-set sum makes the floor's kernel work free (1.0 ref pass instead of 1.75)
    without ever materializing the n×n matrix — at n≈6k reference keyframes that would be ~290 MB.

    ``labels`` is ``(n,)``: 0 = floor half *a*, 1 = floor half *b*, 2 = held out (odd n drops one).
    """
    import torch
    lab = torch.as_tensor(np.asarray(labels), device=device)
    ca, cb = lab == 0, lab == 1
    total, count = 0.0, 0
    s_aa = s_bb = s_ab = 0.0
    for i, k in _kernel_chunks(A, A, inv, device, chunk, method, power_iters):
        total += float(k.sum().item())
        count += k.numel()
        ra, rb = ca[i:i + k.shape[0]], cb[i:i + k.shape[0]]
        s_aa += float(k[ra][:, ca].sum().item())
        s_bb += float(k[rb][:, cb].sum().item())
        s_ab += float(k[ra][:, cb].sum().item())
    half2 = float(int(ca.sum()) ** 2)
    return total / count, s_aa / half2, s_bb / half2, s_ab / half2


def bev_mmd_batched(ref_hists: list[np.ndarray], gen_hists: list[np.ndarray],
                    sigma: float = SIGMA, device: str | None = None, chunk: int = 16,
                    method: str = "svd", power_iters: int = 200) -> float:
    """Same MMD² as ``bev_mmd`` (RangeLDM), computed with a batched torch spectral kernel.

    Matches RangeLDM's ``compute_mmd`` (self-test: svd |Δ|≈0, power |Δ|<1e-6 vs their code)
    but O(N²) vectorized instead of a python loop of numpy SVDs. ``method='power'`` (batched
    power iteration, no SVD) is the fast GPU path — svd serialises on millions of tiny
    matrices. ``device`` defaults to CUDA when available, else CPU.
    """
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    A = _pmf_stack_2d(ref_hists)
    B = _pmf_stack_2d(gen_hists)
    inv = 1.0 / (2.0 * sigma * sigma)
    kAA = _mean_spectral_kernel(A, A, inv, device, chunk, method, power_iters)
    kBB = _mean_spectral_kernel(B, B, inv, device, chunk, method, power_iters)
    kAB = _mean_spectral_kernel(A, B, inv, device, chunk, method, power_iters)
    return kAA + kBB - 2.0 * kAB


def _sum_hists(hists: list[np.ndarray]) -> np.ndarray:
    """Flattened float64 sum of a list of histograms, accumulated in place (O(1) extra memory)."""
    acc = np.zeros(hists[0].size, dtype=np.float64)
    for h in hists:
        acc += h.reshape(-1)
    return acc


def bev_jsd(ref_hists: list[np.ndarray], gen_hists: list[np.ndarray]) -> float:
    """Jensen-Shannon distance between the AGGREGATE BEV distributions — **RangeLDM ``jsd_2d``**.

    Sum all histograms per side, normalize each aggregate to a PMF, then hand the two PMFs to
    RangeLDM's ``jsd_2d`` (``scipy`` JS *distance*, natural-log base) — exactly their
    ``calculate_jsd_nus`` aggregation.

    The aggregate is accumulated in place rather than stacked-then-summed: at the locked
    ``--n_ref 5000`` the stack would allocate 5000 × 10⁴ × 8 B = 400 MB per side just to produce
    a 10⁴-element vector. Only the summation order changes (float64 rounding), and BEV
    histograms are integer counts, so the float64 accumulator is exact either way.
    """
    p = _sum_hists(ref_hists)
    q = _sum_hists(gen_hists)
    p = p / p.sum()
    q = q / q.sum()
    return _rldm.jsd_2d(p, q)


def _assert_comparable(ref_hists, gen_hists, sigma: float, allow_nonstandard: bool) -> None:
    """The bins/σ comparability guard shared by every public scoring entry point."""
    if allow_nonstandard:
        return
    bad = [h.shape for h in (*ref_hists, *gen_hists) if h.shape != (BINS, BINS)]
    assert not bad, f"non-standard BEV grid {bad[0]} (locked {BINS}×{BINS}); pass allow_nonstandard"
    assert abs(sigma - SIGMA) < 1e-12, (
        f"σ={sigma} != locked {SIGMA}; pass allow_nonstandard to override")


def _floor_halves(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(perm, labels)`` for the real-vs-real split: labels 0 = half *a*, 1 = half *b*, 2 = held out.

    The single definition of the split, so :func:`bev_self_floor` and :func:`bev_scores_with_floor`
    score the same two halves.
    """
    assert n >= 4, "need >= 4 reference scans for a meaningful real-vs-real floor"
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    labels = np.full(n, 2, dtype=np.int8)
    labels[perm[:half]] = 0
    labels[perm[half:2 * half]] = 1
    return perm, labels


def compute_bev_mmd_jsd(ref_hists: list[np.ndarray], gen_hists: list[np.ndarray],
                        sigma: float = SIGMA, allow_nonstandard: bool = False,
                        method: str = "svd", device: str | None = None,
                        chunk: int = 16, power_iters: int = 200) -> dict:
    """``{"mmd_bev", "jsd_bev"}`` between a reference and a candidate histogram set.

    Comparability guard: by default refuses anything but the locked BINS×BINS grid and
    σ=0.5 — a future bins/σ change would silently break comparability with the published
    RangeLDM table lines. Pass ``allow_nonstandard=True`` to override deliberately.

    MMD goes through :func:`bev_mmd_batched` (``method='svd'``), NOT the ``bev_mmd`` python
    loop: same RangeLDM number to float64 round-off (measured |Δ|=0 at N=40, 4.4e-16 at N=20
    — gated in :func:`_run_tests`) but ~18x faster at N=40, and the gap widens with N since
    the O(N²) python/numpy per-pair overhead amortizes. ``method='power'`` is the GPU path
    (no SVD); it is an ITERATIVE APPROXIMATION (rel ~3e-5, i.e. it moves the 5th significant
    digit) so it must be opted into, never defaulted. ``bev_mmd`` stays the reference
    implementation the gate checks against.
    """
    assert ref_hists and gen_hists, "empty histogram set"
    _assert_comparable(ref_hists, gen_hists, sigma, allow_nonstandard)
    return {"mmd_bev": bev_mmd_batched(ref_hists, gen_hists, sigma, device=device,
                                       chunk=chunk, method=method, power_iters=power_iters),
            "jsd_bev": bev_jsd(ref_hists, gen_hists)}


def bev_self_floor(ref_hists: list[np.ndarray], seed: int = 0,
                   sigma: float = SIGMA, allow_nonstandard: bool = False,
                   method: str = "svd", device: str | None = None,
                   chunk: int = 16, power_iters: int = 200) -> dict:
    """Real-vs-real noise floor: split ``ref_hists`` into two disjoint halves and score them.

    Returns ``{"mmd_bev_floor", "jsd_bev_floor"}`` — "two draws of the same distribution at
    this N", the scale that tells whether a candidate's MMD/JSD is signal or noise. The
    ``method`` / ``device`` / ``chunk`` knobs are forwarded so the floor is computed by the
    SAME engine as the score it is compared against.

    Standalone reference implementation: it re-derives the ref kernel from scratch. Callers that
    ALSO score a candidate against ``ref_hists`` should use :func:`bev_scores_with_floor`, which
    gets this floor out of the MMD's ref pass instead of paying for a second one.
    """
    perm, _ = _floor_halves(len(ref_hists), seed)
    half = len(ref_hists) // 2
    a = [ref_hists[i] for i in perm[:half]]
    b = [ref_hists[i] for i in perm[half:2 * half]]
    out = compute_bev_mmd_jsd(a, b, sigma=sigma, allow_nonstandard=allow_nonstandard,
                              method=method, device=device, chunk=chunk, power_iters=power_iters)
    return {"mmd_bev_floor": out["mmd_bev"], "jsd_bev_floor": out["jsd_bev"]}


def bev_scores_with_floor(ref_hists: list[np.ndarray], gen_hists: list[np.ndarray],
                          seed: int = 0, sigma: float = SIGMA, allow_nonstandard: bool = False,
                          method: str = "svd", device: str | None = None,
                          chunk: int = 16, power_iters: int = 200) -> dict:
    """``compute_bev_mmd_jsd`` + ``bev_self_floor`` in one pass — the WIRED scoring entry point.

    Returns their union (``mmd_bev``, ``jsd_bev``, ``mmd_bev_floor``, ``jsd_bev_floor``) and is
    what the CLIs call. Identical numbers, ~30% less kernel work: both halves of the floor live
    inside the reference set, so :func:`_ref_kernel_means` reads the floor's three discrepancy
    terms off the same ref↔ref sweep the MMD's ``k(ref, ref)`` term already performs, instead of
    re-running the kernel on 0.75·n² more pairs.

    ``mmd_bev`` is bit-identical to :func:`compute_bev_mmd_jsd` (same chunks, same summation
    order). ``mmd_bev_floor`` matches :func:`bev_self_floor` to float64 round-off only — the block
    sums visit the same kernel values in a different order. Measured |Δ| = 4.4e-16 ABSOLUTE on a
    floor of 9.2e-06 (~5e-11 relative): MMD² is a near-total cancellation of three ≈1.0 kernel
    means, so ~1e-16 round-off on each term lands ~1e-16 on the difference — the relative error is
    amplified by the cancellation, and that is a property of the MMD formula, not of this reuse.
    Ten orders below anything the floor is read at. Gated in :func:`_run_tests`.
    """
    assert ref_hists and gen_hists, "empty histogram set"
    _assert_comparable(ref_hists, gen_hists, sigma, allow_nonstandard)
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    A = _pmf_stack_2d(ref_hists)
    B = _pmf_stack_2d(gen_hists)
    inv = 1.0 / (2.0 * sigma * sigma)
    perm, labels = _floor_halves(len(ref_hists), seed)
    half = len(ref_hists) // 2
    kAA, f_aa, f_bb, f_ab = _ref_kernel_means(A, inv, labels, device, chunk, method, power_iters)
    kBB = _mean_spectral_kernel(B, B, inv, device, chunk, method, power_iters)
    kAB = _mean_spectral_kernel(A, B, inv, device, chunk, method, power_iters)
    return {"mmd_bev": kAA + kBB - 2.0 * kAB,
            "jsd_bev": bev_jsd(ref_hists, gen_hists),
            "mmd_bev_floor": f_aa + f_bb - 2.0 * f_ab,
            "jsd_bev_floor": bev_jsd([ref_hists[i] for i in perm[:half]],
                                     [ref_hists[i] for i in perm[half:2 * half]])}


# --------------------------------------------------- range-image -> BEV hist ---

def range_channels_to_bev_hist(range_norm: np.ndarray, mask_norm: np.ndarray,
                               elev_of_row: np.ndarray, cfg: RangeImageConfig,
                               dmin: float = DEPTH_MIN, dmax: float = DEPTH_MAX,
                               field_size: float = FIELD_SIZE, bins: int = BINS) -> np.ndarray:
    """A (range, mask) range-image pair -> depth-filtered BEV occupancy histogram.

    Shared by the reference (GT through the range pipeline) and candidate
    (decoded / generated range image) sides so both go through identical code.
    """
    pts = range_image_to_points(np.asarray(range_norm), np.asarray(mask_norm),
                                elev_of_row, cfg)
    pts = filter_points_by_depth(pts, dmin, dmax)
    return point_cloud_to_bev_histogram(pts, field_size, bins)


def gt_keyframe_bev_hist(kf_relpath: str, dataroot, row_of_ring: np.ndarray,
                         elev_of_row: np.ndarray, cfg: RangeImageConfig,
                         **kw) -> np.ndarray:
    """Reference scan: a keyframe sweep through project→invert→BEV (clip-independent)."""
    t = sweep_to_range_tensor(load_sweep(Path(dataroot) / kf_relpath), row_of_ring, cfg)
    return range_channels_to_bev_hist(t[0].numpy(), t[2].numpy(), elev_of_row, cfg, **kw)


# ----------------------------------------------- Chamfer (Genesis convention) ---

def crop_to_region(pts: np.ndarray, xy_range: float = CD_XY_RANGE,
                   z_min: float = CD_Z_MIN, z_max: float = CD_Z_MAX) -> np.ndarray:
    """Keep points inside Genesis' Chamfer volume: |x|,|y| <= xy_range, z in [z_min, z_max]."""
    if pts.shape[0] == 0:
        return pts
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    m = (np.abs(x) <= xy_range) & (np.abs(y) <= xy_range) & (z >= z_min) & (z <= z_max)
    return pts[m]


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer between two point sets, **SQUARED L2, in m²** — verbatim HERMES.

    Exact replica of HERMES ``compute_chamfer_distance`` (third_lib/chamfer_dist/evaluation.py),
    which calls chamferdist (PyTorch3D, squared, ``reduction='sum'``, ``bidirectional=True``) then::

        cd = (cd_forward / N_a) + (cd_backward / N_b);  return cd / 2.0

    i.e. the **average** (not sum) of the two one-way means of squared NN distances:
    ``0.5·[ mean_{x∈a} min_{y∈b}‖x−y‖² + mean_{y∈b} min_{x∈a}‖y−x‖² ]``. Tables in this lineage
    read "Chamfer Distance (m²)". cKDTree gives the same exact NN as PyTorch3D's knn.

    ``workers=-1`` fans the exact, independent per-point NN queries across all cores — same
    distances, just not one at a time.
    """
    a = np.ascontiguousarray(np.asarray(a)[:, :3], dtype=np.float64)
    b = np.ascontiguousarray(np.asarray(b)[:, :3], dtype=np.float64)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("nan")
    from scipy.spatial import cKDTree
    d_ab, _ = cKDTree(b).query(a, workers=-1)
    d_ba, _ = cKDTree(a).query(b, workers=-1)
    return float(0.5 * ((d_ab ** 2).mean() + (d_ba ** 2).mean()))


def clip_chamfer_at_horizons(entry, dataroot, cand_points_fn, row_of_ring, elev_of_row,
                             cfg: RangeImageConfig, horizons, tol_us: float = 3.0e5,
                             xy_range: float = CD_XY_RANGE, z_min: float = CD_Z_MIN,
                             z_max: float = CD_Z_MAX, floors: dict | None = None) -> dict:
    """Per-clip Chamfer@{horizons}s — the SHARED routine for BOTH the generated-LiDAR eval and the
    VAE-reconstruction eval, so the two produce the *identical* metric.

    For each horizon ``h`` (seconds): pick the frame nearest ``t0 + h·s`` (skip if |Δt| > ``tol_us``),
    then compute the HERMES/Genesis Chamfer (`chamfer_distance`, m², squared, 0.5-averaged) of the
    candidate vs the RAW GT sweep at that frame, cropped to the volume — plus the projection floor
    (GT-through-range-pipeline vs raw GT).

    Args:
        entry: a lidar-JSON clip entry (needs ``lidar_timestamps`` + ``lidar_filenames``).
        cand_points_fn: ``fi -> (M,3)`` candidate xyz at frame index ``fi`` (decoded or generated),
            or ``None`` for a GT-pipeline sanity (candidate := the projection points ⇒ cd == floor).
            If it returns ``None`` for a given ``fi`` (candidate has no prediction at that frame — e.g.
            a keyframe-only baseline like UniScene whose preds don't cover every clip frame), that
            horizon is SKIPPED (dropped from the output), same as an out-of-tolerance horizon.
        floors: optional ``{h: float}`` of already-known projection floors for THIS clip. The floor
            is GT-only (raw sweep → range pipeline → CD vs the same raw sweep), so it is fully
            determined by ``entry`` + ``dataroot`` + ``cfg`` + the volume — i.e. constant across
            generation runs and worth caching by the caller. A hit skips the projection + the floor
            CD; a miss (or ``None``) recomputes exactly as before.

    Returns:
        ``{h: {"cd": float, "floor": float, "frame_idx": int, "dt_s": float}}`` (horizons in range).
    """
    dataroot = Path(dataroot)
    ts = np.asarray(entry["lidar_timestamps"], dtype=np.float64)

    # Raw GT sweep for a frame, loaded AT MOST ONCE and only if someone actually asks for it.
    # A lazy accessor rather than a conditionally-bound `raw`/`gtc` pair: every consumer below is
    # then self-sufficient, so no future edit to the floor/candidate conditions can resurrect the
    # `UnboundLocalError` this shape invites -- it would fire only on `--gt` + a warm floor cache,
    # mid-way through a long Chamfer, i.e. the least-travelled path. The laziness is what keeps
    # that same path from touching any .pcd.bin; the memo keeps the cold-floor + candidate case
    # (both consumers live) at one read, and dedupes horizons that land on the same frame.
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def gt_frame(fi: int) -> tuple[np.ndarray, np.ndarray]:
        """``fi -> (raw filtered sweep, its xyz cropped to the CD volume)``."""
        if fi not in sweeps:
            raw = filter_points(load_sweep(dataroot / entry["lidar_filenames"][fi]), cfg)
            sweeps[fi] = (raw, crop_to_region(raw[:, :3], xy_range, z_min, z_max))
        return sweeps[fi]

    out = {}
    for h in horizons:
        target = ts[0] + h * 1e6
        fi = int(np.argmin(np.abs(ts - target)))
        dt = float(abs(ts[fi] - target))
        if dt > tol_us:
            continue                                   # clip too short for this horizon
        cand = None if cand_points_fn is None else cand_points_fn(fi)
        if cand_points_fn is not None and cand is None:
            continue                                   # no candidate prediction at this frame -> skip
        floor = None if floors is None else floors.get(h)
        if floor is None:
            raw, gtc = gt_frame(fi)
            t = build_range_image_tensor(project_sweep(raw, row_of_ring, cfg), cfg)
            proj_pts = range_image_to_points(t[0].numpy(), t[2].numpy(), elev_of_row, cfg)
            floor = chamfer_distance(crop_to_region(proj_pts, xy_range, z_min, z_max), gtc)
        cd = floor if cand is None else chamfer_distance(crop_to_region(cand, xy_range, z_min, z_max),
                                                         gt_frame(fi)[1])
        out[h] = {"cd": cd, "floor": floor, "frame_idx": fi, "dt_s": dt / 1e6}
    return out


# ----------------------------------------------------------------- tests ---

def _synthetic_hists(n: int, shift_cells: int = 0, seed: int = 0) -> list[np.ndarray]:
    """``n`` BEV histograms from random points in a box, optionally x-shifted."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        xy = rng.uniform(-40.0, 40.0, size=(2000, 2))
        xy[:, 0] += shift_cells * (FIELD_SIZE / BINS)
        z = np.zeros((xy.shape[0], 1))
        out.append(point_cloud_to_bev_histogram(np.concatenate([xy, z], axis=1)))
    return out


def _run_tests() -> None:
    # Histogram shape / extent.
    pts = np.array([[0, 0, 0], [79, 79, 0], [-79, -79, 0], [200, 0, 0]], dtype=np.float64)
    h = point_cloud_to_bev_histogram(pts)
    assert h.shape == (BINS, BINS), h.shape
    assert h.sum() == 3, f"out-of-grid point not dropped: {h.sum()}"
    print(f"bev histogram        : OK {h.shape}, grid drops out-of-range")

    # Depth filter.
    p = np.array([[1, 0, 0], [10, 0, 0], [100, 0, 0]], dtype=np.float64)
    assert filter_points_by_depth(p).shape[0] == 1, "depth filter wrong"
    print("depth filter         : OK (keeps only 2..90 m)")

    A = _synthetic_hists(40, shift_cells=0, seed=1)
    B = _synthetic_hists(40, shift_cells=0, seed=2)
    C = _synthetic_hists(40, shift_cells=20, seed=3)   # shifted by 20 cells (32 m)

    same = compute_bev_mmd_jsd(A, A)
    draw = compute_bev_mmd_jsd(A, B)
    shift = compute_bev_mmd_jsd(A, C)
    assert same["mmd_bev"] < 1e-9 and same["jsd_bev"] < 1e-9, same
    assert shift["mmd_bev"] > draw["mmd_bev"] > -1e-12, (draw, shift)
    assert shift["jsd_bev"] > draw["jsd_bev"] >= 0.0, (draw, shift)
    print(f"mmd/jsd identical    : OK (mmd={same['mmd_bev']:.2e}, jsd={same['jsd_bev']:.2e})")
    print(f"mmd/jsd draw vs shift: OK (draw mmd={draw['mmd_bev']:.2e}<shift {shift['mmd_bev']:.2e}; "
          f"jsd {draw['jsd_bev']:.3f}<{shift['jsd_bev']:.3f})")

    # Cross-check: bev_mmd (which now CALLS RangeLDM's compute_mmd) == a standalone VERBATIM
    # numpy transcription of it (spectral norm, all-pairs mean incl. diagonal) — guards the
    # bridge wiring / PMF handling, independent of the vendored code path.
    def _rangeldm_gaussian(x, y, sigma=SIGMA):        # verbatim: metrics/histogram/dist_helper.py
        x = x.astype(np.float64); y = y.astype(np.float64)
        dist = np.linalg.norm(x - y, 2)               # matrix 2-norm == spectral
        return np.exp(-dist * dist / (2 * sigma * sigma))

    def _rangeldm_compute_mmd(s1, s2):                # verbatim: dist_helper.compute_mmd (is_hist)
        s1 = [h / np.sum(h) for h in s1]
        s2 = [h / np.sum(h) for h in s2]
        disc = lambda P, Q: sum(_rangeldm_gaussian(a, b) for a in P for b in Q) / (len(P) * len(Q))
        return disc(s1, s1) + disc(s2, s2) - 2 * disc(s1, s2)

    ref_mmd = _rangeldm_compute_mmd(A, C)
    assert abs(shift["mmd_bev"] - ref_mmd) < 1e-9, (shift["mmd_bev"], ref_mmd)
    print(f"mmd == RangeLDM ref  : OK (|Δ|={abs(shift['mmd_bev']-ref_mmd):.2e}, spectral-norm kernel)")

    # Negative control: a Frobenius (flattened-L2) kernel must DIVERGE from RangeLDM's spectral
    # kernel — guarding against silently reverting to the old (non-comparable) implementation.
    def _frob_compute_mmd(s1, s2):
        s1 = [(h / np.sum(h)).ravel() for h in s1]
        s2 = [(h / np.sum(h)).ravel() for h in s2]
        g = lambda a, b: np.exp(-np.dot(a - b, a - b) / (2 * SIGMA * SIGMA))
        disc = lambda P, Q: sum(g(a, b) for a in P for b in Q) / (len(P) * len(Q))
        return disc(s1, s1) + disc(s2, s2) - 2 * disc(s1, s2)
    assert abs(_frob_compute_mmd(A, C) - ref_mmd) > 1e-6, "spectral and Frobenius must differ"
    print("frobenius != spectral: OK (negative control diverges)")

    # The fast batched engine must equal RangeLDM's compute_mmd bit-for-bit (both float64).
    fast = bev_mmd_batched(A, C)
    assert abs(fast - ref_mmd) < 1e-9, (fast, ref_mmd)
    print(f"batched(svd)==RangeLDM: OK (|Δ|={abs(fast - ref_mmd):.2e})")

    # The WIRED path: compute_bev_mmd_jsd (what the CLI scores with) must equal both the
    # RangeLDM reference AND the slow bev_mmd loop it replaced. The gate above only covered
    # bev_mmd_batched in isolation, which is why the batched engine sat unwired behind a
    # green suite. float64 round-off tolerance, not bit-identity (measured |Δ|=0 at N=40).
    wired = compute_bev_mmd_jsd(A, C)["mmd_bev"]
    assert abs(wired - ref_mmd) < 1e-9, (wired, ref_mmd)
    assert abs(wired - bev_mmd(A, C)) < 1e-9, (wired, bev_mmd(A, C))
    print(f"compute_bev_mmd_jsd   : OK (wired to batched; |Δ| vs RangeLDM={abs(wired-ref_mmd):.2e}, "
          f"vs bev_mmd loop={abs(wired-bev_mmd(A, C)):.2e})")

    # The fast power-iteration path (no SVD) must also match RangeLDM to high precision.
    powr = bev_mmd_batched(A, C, method="power", power_iters=200)
    assert abs(powr - ref_mmd) < 1e-6, (powr, ref_mmd)
    print(f"batched(power)==RangeLDM: OK (|Δ|={abs(powr - ref_mmd):.2e}, no SVD → fast on GPU)")

    floor = bev_self_floor(A + B, seed=0)               # one distribution split in half
    assert floor["mmd_bev_floor"] < shift["mmd_bev"], floor
    print(f"real-vs-real floor   : OK (mmd_floor={floor['mmd_bev_floor']:.2e} << shift)")

    # The WIRED fused path (what both CLIs score with) must reproduce the two reference functions
    # it replaces — otherwise the ref-pass reuse is an optimization that moved the metric. Same
    # gate lesson as compute_bev_mmd_jsd above: assert the entry point the CLI calls, not the
    # engine underneath it. mmd_bev is bit-identical (same chunks/order); the floor's block sums
    # visit the same kernel values in a different order, so it matches only to float64 round-off.
    for seed_ in (0, 1):
        fused = bev_scores_with_floor(A, C, seed=seed_)
        split = {**shift, **bev_self_floor(A, seed=seed_)}   # `shift` IS compute_bev_mmd_jsd(A, C)
        assert fused["mmd_bev"] == split["mmd_bev"], (fused, split)     # bit-for-bit
        assert fused["jsd_bev"] == split["jsd_bev"], (fused, split)
        assert fused["jsd_bev_floor"] == split["jsd_bev_floor"], (fused, split)
        d_floor = abs(fused["mmd_bev_floor"] - split["mmd_bev_floor"])
        # ABSOLUTE tolerance, deliberately: MMD² cancels three ≈1.0 kernel means down to ~1e-5, so
        # float64 round-off is ~1e-16 of the TERMS, not of the result — a relative-to-the-floor
        # bound would be tightening against the cancellation and would flake on other data.
        # 1e-12 still sits ~7 orders below the floor itself, so any real defect (wrong block,
        # n² vs half², a dropped half) moves it by ~its own magnitude and trips this.
        assert d_floor < 1e-12, (d_floor, fused["mmd_bev_floor"], split["mmd_bev_floor"])
    print(f"fused == split path  : OK (mmd/jsd bit-identical; floor |Δ|={d_floor:.2e} abs on "
          f"{split['mmd_bev_floor']:.2e}, both seeds)")

    # Odd n: the split drops one scan, and the block means must divide by half², not n².
    odd = bev_scores_with_floor(A[:39], C[:39], seed=0)
    odd_ref = bev_self_floor(A[:39], seed=0)["mmd_bev_floor"]
    assert abs(odd["mmd_bev_floor"] - odd_ref) < 1e-12, (odd, odd_ref)
    print(f"fused floor, odd n   : OK (n=39 held-out scan excluded, |Δ|="
          f"{abs(odd['mmd_bev_floor'] - odd_ref):.2e})")

    # Chamfer (squared, m², HERMES 0.5·(mean_fwd+mean_bwd)): identical -> 0; shifted -> ~0.5·8=4.
    rng = np.random.default_rng(0)
    pa = rng.uniform(-40, 40, size=(3000, 3))
    assert chamfer_distance(pa, pa) < 1e-9, "CD(self) != 0"
    cd_shift = chamfer_distance(pa, pa + np.array([2.0, 0.0, 0.0]))
    assert cd_shift > 2.0, cd_shift           # 0.5·(two ~2 m one-way shifts squared) -> ~3.7 m²
    far = np.array([[100.0, 0, 0], [0, 0, 10.0], [10.0, 10.0, 0.0]])  # x=100 & z=10 outside Genesis vol
    assert crop_to_region(far).shape[0] == 1, "region crop wrong"
    print(f"chamfer + region     : OK (CD(self)=0, CD(+2m)={cd_shift:.2f} m², crop keeps in-volume)")

    # `floors=` (the caller's projection-floor cache) must reproduce the uncached result BIT-for-BIT
    # — it only skips recomputing a GT-only quantity, it must never change one. Synthetic 2-frame
    # clip over a fake nuScenes (N,5) sweep so this needs no dataroot.
    import tempfile
    rng2 = np.random.default_rng(7)
    n = 4000
    az_ = rng2.uniform(-np.pi, np.pi, n)
    el_ = np.deg2rad(rng2.uniform(-25.0, 10.0, n))
    r_ = rng2.uniform(5.0, 45.0, n)
    xyz = np.stack([r_ * np.cos(el_) * np.cos(az_), r_ * np.cos(el_) * np.sin(az_),
                    r_ * np.sin(el_)], axis=1)
    sweep = np.concatenate([xyz, np.zeros((n, 1)),
                            rng2.integers(0, 32, size=(n, 1))], axis=1).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "sweeps").mkdir()
        for k in range(2):
            sweep.tofile(root / "sweeps" / f"f{k}.pcd.bin")
        entry = {"lidar_filenames": ["sweeps/f0.pcd.bin", "sweeps/f1.pcd.bin"],
                 "lidar_timestamps": [0.0, 1.0e6]}
        c = RangeImageConfig()
        ror, eor = get_ring_lut()
        cand_fn = lambda fi: xyz + 0.3                                            # noqa: E731
        base = clip_chamfer_at_horizons(entry, root, cand_fn, ror, eor, c, [1.0])
        warm = clip_chamfer_at_horizons(entry, root, cand_fn, ror, eor, c, [1.0],
                                        floors={1.0: base[1.0]["floor"]})
        assert warm == base, (warm, base)
        gt = clip_chamfer_at_horizons(entry, root, None, ror, eor, c, [1.0])       # cd := floor
        gt_warm = clip_chamfer_at_horizons(entry, root, None, ror, eor, c, [1.0],
                                           floors={1.0: gt[1.0]["floor"]})
        assert gt_warm == gt and gt[1.0]["cd"] == gt[1.0]["floor"], (gt, gt_warm)
        # A floor keyed on a DIFFERENT horizon must not leak into h=1 (miss -> recompute).
        miss = clip_chamfer_at_horizons(entry, root, cand_fn, ror, eor, c, [1.0],
                                        floors={2.0: 99.0})
        assert miss == base, (miss, base)
    print(f"chamfer floor cache  : OK (floors= reproduces cd/floor exactly: cd={base[1.0]['cd']:.3f}, "
          f"floor={base[1.0]['floor']:.3f} m²; wrong-horizon key misses)")

    # Comparability guard fires on a wrong grid / sigma.
    bad = [np.ones((50, 50)) for _ in range(4)]
    try:
        compute_bev_mmd_jsd(bad, bad)
        raise AssertionError("guard did not fire on 50×50 grid")
    except AssertionError as ex:
        assert "non-standard" in str(ex), ex
    print("comparability guard  : OK (rejects non-100×100 grid & σ≠0.5)")

    print("\nall checks passed.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keyframe-index", action="store_true",
                   help="Sanity-check build_keyframe_index against a real lidar JSON.")
    p.add_argument("--lidar_json", type=Path,
                   default=Path(".") / "data/nuscenes_clips"
                                         "/val/nuscenes_clips_val_lidar.json")
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes"))
    args = p.parse_args()

    if args.keyframe_index:
        import json
        entries = json.load(open(args.lidar_json))
        idx = build_keyframe_index(entries, args.dataroot)
        fidx = [v["frame_idx"] for v in idx.values()]
        print(f"clips={len(entries)}  unique keyframes={len(idx)}")
        print(f"frame_idx min/median/max = {min(fidx)}/{int(np.median(fidx))}/{max(fidx)}")
        print(f"max |dt| (ms) = {max(v['abs_dt_us'] for v in idx.values())/1e3:.1f}")
        return

    _run_tests()


if __name__ == "__main__":
    main()
