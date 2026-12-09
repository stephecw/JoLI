"""Validation metrics for the LiDAR VAE fine-tune — instrumented from the start.

The dominant failure of a frozen RGB VAE on range images is a degraded **mask**
(validity), and the dominant mask error is the **false positive** ("full
everywhere" → phantom points with unsupervised range). So we lead with mask
**precision**, then recall / F1, plus:

  - **validity-logit histogram stats** (mean/std on GT-full vs GT-empty cells, and
    the predicted-full fraction) to catch a class collapse toward one side;
  - **chamfer** of the reconstructed cloud vs the GT range-image cloud (isolates VAE
    reconstruction error from the projection floor) — frame 0;
  - **temporal mask coherence** (frame-to-frame IoU / flip-rate of the predicted
    mask) — a sequential model should not flicker;
  - **0°/360° seam** consistency (LTX has no circular convs): mask agreement and
    range continuity between column 0 and column W-1.

Decode mirrors training (encode→mean→``vae.decode(z, t=0)`` → raw conv_out), which is
the same point the inference path reaches via ``decode_video`` — so val numbers and
the downstream gate are consistent. The validity threshold (default 0) is a free
post-training lever; pass several to sweep it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.range_image import RangeImageConfig, get_ring_lut, range_image_to_points  # noqa: E402

_RANGE, _INTENSITY, _VALIDITY = 0, 1, 2


def _nn_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance from each point of ``a`` to ``b``.

    Uses scipy's cKDTree when available (fast); falls back to a chunked torch ``cdist``
    so the training-time val has NO scipy dependency (the Karolina trainer venv lacks it).
    """
    try:
        from scipy.spatial import cKDTree  # noqa: PLC0415
        d, _ = cKDTree(b).query(a)
        return d
    except ImportError:
        ta = torch.from_numpy(a.astype(np.float32))
        tb = torch.from_numpy(b.astype(np.float32))
        out = np.empty(a.shape[0], dtype=np.float64)
        for i in range(0, a.shape[0], 4096):  # bound memory: (chunk × |b|) at a time
            out[i:i + 4096] = torch.cdist(ta[i:i + 4096], tb).min(dim=1).values.numpy()
        return out


def _chamfer_median(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric median nearest-neighbour distance (metres) between two clouds."""
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("nan")
    return 0.5 * (float(np.median(_nn_dist(a, b))) + float(np.median(_nn_dist(b, a))))


@torch.inference_mode()
def _decode_recon(vae, x: Tensor, device, autocast_dtype) -> Tensor:
    """Encode (deterministic mean) → decode at t=0 → raw conv_out ``(3, T, H, W)``."""
    x = x.to(device=device, dtype=vae.dtype)
    if x.dim() == 4:
        x = x.unsqueeze(0)  # (1, 3, T, H, W)
    with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda")):
        z = vae.encode(x).latent_dist.mean
        if type(vae).__name__ == "AutoencoderKLWan":
            # Wan: no timestep, and diffusers' decode clamps to [-1, 1] (would cap the validity logit).
            from src.wan_utils import wan_decode_raw  # noqa: PLC0415
            recon = wan_decode_raw(vae, z)
        else:
            timestep = torch.zeros(z.shape[0], device=device, dtype=z.dtype)
            recon = vae.decode(z, timestep, return_dict=False)[0]  # (1, 3, T, H, W)
    return recon[0].float().cpu()


def evaluate_vae(
    vae,
    dataset,
    device,
    *,
    max_clips: int | None = None,
    threshold: float = 0.0,
    autocast_dtype: torch.dtype = torch.bfloat16,
    cfg: RangeImageConfig | None = None,
) -> dict:
    """Run the validation metrics over (a subset of) ``dataset``.

    ``dataset`` must yield ``(3, T, H, W)`` range-image clips (e.g.
    ``RangeImageVaeDataset(..., return_meta=False, random_window=False)``).
    """
    cfg = cfg or getattr(dataset, "cfg", None) or RangeImageConfig()
    _, elev_of_row = get_ring_lut()
    n = len(dataset) if max_clips is None else min(max_clips, len(dataset))

    # Mask confusion counts (int64 to avoid overflow over many cells).
    tp = fp = fn = tn = 0
    # Logit accumulators per GT group (full / empty).
    lg = {"full": [0.0, 0.0, 0], "empty": [0.0, 0.0, 0]}  # sum, sumsq, count
    pred_full_frac = []
    chamfers = []
    tcoh_iou, tcoh_flip = [], []
    seam_mask_agree, seam_range_cont_m = [], []

    for i in range(n):
        x = dataset[i]                       # (3, T, H, W)
        recon = _decode_recon(vae, x, device, autocast_dtype)  # (3, T, H, W)
        gt = x.float()

        pred_logit = recon[_VALIDITY]        # (T, H, W)
        pred_valid = pred_logit > threshold
        gt_valid = gt[_VALIDITY] > 0

        tp += int((pred_valid & gt_valid).sum())
        fp += int((pred_valid & ~gt_valid).sum())
        fn += int((~pred_valid & gt_valid).sum())
        tn += int((~pred_valid & ~gt_valid).sum())
        pred_full_frac.append(float(pred_valid.float().mean()))

        for grp, m in (("full", gt_valid), ("empty", ~gt_valid)):
            if m.any():
                v = pred_logit[m]
                lg[grp][0] += float(v.sum())
                lg[grp][1] += float((v * v).sum())
                lg[grp][2] += int(m.sum())

        # Chamfer on frame 0 (pred cloud vs GT-range-image cloud).
        rng0 = recon[_RANGE, 0].clamp(-1, 1).numpy()
        mask0 = (pred_logit[0] > threshold).float().numpy() * 2.0 - 1.0  # {-1,+1} for >0 threshold
        pred_pts = range_image_to_points(rng0, mask0, elev_of_row, cfg)
        gt_pts = range_image_to_points(gt[_RANGE, 0].numpy(), gt[_VALIDITY, 0].numpy(), elev_of_row, cfg)
        chamfers.append(_chamfer_median(pred_pts, gt_pts))

        # Temporal mask coherence (consecutive frames, predicted mask).
        if pred_valid.shape[0] >= 2:
            a, b = pred_valid[:-1], pred_valid[1:]
            inter = (a & b).sum(dim=(-1, -2)).float()
            union = (a | b).sum(dim=(-1, -2)).clamp(min=1).float()
            tcoh_iou.append(float((inter / union).mean()))
            tcoh_flip.append(float((a ^ b).float().mean()))

        # 0°/360° seam: column 0 vs column W-1.
        c0v, cWv = pred_valid[..., 0], pred_valid[..., -1]
        seam_mask_agree.append(float((c0v == cWv).float().mean()))
        both = c0v & cWv
        if both.any():
            r0 = recon[_RANGE, ..., 0].clamp(-1, 1)
            rW = recon[_RANGE, ..., -1].clamp(-1, 1)
            seam_range_cont_m.append(float((r0 - rW).abs()[both].mean()) * cfg.range_scale)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    def _mean(lst):
        vals = [v for v in lst if v == v]  # drop NaN
        return float(np.mean(vals)) if vals else float("nan")

    def _grp_stats(grp):
        s, ss, c = lg[grp]
        if c == 0:
            return float("nan"), float("nan")
        mean = s / c
        var = max(ss / c - mean * mean, 0.0)
        return mean, float(np.sqrt(var))

    full_mean, full_std = _grp_stats("full")
    empty_mean, empty_std = _grp_stats("empty")

    return {
        "n_clips": n,
        "mask_precision": precision,
        "mask_recall": recall,
        "mask_f1": f1,
        "mask_pred_full_frac": _mean(pred_full_frac),
        "mask_gt_full_frac": (tp + fn) / max(tp + fp + fn + tn, 1),
        "logit_full_mean": full_mean,
        "logit_full_std": full_std,
        "logit_empty_mean": empty_mean,
        "logit_empty_std": empty_std,
        "recon_chamfer_median_m": _mean(chamfers),
        "temporal_mask_iou": _mean(tcoh_iou),
        "temporal_mask_flip_rate": _mean(tcoh_flip),
        "seam_mask_agreement": _mean(seam_mask_agree),
        "seam_range_continuity_m": _mean(seam_range_cont_m),
        "threshold": threshold,
    }
