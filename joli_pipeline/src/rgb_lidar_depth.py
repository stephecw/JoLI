"""Compare sparse camera-z LiDAR with metric RGB depth; no scale fitting."""
import numpy as np
from .lidar_rgb import project_points


def compare_depth(points, transform, intrinsics, depth, min_z=0.1, max_z=80.0):
    """Nearest return per depth pixel; no rejection based on RGB/depth disagreement.

    Depth is sampled at the raster pixel centre. Collisions retain the closest
    return. This sparse z-buffer cannot resolve all camera/LiDAR occlusions.
    Range limits apply to LiDAR z only, so large depth errors are not censored.
    """
    depth = np.asarray(depth)
    h, w = depth.shape
    uv, z, valid = project_points(points, transform, intrinsics, (h, w))
    valid &= (z >= min_z) & (z <= max_z)
    xy = np.floor(uv[valid] + 0.5).astype(int)
    zz = z[valid]
    inside = (xy[:, 0] < w) & (xy[:, 1] < h)
    xy, zz = xy[inside], zz[inside]
    sparse = np.full((h, w), np.inf)
    np.minimum.at(sparse, (xy[:, 1], xy[:, 0]), zz)
    support = np.isfinite(sparse)
    keep = support & np.isfinite(depth) & (depth > 0)
    d, l = depth[keep].astype(float), sparse[keep]
    metrics = dict(projected_points=int(valid.sum()), occupied_pixels=int(support.sum()),
                   compared_pixels=int(keep.sum()), invalid_depth_pixels=int((support & ~keep).sum()))
    if len(l):
        err = d - l
        metrics.update(mae_m=float(np.abs(err).mean()), rmse_m=float(np.sqrt(np.square(err).mean())),
                       abs_rel=float((np.abs(err) / l).mean()),
                       symmetric_rel=float((np.abs(err) / (d + l)).mean()),
                       delta1=float((np.maximum(d/l, l/d) < 1.25).mean()),
                       signed_bias_m=float(err.mean()), median_depth_over_lidar=float(np.median(d/l)))
    return metrics, sparse


METRICS = ('mae_m', 'rmse_m', 'abs_rel', 'symmetric_rel', 'delta1',
           'signed_bias_m', 'median_depth_over_lidar')


def average(rows):
    """Equal weight per available frame/clip, with explicit missing-support counts."""
    good = [r for r in rows if 'mae_m' in r]
    return dict(total=len(rows), scored=len(good), empty=len(rows)-len(good),
                **{k: float(np.mean([r[k] for r in good])) for k in METRICS if good})
