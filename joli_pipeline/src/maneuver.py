"""Shared manoeuvre-classification logic (thresholds + features + classifier).

Single source of truth for the per-clip manoeuvre label, so that:
  - ``scripts/classify_clips.py`` (the final per-sub-clip labels written to
    ``clip_classes.json``, consumed by the trainer's WeightedRandomSampler and by
    the per-manoeuvre eval grouping), and
  - ``scripts/build_ncore_split.py`` (the per-scene *coarse* label used to
    stratify the NCore 800/150/150 train/val/test carve, computed at extraction
    time over the whole source clip)

use **identical** thresholds and decision logic. See ``analyze_clip_maneuvers.py``
and ``metrics/clip_maneuver_distributions.png`` for the threshold calibration.

The functions operate on an "entry" dict carrying at least:
    entry["traj_xyz_ego"]: list[[x, y, z]]   # nuScenes ego convention (x=fwd, y=left, z=up)
    entry["yaw_ego"]:      list[float]        # per-frame yaw rel. frame 0 (rad)
both anchored at frame 0 of the trajectory (ego-0). The same shape works for a
57-frame sub-clip (classify_clips) or a whole-scene trajectory (build_ncore_split).
"""

from __future__ import annotations

import numpy as np

# Manually-calibrated thresholds (do not change without re-calibrating the eval
# grouping; mirrored in clip_classes.json["thresholds"]).
STOP_DIST_M = 1.0
TURN_YAW_DEG = 15.0
LANE_LATERAL_M = 2.0

CLASSES = ["stop", "turn_left", "turn_right", "lane_change_left", "lane_change_right", "straight"]


def compute_features(entry: dict) -> tuple[float, float, float]:
    """Returns (distance_max_m, delta_yaw_deg, lateral_disp_m)."""
    xyz = np.asarray(entry["traj_xyz_ego"], dtype=np.float64)
    yaw = np.asarray(entry["yaw_ego"], dtype=np.float64)
    xy = xyz[:, :2]
    distance_max = float(np.linalg.norm(xy - xy[0], axis=1).max())
    yaw_unwrapped = np.unwrap(yaw)
    delta_yaw_deg = float(np.degrees(yaw_unwrapped[-1] - yaw_unwrapped[0]))
    lateral_disp = float(xy[-1, 1])
    return distance_max, delta_yaw_deg, lateral_disp


def classify(distance_max: float, delta_yaw_deg: float, lateral_disp: float) -> str:
    if distance_max < STOP_DIST_M:
        return "stop"
    if delta_yaw_deg > TURN_YAW_DEG:
        return "turn_left"
    if delta_yaw_deg < -TURN_YAW_DEG:
        return "turn_right"
    if lateral_disp > LANE_LATERAL_M:
        return "lane_change_left"
    if lateral_disp < -LANE_LATERAL_M:
        return "lane_change_right"
    return "straight"


def classify_entry(entry: dict) -> str:
    """Convenience: compute features and classify in one call."""
    return classify(*compute_features(entry))


def thresholds_dict() -> dict:
    return {
        "STOP_DIST_M": STOP_DIST_M,
        "TURN_YAW_DEG": TURN_YAW_DEG,
        "LANE_LATERAL_M": LANE_LATERAL_M,
    }
