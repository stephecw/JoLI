"""Shared temporal anchoring for the 6-camera ring dataset (``nuscenes_clips_ring``).

WHY THIS EXISTS
---------------
The legacy multi-camera dataset ``nuscenes_clips_aug`` was built camera by camera *independently*:
``get_scene_cam_frames`` lists the sweep stream of ONE channel and ``frames_to_clips`` windows it by
INDEX (``frames[21k : 21k+57]``). The six nuScenes cameras are not triggered in phase and do not
carry the same number of sweeps, so clip ``k`` of two cameras does not cover the same instant.
Measured on the stored ``timestamps_us`` (intersection of the six cameras):

    split | groups | worst per-frame |dt|  median |   p90   |   max   | groups aligned to <= 42 ms
    val   |  1307  |               357 ms  | 635 ms  | 1285 ms |   9  (0.7 %)
    train |  6145  |               285 ms  | 635 ms  | 2375 ms |  46  (0.7 %)

That is fatal for joint 6-camera generation on two counts:

1. the views simply do not show the same moment, so the inter-camera attention would be fitting
   noise; and
2. each camera carries its OWN ``T_ego0_ego`` (anchored on *its* frame 0), so the six views' rays
   live in six different world frames. ``errors.md`` records exactly this failure mode for the
   cross-modal case: *"RRE cross-modal frame must be the SAME ego_0 — a constant per-clip offset
   does NOT cancel under the relative ray encoding"*. At 50 km/h, 300 ms is ~4 m of ray-origin error.

Filtering does not rescue it (46 usable train clips). The fix is to re-extract every non-anchor
camera **against the anchor camera's clip windows**:

* the clip list comes from the ANCHOR camera (CAM_FRONT), so all six cameras share one clip index
  and one count -- no more 6180..6295 spread, exactly 6288 train / 1348 val groups;
* each target camera contributes, per anchor frame, its own ``sample_data`` NEAREST IN TIME
  (residual <= half a sweep interval, ~42 ms at 12 Hz);
* every camera's ``T_ego0_ego`` is expressed against the **anchor clip's frame-0 ego pose**, which
  is also what ``extract_nuscenes_lidar.py`` already does for the LiDAR -- so the six views AND the
  LiDAR end up in ONE shared ego-0 frame.

Intrinsics and ``T_ego_cam`` stay per-camera (read from ``calibrated_sensor``): only the temporal
sampling and the world-frame anchor are shared.

Imported by ``scripts/extract_nuscenes_{cameras,traj}.py`` so the two annotation files cannot drift
apart -- the windowing is defined once, here.
"""

from __future__ import annotations

import numpy as np


def nearest_frame_indices(target_ts: np.ndarray, anchor_ts: np.ndarray) -> np.ndarray:
    """For each anchor timestamp, the index of the nearest target timestamp (both sorted, us).

    Plain nearest neighbour, ties to the earlier frame. A target camera whose stream is shorter than
    the anchor's simply repeats its closest frame -- rare, and far better than silently shifting the
    whole window.
    """
    assert target_ts.ndim == anchor_ts.ndim == 1
    assert len(target_ts) > 0, "target camera has no frames in this scene"
    pos = np.searchsorted(target_ts, anchor_ts)
    lo = np.clip(pos - 1, 0, len(target_ts) - 1)
    hi = np.clip(pos, 0, len(target_ts) - 1)
    take_hi = np.abs(target_ts[hi] - anchor_ts) < np.abs(target_ts[lo] - anchor_ts)
    return np.where(take_hi, hi, lo)


#: Measured median inter-sweep interval of the nuScenes cameras, in ms. NOT 1/12 s: the released
#: camera sample_data run at ~10 Hz (median 100.0 ms on all six channels, train split), even though
#: the clips are *played back* at 12 fps. The ideal nearest-neighbour residual is therefore half of
#: this (50 ms), and a target camera that DROPPED the matching sweep forces the next one, i.e. up to
#: ~1 interval. Measured gap rate (interval > 1.5x median): 0.17 % (left) to 0.75 % (back).
SWEEP_INTERVAL_MS = 100.0


def anchored_clips(
    anchor_clips: list[list[dict]],
    target_frames: list[dict] | None,
) -> tuple[list[list[dict]], list[float]]:
    """Re-window ``target_frames`` onto the anchor camera's clip windows.

    Args:
        anchor_clips: the anchor camera's clips, each a list of frame dicts carrying ``timestamp``.
        target_frames: the target camera's full scene frame list (sorted by timestamp), or ``None``
            when the target IS the anchor (then the anchor clips are returned unchanged).

    Returns:
        ``(clips, worst_dt_ms_per_clip)`` -- one clip per anchor clip, each with exactly
        ``len(anchor_clip)`` frames, plus the worst per-frame time offset **of each clip** (all zero
        for the anchor camera itself).

    PER CLIP, deliberately: a dropped sweep is a local, per-clip accident (median residual 15.4 ms,
    p99 74 ms over the train split), so the caller drops the handful of affected clips instead of
    aborting an 850-scene extraction on the first one. Returning a scene-wide maximum would make one
    bad sweep kill everything.
    """
    if target_frames is None:
        return anchor_clips, [0.0] * len(anchor_clips)

    target_ts = np.asarray([f["timestamp"] for f in target_frames], dtype=np.int64)
    out: list[list[dict]] = []
    worst: list[float] = []
    for clip in anchor_clips:
        a_ts = np.asarray([f["timestamp"] for f in clip], dtype=np.int64)
        idx = nearest_frame_indices(target_ts, a_ts)
        out.append([target_frames[i] for i in idx])
        worst.append(float(np.abs(target_ts[idx] - a_ts).max()) / 1000.0)
    return out, worst


def anchor_ego0_matrix(nusc, anchor_clip: list[dict], ego_pose_matrix) -> np.ndarray:
    """``T_global_ego`` of the ANCHOR clip's frame 0 -- the shared world frame of the whole ring.

    ``ego_pose_matrix`` is injected (rather than imported) because the two extractor scripts each
    define their own identical copy; passing it keeps this module free of a circular import.
    """
    sd = nusc.get("sample_data", anchor_clip[0]["sd_token"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])
    return ego_pose_matrix(ep)


#: Ring camera channels -> the short suffix used in every stem / filename. MUST stay consistent with
#: ``ltxv_trainer.datasets.RING_CAMERAS`` (which fixes the ORDER the model sees; this dict only fixes
#: the naming). ``backleft`` / ``backright`` deliberately carry no inner underscore -- with
#: ``back_left`` a ``*_left`` suffix match would silently also catch the rear camera.
RING_CHANNEL_TO_SHORT = {
    "CAM_FRONT": "front",
    "CAM_FRONT_LEFT": "left",
    "CAM_FRONT_RIGHT": "right",
    "CAM_BACK": "back",
    "CAM_BACK_LEFT": "backleft",
    "CAM_BACK_RIGHT": "backright",
}
