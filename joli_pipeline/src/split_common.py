"""Shared split helpers (coarse per-clip maneuver label + stratified carve).

Lifted out of ``scripts/build_ncore_split.py`` so both ``build_ncore_split.py`` and
``build_physicalai_split.py`` use IDENTICAL thresholds + carve logic (keeps the
per-maneuver eval grouping comparable across datasets). Reader-agnostic: works on any
clip object exposing ``num_frames`` and ``T_world_rig(frame_indices)`` (NCoreClip /
PhysicalAIClip).
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np

from src.maneuver import classify, compute_features


def coarse_label_for_clip(clip) -> str:
    """Per-scene maneuver label over the WHOLE source clip (ego-0 at frame 0). Pose-only —
    never decodes video, so it is cheap enough to run over the full candidate pool."""
    n = clip.num_frames
    T = clip.T_world_rig(np.arange(n))           # (n,4,4) ego->world
    T0_inv = np.linalg.inv(T[0])
    rel = T0_inv @ T                             # (n,4,4) ego_t in ego_0 frame
    xyz = rel[:, :3, 3]                          # (n,3) x=fwd, y=left, z=up
    yaw = np.arctan2(rel[:, 1, 0], rel[:, 0, 0])  # (n,)
    entry = {"traj_xyz_ego": xyz.tolist(), "yaw_ego": yaw.tolist()}
    return classify(*compute_features(entry))


def _adjust_to_target(assign: dict[str, str], big_class_ids: list[str], split: str, target: int) -> None:
    """Move clips of the most-populous class between 'train' and ``split`` to hit ``target``
    exactly, leaving rare-class assignments untouched (preserves stratification)."""
    cur = sum(1 for v in assign.values() if v == split)
    if cur < target:
        need = target - cur
        for cid in big_class_ids:
            if need == 0:
                break
            if assign[cid] == "train":
                assign[cid] = split
                need -= 1
        if need:
            print(f"[warn] could not fully fill {split} (short by {need}); not enough "
                  f"spare clips in the dominant class.")
    elif cur > target:
        excess = cur - target
        for cid in big_class_ids:
            if excess == 0:
                break
            if assign[cid] == split:
                assign[cid] = "train"
                excess -= 1


def stratified_carve(labels: dict[str, str], n_val: int, n_test: int, seed: int) -> dict[str, str]:
    """Seeded, manoeuvre-stratified carve into train/val/test (exact val/test totals)."""
    rng = random.Random(seed)
    by_cls: dict[str, list[str]] = defaultdict(list)
    for cid, c in labels.items():
        by_cls[c].append(cid)
    for c in by_cls:
        by_cls[c].sort()       # deterministic base order
        rng.shuffle(by_cls[c])

    N = len(labels)
    assign: dict[str, str] = {}
    for c, ids in by_cls.items():
        nc = len(ids)
        v = round(nc * n_val / N)
        t = round(nc * n_test / N)
        if nc >= 3:                      # guarantee rare-class presence in val & test
            v, t = max(v, 1), max(t, 1)
        while v + t > nc:                # never over-allocate a class
            if t >= v and t > 0:
                t -= 1
            elif v > 0:
                v -= 1
            else:
                break
        for i, cid in enumerate(ids):
            assign[cid] = "val" if i < v else ("test" if i < v + t else "train")

    # Hit exact val/test totals by trading only the dominant class with 'train'.
    big = max(by_cls, key=lambda c: len(by_cls[c]))
    _adjust_to_target(assign, by_cls[big], "val", n_val)
    _adjust_to_target(assign, by_cls[big], "test", n_test)
    return assign
