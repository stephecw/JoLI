#!/usr/bin/env python
"""Build the LOCKED LiDAR-eval window/keyframe selection shared by OUR models AND UniScene.

Protocol (per-clip = per nuScenes val scene, 150 of them):
  1. For EACH scene, draw ``--windows_per_scene`` (=5) of OUR 57-frame windows
     (``nuscenes_clips_val_lidar.json``) at random, WITHOUT replacement (seed ``--seed``)
     -> 150 * 5 = 750 selected windows. Every scene has >= 8 windows, so 5 is always drawable.
  2. In EACH selected window take ``--n_lidar`` (=5) CONSECUTIVE real 2 Hz nuScenes keyframes
     with a RANDOM start offset among the keyframes that fall inside the window's time span
     [t0, t1]. Real keyframes (token + lidar_path + timestamp) come from the OccWorld val pkl
     ``nuscenes_infos_val_temporal_v3_scene.pkl`` — the SAME source UniScene uses. Every window
     holds 9-11 keyframes, so 5 consecutive are always available.
  => 750 windows * 5 keyframes = 3750 scans.

Why real keyframes (not a fixed frame stride): UniScene can only generate at true 2 Hz keyframe
tokens, so the shared unit must be the keyframe. The window couples the keyframes to OUR model:
each keyframe is mapped to the nearest frame index in the 57-frame window (``frame_idx``) so our
generated LiDAR is decoded at the matching instant.

Outputs (default under the repo ``data/`` dir):
  * ``lidar_eval_selection.json`` — rich, canonical record. meta + per-window:
      {gid, scene_name, clip_idx, stem, window_num_frames, kf_offset, n_kf_in_window,
       keyframes: [{token, lidar_rel, timestamp, frame_idx, kf_idx_in_scene}, ...]}
  * ``nuScenes_occ2lidar_nksr.selection.json`` (``--occ2lidar_out``) — UniScene-ready map
      {``clip{gid:06d}_f{i}_{token}``: lidar_rel}. Swap it in for the baseline (back up the old one).

CPU self-test (no data):  python build_lidar_eval_selection.py --self_check
"""

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from src.plucker import entry_stem  # noqa: E402

DEFAULT_LIDAR_JSON = (
    Path("data/nuscenes_clips/val/nuscenes_clips_val_lidar.json")
)
DEFAULT_PKL = Path("data/UniScene/nuscenes_infos_val_temporal_v3_scene.pkl")
DEFAULT_OUT = REPO_ROOT / "data" / "lidar_eval_selection.json"


def _lidar_rel(lidar_path: str) -> str:
    """OccWorld ``./data/nuscenes/samples/...`` -> path relative to the nuScenes root."""
    return lidar_path.split("nuscenes/", 1)[-1] if "nuscenes/" in lidar_path else lidar_path


def scene_keyframes(pkl_path: Path) -> dict:
    """scene_name -> temporally-sorted [{token, lidar_rel, ts}] of real 2 Hz keyframes."""
    infos = pickle.load(open(pkl_path, "rb"))["infos"]
    out = {}
    for scene, frames in infos.items():
        kfs = [{"token": f["token"], "lidar_rel": _lidar_rel(f["lidar_path"]),
                "ts": int(f["timestamp"])} for f in frames]
        out[scene] = sorted(kfs, key=lambda k: k["ts"])
    return out


def select(entries: list[dict], scene_kf: dict, *, seed: int, windows_per_scene: int,
           n_lidar: int) -> dict:
    """Draw windows/scene + consecutive-keyframe windows; map keyframes to window frame idx."""
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_scene[e["scene_name"]].append(e)

    rng = np.random.default_rng(seed)
    windows_out: list[dict] = []
    gid = 0
    for scene in sorted(by_scene):                       # sorted => order-independent draw
        wins = sorted(by_scene[scene], key=lambda e: e["clip_idx"])
        if len(wins) < windows_per_scene:
            raise ValueError(f"{scene}: {len(wins)} windows < {windows_per_scene}")
        chosen = sorted(rng.choice(len(wins), size=windows_per_scene, replace=False).tolist())
        kfs_all = scene_kf.get(scene, [])
        for j in chosen:
            e = wins[j]
            wts = np.asarray(e["lidar_timestamps"], dtype=np.int64)   # 57 window frame timestamps
            t0, t1 = int(wts[0]), int(wts[-1])
            kf_in = [(i, k) for i, k in enumerate(kfs_all) if t0 <= k["ts"] <= t1]
            if len(kf_in) < n_lidar:
                raise ValueError(f"{entry_stem(e)}: {len(kf_in)} keyframes in window < {n_lidar}")
            off = int(rng.integers(0, len(kf_in) - n_lidar + 1))       # random consecutive offset
            picked = kf_in[off:off + n_lidar]
            keyframes = []
            for (kf_idx_scene, k) in picked:
                frame_idx = int(np.argmin(np.abs(wts - k["ts"])))       # nearest 57-frame slot
                keyframes.append({
                    "token": k["token"], "lidar_rel": k["lidar_rel"], "timestamp": k["ts"],
                    "frame_idx": frame_idx, "kf_idx_in_scene": kf_idx_scene,
                })
            windows_out.append({
                "gid": gid, "scene_name": scene, "clip_idx": int(e["clip_idx"]),
                "stem": entry_stem(e), "window_num_frames": int(e["num_frames"]),
                "kf_offset": off, "n_kf_in_window": len(kf_in), "keyframes": keyframes,
            })
            gid += 1

    return {
        "meta": {
            "seed": seed, "windows_per_scene": windows_per_scene, "n_lidar": n_lidar,
            "n_scenes": len(by_scene), "n_windows": len(windows_out),
            "n_scans": len(windows_out) * n_lidar,
        },
        "windows": windows_out,
    }


def to_occ2lidar(sel: dict) -> dict:
    """clip{gid:06d}_f{i}_{token} -> lidar_rel (UniScene occ_anno_file format)."""
    out = {}
    for w in sel["windows"]:
        for i, k in enumerate(w["keyframes"]):
            out[f"clip{w['gid']:06d}_f{i}_{k['token']}"] = k["lidar_rel"]
    return out


def _self_check() -> None:
    entries, scene_kf = [], {}
    for s in range(3):
        scene = f"scene-{s:04d}"
        # 10 real keyframes @ 0.5 s starting at t=1000000
        scene_kf[scene] = [{"token": f"tok{s}_{i:02d}", "lidar_rel": f"samples/x_{s}_{i}.bin",
                            "ts": 1_000_000 + i * 500_000} for i in range(10)]
        for c in range(8):                               # 8 windows/scene, 57 frames @ ~12 fps
            base = 1_000_000 + c * 200_000
            wts = [base + f * 83_333 for f in range(57)]  # ~4.7 s window, holds >=5 keyframes
            entries.append({"scene_name": scene, "clip_idx": c, "num_frames": 57,
                            "lidar_timestamps": wts,
                            "lidar_filenames": [f"sweeps/x_{s}_{c}_{f}.bin" for f in range(57)]})
    a = select(entries, scene_kf, seed=0, windows_per_scene=5, n_lidar=5)
    b = select(entries, scene_kf, seed=0, windows_per_scene=5, n_lidar=5)
    assert a == b, "not deterministic"
    assert a["meta"]["n_windows"] == 15 and a["meta"]["n_scans"] == 75
    for w in a["windows"]:
        ks = w["keyframes"]
        assert len(ks) == 5
        assert [k["kf_idx_in_scene"] for k in ks] == list(range(ks[0]["kf_idx_in_scene"],
                                                                 ks[0]["kf_idx_in_scene"] + 5)), "not consecutive"
        assert all(0 <= k["frame_idx"] < 57 for k in ks)
    o = to_occ2lidar(a)
    assert len(o) == 75 and all(v.endswith(".bin") for v in o.values())
    c = select(entries, scene_kf, seed=1, windows_per_scene=5, n_lidar=5)
    assert [w["kf_offset"] for w in c["windows"]] != [w["kf_offset"] for w in a["windows"]] or \
        [(w["scene_name"], w["clip_idx"]) for w in c["windows"]] != \
        [(w["scene_name"], w["clip_idx"]) for w in a["windows"]], "seed has no effect"
    print("[self_check] OK  consecutive keyframes + random offset + determinism + occ2lidar map")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lidar_json", type=Path, default=DEFAULT_LIDAR_JSON)
    p.add_argument("--pkl", type=Path, default=DEFAULT_PKL, help="OccWorld val pkl (keyframe tokens)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--occ2lidar_out", type=Path, default=None,
                   help="Also write the UniScene {clip_gid_f_token: lidar_rel} map here.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--windows_per_scene", type=int, default=5)
    p.add_argument("--n_lidar", type=int, default=5)
    p.add_argument("--self_check", action="store_true")
    args = p.parse_args()

    if args.self_check:
        _self_check()
        return 0

    entries = json.load(open(args.lidar_json))
    scene_kf = scene_keyframes(args.pkl)
    sel = select(entries, scene_kf, seed=args.seed,
                 windows_per_scene=args.windows_per_scene, n_lidar=args.n_lidar)
    sel["meta"].update(source_lidar_json=str(args.lidar_json), source_pkl=str(args.pkl))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(sel, open(args.out, "w"), indent=1)
    m = sel["meta"]
    print(f"[build_lidar_eval_selection] seed={m['seed']}  "
          f"{m['n_scenes']} scenes x {m['windows_per_scene']} = {m['n_windows']} windows "
          f"x {m['n_lidar']} keyframes = {m['n_scans']} scans")
    print(f"  -> {args.out}")
    if args.occ2lidar_out:
        occ = to_occ2lidar(sel)
        json.dump(occ, open(args.occ2lidar_out, "w"))
        print(f"  -> {args.occ2lidar_out}  ({len(occ)} keys, UniScene occ_anno format)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
