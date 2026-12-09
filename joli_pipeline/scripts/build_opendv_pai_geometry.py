"""Build OpenDV conditioning with the PhysicalAI (PAI) sensor geometry and rig (user decision 2026-09-14).

Only frame 0, the caption and the ego trajectory come from OpenDV. Everything that describes the sensors comes from
one real NCore/PAI clip (default: ncore-pai_6a487068..._clip001, the rig closest to the training median): camera
intrinsics + src_hw, T_ego_cam, T_ego_lidar. Frame times are OpenDV's (uniform 1/12 s, user choice), and the LiDAR is
sampled at the same instants as the camera.

Trajectory: the eval camera path of OpenDV (opendv_clips_val_cam.json: OccAny+ whole clip, ceiling-extended, camera at
the ego origin, planar [R_z(yaw) | xyz]). The PAI rig pose is set so that the PAI camera follows that path exactly:
q(t) = p(t) + t_cam - R_z(yaw(t)) t_cam, rotation R_z(yaw(t)) — the same pose on the RGB side and on the LiDAR side
(the eval LiDAR manifest was never ceiling-extended, so it is not used). The pseudo-GT trajectory of the ADE is
unchanged (same camera path, same instants). --target-path rescales the path (tests only); --path-scale multiplies
every path by one constant factor, the pseudo-GT trajectory included (the rotations are unchanged).

Writes <out-root>/: dataset.json (the selected clips), <stem>.mp4 links, opendv_clips_val_{cam,lidar,traj}.json and
.precomputed/{conditions,latents,lidar_grid_stub} links to the val tree; --ray-geom adds ray_geom_rgb and
ray_geom_lidar_pai_h128 (PAI 128-row LUT, h_native 128). raxel_latents_s50 needs the VAE (GPU):
precompute_raxel_latents.py --json_path <out-root>/opendv_clips_val_cam.json --raxel_scale 50.
Run with the v3dpa venv (numpy + torch for --ray-geom). --self-test checks the rig algebra.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEF_VAL = Path("data/opendv_clips/val")
DEF_NCORE = Path("data/ncore_clips/train")
DEF_REF = "ncore-pai_6a487068-b63b-483f-b3d9-6219ea2ae66a_clip001"
FPS = 12.0


def stem_of(e):
    return f"{e['scene_name']}_clip{int(e['clip_idx']):03d}"


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rig_poses(T_ego0_ego_opendv, t_cam, scale=1.0):
    """OpenDV camera path (camera at the ego origin, planar poses) -> PAI rig poses (N, 4, 4) at the same instants,
    such that a camera mounted at t_cam follows the path exactly."""
    M = np.asarray(T_ego0_ego_opendv, dtype=np.float64)
    yaw = np.unwrap(np.arctan2(M[:, 1, 0], M[:, 0, 0]))
    R = np.stack([rz(a) for a in yaw])
    if np.abs(M[:, :3, :3] - R).max() > 1e-6:
        raise ValueError("OpenDV ego rotation is expected to be planar R_z(yaw)")
    p = M[:, :3, 3] * scale
    out = np.tile(np.eye(4), (len(M), 1, 1))
    out[:, :3, :3] = R
    out[:, :3, 3] = p + t_cam[None] - np.einsum("nij,j->ni", R, t_cam)
    return out


def self_test():
    t_cam = np.array([1.9, -0.04, 1.32])
    n = 57
    yaw = np.linspace(0, 0.4, n)
    p = np.stack([np.linspace(0, 100, n), np.linspace(0, 8, n), np.zeros(n)], 1)
    M = np.tile(np.eye(4), (n, 1, 1))
    M[:, :3, :3] = np.stack([rz(a) for a in yaw])
    M[:, :3, 3] = p
    Q = rig_poses(M, t_cam)
    assert np.abs(Q[0] - np.eye(4)).max() < 1e-12, "ego-0 must be the identity"
    cam = np.einsum("nij,j->ni", Q[:, :3, :3], t_cam) + Q[:, :3, 3]
    assert np.abs(cam - (p + t_cam)).max() < 1e-9, "the PAI camera must follow the OpenDV path (shifted to the rig)"
    print("[self-test ok] rig algebra")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-root", type=Path, default=DEF_VAL)
    ap.add_argument("--stems-file", type=Path, help="clips to build (one stem per line, '#' comments)")
    ap.add_argument("--out-root", type=Path)
    ap.add_argument("--ncore-root", type=Path, default=DEF_NCORE, help="where the reference clip's manifests live")
    ap.add_argument("--ref-clip", default=DEF_REF)
    ap.add_argument("--target-path", type=float, default=None, help="rescale each path to this length (tests only)")
    ap.add_argument("--path-scale", type=float, default=None, help="multiply every path by this factor")
    ap.add_argument("--ray-geom", action="store_true", help="also write ray_geom_rgb + ray_geom_lidar_pai_h128")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    assert a.stems_file and a.out_root, "--stems-file and --out-root are required"
    assert not (a.target_path and a.path_scale), "--target-path and --path-scale are exclusive"

    stems = [l.strip() for l in open(a.stems_file) if l.strip() and not l.startswith("#")]
    want = set(stems)
    rc = next(e for e in json.load(open(a.ncore_root / "ncore_clips_train_cam.json")) if stem_of(e) == a.ref_clip)
    rl = next(e for e in json.load(open(a.ncore_root / "ncore_clips_train_lidar.json")) if stem_of(e) == a.ref_clip)
    t_cam = np.asarray(rc["T_ego_cam"], dtype=np.float64)[:3, 3]
    cam_v = {stem_of(e): e for e in json.load(open(a.val_root / "opendv_clips_val_cam.json")) if stem_of(e) in want}
    trj_v = {stem_of(e): e for e in json.load(open(a.val_root / "opendv_clips_val_traj.json")) if stem_of(e) in want}
    ds_v = {e["media_path"][:-4]: e for e in json.load(open(a.val_root / "dataset.json")) if e["media_path"][:-4] in want}
    missing = [s for s in stems if s not in cam_v or s not in trj_v or s not in ds_v]
    assert not missing, f"{len(missing)} stems missing from the val manifests, e.g. {missing[:3]}"

    out = a.out_root
    (out / ".precomputed").mkdir(parents=True, exist_ok=True)
    note = (f"PAI geometry + rig from {a.ref_clip} (user decision 2026-09-14); OpenDV frame 0, caption, ego path "
            f"(eval camera path, the PAI camera follows it); OpenDV uniform 1/{FPS:.0f} s instants, LiDAR at the "
            f"camera instants" + (f"; path rescaled to {a.target_path:.0f} m (test)" if a.target_path else "")
            + (f"; path scaled x{a.path_scale:g}" if a.path_scale else ""))
    cams, lids, trjs, lens = [], [], [], []
    for s in stems:
        M = np.asarray(cam_v[s]["T_ego0_ego"], dtype=np.float64)
        L = float(np.linalg.norm(np.diff(M[:, :2, 3], axis=0), axis=1).sum())
        k = (a.target_path / L) if (a.target_path and L > 0) else (a.path_scale or 1.0)
        Q = rig_poses(M, t_cam, scale=k)
        n = len(Q)
        c = copy.deepcopy(rc)
        c.update(scene_name=cam_v[s]["scene_name"], clip_idx=int(cam_v[s]["clip_idx"]), mp4=cam_v[s]["mp4"],
                 num_frames=n, dataset="opendv", T_ego0_ego=Q.tolist(), pai_geometry=note)
        l = {"scene_name": c["scene_name"], "clip_idx": c["clip_idx"], "num_frames": n, "dataset": "opendv",
             "T_ego_lidar": rl["T_ego_lidar"], "T_ego0_ego": Q.tolist(), "dt_us": [0] * n, "pai_geometry": note}
        t = copy.deepcopy(trj_v[s])
        if k != 1.0:
            t["traj_xyz_ego"] = (np.asarray(t["traj_xyz_ego"]) * k).tolist()
            t["traj"] = (np.asarray(t["traj"]) * k).tolist()
        t["pai_geometry"] = note
        cams.append(c)
        lids.append(l)
        trjs.append(t)
        lens.append(L * k)
    json.dump(cams, open(out / "opendv_clips_val_cam.json", "w"))
    json.dump(lids, open(out / "opendv_clips_val_lidar.json", "w"))
    json.dump(trjs, open(out / "opendv_clips_val_traj.json", "w"))
    json.dump([ds_v[s] for s in stems], open(out / "dataset.json", "w"), indent=2)
    for s in stems:
        dst = out / f"{s}.mp4"
        if not dst.is_symlink():
            os.symlink((a.val_root / f"{s}.mp4").resolve(), dst)
    for sub in ("conditions", "latents", "lidar_grid_stub"):
        dst = out / ".precomputed" / sub
        if not dst.is_symlink():
            os.symlink((a.val_root / ".precomputed" / sub).resolve(), dst)
    print(f"[manifests] {len(stems)} clips -> {out} | path length median {np.median(lens):.1f} m, max {max(lens):.1f} m")

    if a.ray_geom:
        sys.path.insert(0, str(REPO))
        sys.path.insert(0, str(REPO / "src"))
        sys.path.insert(0, str(REPO / "scripts"))
        from precompute_ray_geom import process_lidar, process_rgb  # noqa: E402
        n1 = process_rgb(out / "opendv_clips_val_cam.json", out / ".precomputed/ray_geom_rgb", (8, 14, 24),
                         skip_existing=True)
        n2 = process_lidar(out / "opendv_clips_val_lidar.json", out / ".precomputed/ray_geom_lidar_pai_h128",
                           (8, 8, 32), ring_lut_path=REPO / "src/physicalai_lidar_ring_lut.npz", height_native=128,
                           skip_existing=True)
        print(f"[ray_geom] rgb {n1} written, lidar_pai_h128 {n2} written (existing files skipped)")


if __name__ == "__main__":
    main()
