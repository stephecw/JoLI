"""Prepare MAD5k native MapAnything poses with explicit camera/rig conventions."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import numpy as np

NL = Path(__file__).resolve().parents[1]
DAF = Path(os.environ.get('JOLI_DATA_ROOT', '.')).resolve()
OUT = DAF / 'opendv_clips_mad5k_pop/val_paigeom_mapanything_native'

def stem(e):
    return f"{e['scene_name']}_clip{int(e['clip_idx']):03d}"

def rigid(m):
    assert m.shape == (57, 4, 4) and np.isfinite(m).all()
    assert np.allclose(m[:, 3], [0, 0, 0, 1], atol=1e-5)
    r = m[:, :3, :3]
    assert np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4)
    assert np.allclose(np.linalg.det(r), 1, atol=1e-4)
    assert np.allclose(m[0], np.eye(4), atol=1e-5)

def prepare(check=False, consistent_camera=None, output=None):
    if consistent_camera not in (None, 'pai', 'native'):
        raise ValueError(consistent_camera)
    out = Path(output) if output is not None else (OUT if consistent_camera is None else
        OUT.with_name(OUT.name + '_consistent_' + consistent_camera))
    if consistent_camera is not None and out.resolve() == OUT.resolve():
        raise ValueError('Consistent geometry requires a separate output root; preserve historical caches.')
    selection = NL / 'data/opendv_val_mad5k_stems.txt'
    wanted = sorted(s.strip() for s in selection.read_text().splitlines() if s.strip() and not s.startswith('#'))
    assert len(wanted) == len(set(wanted)) == 5000
    files = [NL / f'traj_gt/gt_val_opendv_mad5k_mapanything_native_shard{i}of2.json' for i in range(2)]
    raw = []
    for i, path in enumerate(files):
        part = json.loads(path.read_text())
        assert sorted(map(stem, part)) == wanted[i::2], f'Incomplete shard {i}'
        raw.extend(part)
    raw.sort(key=stem)
    base = DAF / 'opendv_clips_mad5k_pop/val_paigeom'
    original = DAF / 'opendv_clips_mad5k/val/opendv_clips_val_cam.json'
    sources = files + [selection, original] + [base / f'opendv_clips_val_{k}.json' for k in ('cam', 'lidar')] + [base / 'dataset.json']
    version = 'native-full-se3-pai-v1' if consistent_camera is None else 'native-optical-se3-v2-' + consistent_camera
    digest = hashlib.sha256(version.encode() + b''.join(p.read_bytes() for p in sources)).hexdigest()
    def index(path):
        return {stem(e): e for e in json.loads(path.read_text())}
    old = index(original)
    cams = index(base / 'opendv_clips_val_cam.json')
    lids = index(base / 'opendv_clips_val_lidar.json')
    cc, ll = [], []
    for e in raw:
        s = stem(e)
        assert e['traj_source'].startswith('mapanything:') and e['num_frames'] == 57
        C = np.asarray(e['c2w_mapanything'], dtype=float)
        rigid(C)
        # Fixed camera->ego rotation used by extraction. No OccAny motion is reused.
        A = np.eye(4)
        A[:3, :3] = np.asarray(old[s]['T_ego_cam'])[:3, :3]
        M = A @ C @ np.linalg.inv(A)
        assert np.allclose(M[:, :3, 3], e['traj_xyz_ego'], atol=2e-4)
        c, l = copy.deepcopy(cams[s]), copy.deepcopy(lids[s])
        if consistent_camera == 'native':
            for key in ('cam_intrinsics', 'src_hw'):
                c[key] = copy.deepcopy(old[s][key])
            P = np.asarray(c['T_ego_cam'], dtype=float)
            P[:3, :3] = np.asarray(old[s]['T_ego_cam'])[:3, :3]
            c['T_ego_cam'] = P.tolist()
        P = np.asarray(c['T_ego_cam'], dtype=float)
        t = P[:3, 3]
        if consistent_camera is not None:
            # One extrinsic for pose conversion, raxels and RGB rays. Both choices
            # preserve the SAME native MapAnything optical camera trajectory.
            Q = P @ C @ np.linalg.inv(P)
            assert np.allclose(np.linalg.inv(P) @ Q @ P, C, atol=1e-8)
        else:
            # Historical protocol retained for reproducing existing evaluations.
            Q = M.copy()
            Q[:, :3, 3] += t - np.einsum('nij,j->ni', M[:, :3, :3], t)
            assert np.allclose(Q[:, :3, 3] + np.einsum('nij,j->ni', Q[:, :3, :3], t) - t, M[:, :3, 3], atol=1e-8)
        rigid(Q)
        for dest in (c, l):
            dest['T_ego0_ego'] = Q.tolist()
            dest['traj_source'] = e['traj_source']
            dest['pai_geometry'] = 'Existing MAD5k PAI calibration; native MapAnything full SE3, fixed camera-to-ego axes; scale=1'
        if consistent_camera is not None:
            for dest in (c, l):
                dest['mapanything_camera_consistent'] = consistent_camera
                dest['pai_geometry'] = 'PAI lever arm and LiDAR; consistent ' + consistent_camera + ' camera calibration; native optical MapAnything SE3, scale=1'
        cc.append(c)
        ll.append(l)
    print(f'Validated: 5000 exact stems, 57 finite rigid poses each; geometry={version}', flush=True)
    if check:
        return
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'mapanything_geometry_protocol.json'
    if receipt.exists():
        assert json.loads(receipt.read_text())['sha256'] == digest, 'Inputs changed: refuse stale caches'
        print(f'Existing geometry matches: {out}')
        return
    assert not any((out / '.precomputed').glob('*/*.pt')), 'Untracked geometry caches already exist'
    def write(path, data):
        tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
    for k, entries in [('cam', cc), ('lidar', ll), ('traj', raw)]:
        write(out / f'opendv_clips_val_{k}.json', entries)
    write(out / 'dataset.json', json.loads((base / 'dataset.json').read_text()))
    def link(dst, src):
        assert src.exists(), f'Missing cache/video: {src}'
        if dst.is_symlink():
            assert dst.resolve() == src.resolve()
        else:
            dst.symlink_to(src)
    for s in wanted:
        link(out / f'{s}.mp4', base / f'{s}.mp4')
    (out / '.precomputed').mkdir(exist_ok=True)
    for k in ('latents', 'conditions', 'lidar_grid_stub'):
        link(out / '.precomputed' / k, base / '.precomputed' / k)
    write(receipt, {'sha256': digest, 'clips': 5000, 'scale': 1, 'rotations': 'full SE3', 'calibration': 'existing MAD5k PAI' if consistent_camera is None else consistent_camera, 'geometry_version': version})
    print(f'Prepared {out}', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    p.add_argument('--consistent-camera', choices=['pai', 'native'], help='Optical-pose-consistent candidate; writes to a separate root by default')
    p.add_argument('--output', type=Path, help='Explicit separate output root')
    args = p.parse_args()
    prepare(args.check, args.consistent_camera, args.output)
