"""Six-camera inputs for the existing all-keyframe LiDAR evaluation.

Keep the original selection and LiDAR plans verbatim. Cameras share FRONT ego-0;
nearest sweeps follow its real timeline, and scene-end poses use its CTRV tail.
No sample is dropped: temporal residuals are reported, including dropped sweeps.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_lagen_eval_set import ValMetadata
from extract_nuscenes_cameras import build_clip_entry_cam, get_scene_cam_frames, ego_pose_matrix
from extract_nuscenes_traj import build_clip_entry
from src.multicam_anchor import nearest_frame_indices

CAMERAS = dict(front="CAM_FRONT", left="CAM_FRONT_LEFT", backleft="CAM_BACK_LEFT",
               back="CAM_BACK", backright="CAM_BACK_RIGHT", right="CAM_FRONT_RIGHT")


def read(path):
    return json.loads(path.read_text())


def freeze(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Different existing manifest: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


_source_names = {}
_destination_names = {}


def link(src, dst):
    # Enumerate each NFS directory once. Following every source symlink here is
    # very slow; generation_record checks target readability before generation.
    if src.parent not in _source_names:
        _source_names[src.parent] = {e.name for e in os.scandir(src.parent)}
    if src.name not in _source_names[src.parent]:
        raise FileNotFoundError(src)
    if dst.parent not in _destination_names:
        dst.parent.mkdir(parents=True, exist_ok=True)
        _destination_names[dst.parent] = {e.name for e in os.scandir(dst.parent)}
    if dst.name in _destination_names[dst.parent]:
        if dst.is_symlink() and os.readlink(dst) == str(src.absolute()):
            return
        if not dst.samefile(src):
            raise ValueError(f"Conflicting input: {dst}")
    else:
        dst.symlink_to(src.absolute())
        _destination_names[dst.parent].add(dst.name)


def extend_camera(cam, traj, base_cam, base_traj, n):
    """All views use the already frozen FRONT extrapolated poses and timestamps."""
    if n == 57:
        return
    cam['T_ego0_ego'].extend(copy.deepcopy(base_cam['T_ego0_ego'][n:]))
    for key in ('timestamps_us', 'traj_xyz_ego', 'yaw_ego'):
        traj[key].extend(copy.deepcopy(base_traj[key][n:]))
    traj['traj'].extend(base_traj['traj'][2*n:])
    traj['frames'].extend([traj['frames'][-1]] * (57-n))
    traj['dt_from_start_s'] = [(t-traj['timestamps_us'][0])/1e6 for t in traj['timestamps_us']]
    for e in (cam, traj):
        e.update(num_frames=57, n_real_frames=n, extrapolated_tail=57-n)


def prepare(base, out, dataroot, expected_count=6019):
    if base.resolve() == out.resolve():
        raise ValueError('Use a separate ring dataset')
    selection = read(base / 'selection.json')
    if selection['count'] != expected_count or len(selection['rows']) != expected_count:
        raise ValueError(f'Expected the frozen {expected_count}-keyframe population')
    receipt = out/'ring_allval_inputs.json'
    if receipt.exists():
        saved = read(receipt)
        if saved['selection_sha256'] != selection['selection_sha256'] or saved['base_val'] != str(base.resolve()):
            raise ValueError('Existing ring belongs to another selection')
        for name, digest in saved['manifest_sha256'].items():
            if hashlib.sha256((out/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Changed ring manifest: {name}')
        print('Existing ring manifests verified; preparation complete', flush=True)
        return
    rows = selection['rows']
    bc = {f"{e['scene_name']}_clip{e['clip_idx']:03d}": e for e in read(base/'nuscenes_clips_val_cam.json')}
    bt = {f"{e['scene_name']}_clip{e['clip_idx']:03d}": e for e in read(base/'nuscenes_clips_val_traj.json')}
    captions = {Path(e['media_path']).stem: e for e in read(base/'dataset.json')}
    nusc = ValMetadata(dataroot, (*CAMERAS.values(), 'LIDAR_TOP'))
    scene_frames = {s['name']: {c: get_scene_cam_frames(nusc, s, channel)
                              for c, channel in CAMERAS.items()} for s in nusc.scene}
    nusc.load_poses({f['sd_token'] for views in scene_frames.values() for frames in views.values() for f in frames})
    all_ds, residuals = [], {}
    for short, channel in CAMERAS.items():
        cams, trajs, ds, offsets = [], [], [], []
        for row in rows:
            stem, n = row['stem'], row.get('n_real_frames', 57)
            media = f'val/{stem}_{short}.mp4'
            if short == 'front':
                cam, traj = copy.deepcopy(bc[stem]), copy.deepcopy(bt[stem])
                dt = np.zeros(n)
            else:
                frames = scene_frames[row['scene_name']][short]
                times = np.array([f['timestamp'] for f in frames])
                anchor_ts = np.array(bt[stem]['timestamps_us'][:n])
                idx = nearest_frame_indices(times, anchor_ts)
                # Initial views are keyframes of the same sample, never a later sweep.
                token = nusc.get('sample', row['sample_token'])['data'][channel]
                idx[0] = next(i for i, f in enumerate(frames) if f['sd_token'] == token)
                window = [frames[i] for i in idx]
                dt = np.abs(times[idx]-anchor_ts)/1000
                front_sd = nusc.get('sample_data', row['cam_token'])
                anchor = ego_pose_matrix(nusc.get('ego_pose', front_sd['ego_pose_token']))
                cam = build_clip_entry_cam(nusc, window, row['scene_name'], row['clip_idx'], media,
                                           channel, short, anchor)
                traj = build_clip_entry(nusc, window, row['scene_name'], row['clip_idx'], media,
                                        channel, short, anchor)
                extend_camera(cam, traj, bc[stem], bt[stem], n)
            for e in (cam, traj):
                e.update(mp4=media, camera=channel, cam_short=short)
            cams.append(cam); trajs.append(traj)
            ds.append({**captions[stem], 'media_path': f'{stem}_{short}.mp4'})
            offsets.append({'stem': stem, 'max_dt_ms': float(dt.max()), 'frame0_dt_ms': float(dt[0])})
            link(base/'.precomputed/conditions'/f'{stem}.pt', out/'.precomputed/conditions'/f'{stem}_{short}.pt')
            if short == 'front':
                for folder in ('latents', 'raxel_latents_s50', 'ray_geom_rgb'):
                    link(base/'.precomputed'/folder/f'{stem}.pt', out/'.precomputed'/folder/f'{stem}_{short}.pt')
        freeze(out/f'nuscenes_clips_val_cam_{short}.json', cams)
        freeze(out/f'nuscenes_clips_val_traj_{short}.json', trajs)
        freeze(out/f'dataset_{short}.json', ds)
        residuals[short] = offsets
        all_ds.extend(ds)
        print(f'{short}: {len(ds)} starts; max residual {max(r["max_dt_ms"] for r in offsets):.2f} ms', flush=True)
    freeze(out/'dataset.json', all_ds)
    freeze(out/'ring_allval_alignment.json', residuals)
    freeze(out/'ring_allval_inputs.json', dict(selection_sha256=selection['selection_sha256'], count=len(rows),
           cameras=list(CAMERAS), base_val=str(base.resolve()), anchor='CAM_FRONT ego0',
           sampling='same-sample initial keyframes, nearest real sweeps, shared FRONT CTRV tail',
           alignment_policy='keep all keyframes; residuals reported without silent filtering',
           manifest_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(out.glob('*.json'))}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-val', type=Path, required=True)
    p.add_argument('--ring-val', type=Path, required=True)
    p.add_argument('--dataroot', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--expected-count', type=int, default=6019)
    a = p.parse_args()
    prepare(a.base_val, a.ring_val, a.dataroot, a.expected_count)


if __name__ == '__main__':
    main()
