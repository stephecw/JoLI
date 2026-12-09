"""Build JoLI windows from an explicit selection of Orbis manifest indices.

Uses exact source-frame timestamps, native Waymo calibration and camera poses.
The selection file must contain 400 unique integer indices into the official
406-candidate manifest. No implicit/random selection is performed.
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import build_waymo_clips as base


def select_candidates(manifest, indices):
    candidates = manifest['candidates']
    if len(indices) != 400 or len(set(indices)) != 400:
        raise ValueError('Selection must contain exactly 400 unique indices')
    if any(type(i) is not int or not 0 <= i < len(candidates) for i in indices):
        raise ValueError('Invalid candidate index')
    rows = [candidates[i] for i in indices]
    keys = [(r['segment'], r['timestamp_us']) for r in rows]
    if len(set(keys)) != 400:
        raise ValueError('Duplicate source windows')
    return rows


def index_job(job):
    path, rows = job
    return base.index_segment(path, official_starts=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--candidates', type=Path, default=base.REPO/'data/waymo_orbis_candidates.json')
    p.add_argument('--out_root', type=Path, default=base.DEF_OUT.parent/'waymo_clips_orbis400')
    p.add_argument('--tfrecord_dir', type=Path, default=base.DEF_TFREC)
    p.add_argument('--phase', default='index,clips,manifests,gate')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--shard_idx', type=int, default=0)
    args = p.parse_args()
    manifest = json.loads(args.candidates.read_text())
    indices = json.loads(args.selection.read_text())
    rows = select_candidates(manifest, indices)
    receipt = {'source': manifest['source'], 'source_sha256': manifest['sha256'],
               'indices': indices, 'fps': 12, 'num_frames': 57,
               'selection_sha256': hashlib.sha256(json.dumps(indices).encode()).hexdigest()}
    index_path = args.out_root/'waymo_val_index.json'
    if index_path.exists():
        old = base.load_index(args)
        if old.get('orbis_selection') != receipt:
            raise ValueError('Existing root has a different protocol/selection; use a new root')
    phases = args.phase.split(',')
    if set(phases) - {'index', 'clips', 'manifests', 'gate'}:
        p.error('Unknown phase')
    if 'index' in phases and not index_path.exists():
        files = {f.name.removeprefix('segment-').split('_with_camera_labels')[0]: f
                 for f in args.tfrecord_dir.glob('*.tfrecord')}
        grouped = {}
        for row in rows:
            grouped.setdefault(row['segment'], []).append(row)
        missing = set(grouped) - set(files)
        if missing:
            raise ValueError(f'Missing source segments: {sorted(missing)}')
        with Pool(args.workers) as pool:
            segs = pool.map(index_job, [(files[s], r) for s, r in grouped.items()])
        base.write_json_atomic(index_path, {'protocol': 'orbis400', 'orbis_selection': receipt,
            'source': str(args.tfrecord_dir), 'fps': 12, 'num_frames': 57,
            'crop_top': base.CROP_TOP, 'crop_h': base.CROP_H, 'segments': segs})
    from waymo_orbis_cpu_coord import wait_for_shards
    phases = wait_for_shards(args.out_root, phases, args.num_shards)
    if 'clips' in phases:
        base.phase_clips(args)
    if 'manifests' in phases:
        base.phase_manifests(args)
    if 'gate' in phases:
        import numpy as np
        idx = base.load_index(args)
        clips = [c for s in idx['segments'] for c in s['clips']]
        expected = {base.stem_of(r['segment'], r['index']+200) for r in rows}
        assert {c['stem'] for c in clips} == expected
        for c in clips:
            poses = np.asarray(c['T_ego0_ego'])
            assert poses.shape == (57, 4, 4) and np.isfinite(poses).all()
            assert np.allclose(poses[0], np.eye(4), atol=1e-6)
            for sub, n in [('val', 57), ('val_10hz', len(c['native_records']))]:
                assert base._n_frames(args.out_root/sub/(c['stem']+'.mp4')) == n
        for kind in ('cam', 'traj', 'lidar'):
            entries = json.loads((args.out_root/'val'/f'waymo_clips_val_{kind}.json').read_text())
            assert len(entries) == 400
            assert {f"{e['scene_name']}_clip{e['clip_idx']:03d}" for e in entries} == expected
        (args.out_root/'.waymo_clips_done').write_text(json.dumps(receipt, indent=2)+'\n')
        print('PASS: 400 exact source windows, finite GT poses, all video lengths and manifests')


if __name__ == '__main__':
    main()
