"""Orchestrate matched Ring6 evaluation on clip000 or all complete six-view clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
CAMERAS = ('front', 'left', 'backleft', 'back', 'backright', 'right')
RUN = 'nuscenes_lora_2b_joint_rgb_lidar_vae_v2_ring6_local_ft_t1_g005'


def run(*cmd):
    subprocess.run([str(x) for x in cmd], check=True)


def stable_write(path, payload):
    """Refuse to reuse reference/cache files against a changed selection."""
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if path.exists() and path.read_text() != text:
        raise RuntimeError(f'Existing protocol differs: {path}; use a new --root')
    path.write_text(text)


def selection(val, classes, all_clips=False):
    if all_clips:
        by_camera = {}
        for cam in CAMERAS:
            rows = json.loads((val / f"nuscenes_clips_val_traj_{cam}.json").read_text())
            indexed = {f"{e['scene_name']}_clip{e['clip_idx']:03d}": e for e in rows}
            if len(indexed) != len(rows):
                raise RuntimeError(f"Duplicate stems for {cam}")
            by_camera[cam] = indexed
        stems = sorted(set.intersection(*(set(v) for v in by_camera.values())))
        if not stems:
            raise RuntimeError("No complete six-view clips")
        entries = [by_camera[c][stem] for stem in stems for c in CAMERAS]
        for e in entries:
            if len(e["frames"]) != 57 or by_camera[e["cam_short"]].get(f"{e['scene_name']}_clip{e['clip_idx']:03d}") != e:
                raise RuntimeError("Invalid ring entry")
        mapping = json.loads(classes.read_text())["by_split"]["val"]
        return entries, stems, {f"{stem}_{c}": mapping[stem] for stem in stems for c in CAMERAS}

    frozen = set((REPO / "joli_pipeline/data/ring150.txt").read_text().splitlines())
    entries, scene_sets = [], []
    for cam in CAMERAS:
        source = val / f'nuscenes_clips_val_traj_{cam}.json'
        selected = [e for e in json.loads(source.read_text())
                    if f"{e['scene_name']}_clip{e['clip_idx']:03d}" in frozen]
        scenes = {e['scene_name'] for e in selected}
        if len(selected) != 150 or len(scenes) != 150:
            raise RuntimeError(f'{source}: expected 150 unique scenes at the approved clip indices')
        scene_sets.append(scenes)
        for e in selected:
            if len(e['frames']) != 57 or e['cam_short'] != cam:
                raise RuntimeError(f'Invalid frame list/camera: {source}, {e["scene_name"]}')
            entries.append(e)
    if any(s != scene_sets[0] for s in scene_sets):
        raise RuntimeError('Camera scene sets differ')
    stems = sorted(frozen)
    mapping = json.loads(classes.read_text())['by_split']['val']
    expanded = {f'{s}_{c}': mapping[s] for s in stems for c in CAMERAS}
    return sorted(entries, key=lambda e: (e['scene_name'], e['cam_short'])), stems, expanded


def probe(path, matched=False):
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
        '-show_entries', 'stream=nb_read_frames,r_frame_rate,width,height,codec_name,pix_fmt', '-of', 'json', str(path)]))
    stream = info['streams'][0]
    n, d = map(int, stream['r_frame_rate'].split('/'))
    if int(stream['nb_read_frames']) != 57 or n / d != 12:
        raise RuntimeError(f'Expected 57 frames at 12 fps: {path}: {stream}')
    if path.name.endswith('_generated.mp4') and (stream['width'], stream['height']) != (768, 448):
        raise RuntimeError(f'Unexpected generated dimensions: {path}: {stream}')
    if matched and (stream['width'], stream['height'], stream['codec_name'], stream['pix_fmt']) != (768, 448, 'h264', 'yuv420p'):
        raise RuntimeError(f'Expected matched H.264/yuv420p 768x448 reference: {path}: {stream}')


def validate(directory, names, matched=False):
    actual = {p.name for p in directory.glob('*.mp4')}
    if actual != set(names):
        raise RuntimeError(f'{directory}: missing={len(set(names)-actual)}, extra={len(actual-set(names))}')
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda path: probe(path, matched), [directory / n for n in sorted(names)]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['prepare', 'match', 'score'], required=True)
    p.add_argument('--only', choices=['fid', 'fvd', 'cdfvd', 'fdd'], help='Score only this metric family at all horizons')
    p.add_argument('--fvd-horizons', type=int, nargs='+', default=[9, 16, 57],
                   help='Explicit FVD/KVD prefix lengths; unmodified I3D requires at least 9 frames')
    p.add_argument('--score-horizons', type=int, nargs='+', help='Score only these horizons without changing the saved protocol')
    p.add_argument('--cfg-no-first-frame', action=argparse.BooleanOptionalAction, default=True, help='Apply CFG to the first-frame anchor; use isolated outputs')
    p.add_argument('--all-clips', action='store_true')
    p.add_argument('--extended-metrics', action='store_true', help='Add cd-FVD and FDD')
    p.add_argument('--fid-horizons', type=int, nargs='+', default=[8, 16, 57])
    p.add_argument('--root', type=Path, default=REPO / 'joli_pipeline/outputs/ring6_eval150_clip000_v1')
    p.add_argument('--val', type=Path, default=Path('data/nuscenes_clips_ring/val'))
    p.add_argument('--dataroot', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--num-gpus', type=int, default=1)
    p.add_argument('--generated', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    a = p.parse_args()
    if a.num_gpus < 1 or any(h < 1 or h > 57 for h in a.fid_horizons):
        p.error('Invalid GPU count or frame horizons')
    if a.all_clips and a.root == REPO / 'joli_pipeline/outputs/ring6_eval150_clip000_v1':
        a.root = REPO / 'joli_pipeline/outputs/ring6_evalall_v1'
    if a.cfg_no_first_frame and a.root in (REPO / 'joli_pipeline/outputs/ring6_eval150_clip000_v1', REPO / 'joli_pipeline/outputs/ring6_evalall_v1'):
        a.root = a.root.with_name(a.root.name + '_cfgff_gs15')
    generated = a.generated.resolve()
    a.root = a.root.resolve()
    if a.phase in ('score', 'all') and a.only != 'fid':
        if any(h < 9 or h > 57 for h in a.fvd_horizons):
            p.error('I3D needs 9..57 frames. Explicitly select --fvd-horizons 9 16 57 '
                    'if that protocol is intended; FID/KID stay at 8/16/57.')
    entries, stems, mapping = selection(a.val, REPO / 'joli_pipeline/data/clip_classes.json', a.all_clips)
    a.root.mkdir(parents=True, exist_ok=True)
    stable_write(a.root / 'reference_entries.json', entries)
    stable_write(a.root / 'clip_classes.json', {'by_split': {'val': mapping}})
    stable_write(a.root / 'protocol.json', dict(run=RUN, step=10000, guidance=1.5, steps=50,
        seed=42, cfg='cross_attn_identity+first_frame' if a.cfg_no_first_frame else 'cross_attn_identity', horizons=a.fid_horizons, include_frame0=True,
        cameras=CAMERAS, stems=stems, clip_overrides={} if a.all_clips else {s.split("_clip")[0]: int(s.split("_clip")[1]) for s in stems if not s.endswith("_clip000")}, generated=str(generated),
        reference_sha256=hashlib.sha256((a.root / 'reference_entries.json').read_bytes()).hexdigest()))
    (a.root / 'stems.txt').write_text('\n'.join(stems) + '\n')
    py = sys.executable
    scripts = REPO / 'joli_pipeline/scripts'
    if a.extended_metrics or a.only in ('cdfvd', 'fdd'):
        stable_write(a.root / 'extended_metrics_protocol.json', dict(
            cdfvd_horizons=a.fid_horizons, fdd_horizons=a.fid_horizons,
            cdfvd_sampling='entire prefix; native temporal positional interpolation; tubelet size 2',
            cdfvd_odd_prefix='final unpaired frame dropped by native Conv3d',
            cdfvd_hw=[224, 224], cdfvd_precision='float16',
            fdd_hw=[224, 224], fdd_resize='bicubic squash antialias', fdd_precision='bfloat16',
            include_frame0=True, h36='36 frames at 12 fps; timestamps 0..35/12 seconds'))
    if a.phase in ('prepare', 'all'):
        for e in entries:
            for f in e['frames']:
                if not (a.dataroot / f).is_file():
                    raise FileNotFoundError(a.dataroot / f)
        real = a.root / 'real'
        # A complete, decoded reference set is reusable; partial sets are rebuilt.
        try:
            validate(real, [f'{s}.mp4' for s in mapping])
        except (RuntimeError, subprocess.CalledProcessError, KeyError, IndexError, ValueError):
            run(py, scripts / 'materialize_clip_mp4s.py',
                '--traj_json', a.root / 'reference_entries.json', '--dataroot', a.dataroot,
                '--out_dir', real, '--num_workers', 8, '--expect_frames', 57)
            validate(real, [f'{s}.mp4' for s in mapping])
    if a.phase in ('prepare', 'match', 'all'):
        validate(a.root / 'real', [f'{s}.mp4' for s in mapping])
        # Same builder, grid, quantization and writer as build_matched_references.sh --protocols nusc.
        # Keep the old raw references and scores intact for audit.
        run(py, scripts / 'build_vista_segments.py', '--phase', 'h25enc',
            '--enc_src', a.root / 'real', '--enc_out', a.root / 'real_matched',
            '--enc_hw', 448, 768, '--enc_fps', 12)
        validate(a.root / 'real_matched', [f'{s}.mp4' for s in mapping], matched=True)
    if a.phase in ('score', 'all'):
        validate(a.root / 'real_matched', [f'{s}.mp4' for s in mapping], matched=True)
        validate(generated, [f'{s}_generated.mp4' for s in mapping])
        stable_write(a.root / ('scoring_matched_v3_fvd_' + '_'.join(map(str, a.fvd_horizons)) + '.json'), dict(
            reference='real_matched', builder='build_vista_segments.py:h25enc',
            reference_hw=[448, 768], codec='h264/yuv420p', fps=12,
            fid_hw=[256, 448], i3d_hw=[224, 224], interp='bicubic', antialias=True,
            fid_horizons=a.fid_horizons, fvd_horizons=a.fvd_horizons,
            include_frame0=True, temporal_padding='none', i3d='original_unmodified'))
        if a.only != 'fid':
            stable_write(a.root / ('fvd_protocol_' + '_'.join(map(str, a.fvd_horizons)) + '.json'),
                         dict(horizons=a.fvd_horizons, frame0_included=True,
                              temporal_padding='none', i3d='original_unmodified'))
        metric_jobs = []
        for metric, horizons in [('fid', a.fid_horizons), ('fvd', a.fvd_horizons),
                                  ('cdfvd', a.fid_horizons), ('fdd', a.fid_horizons)]:
            if a.only == metric or (a.only is None and (metric in ('fid', 'fvd') or a.extended_metrics)):
                metric_jobs.extend((metric, h) for h in horizons)
        if a.score_horizons is not None:
            unknown = set(a.score_horizons) - {h for _, h in metric_jobs}
            if unknown:
                p.error(f'Scoring horizons absent from the protocol: {sorted(unknown)}')
            metric_jobs = [(metric, h) for metric, h in metric_jobs if h in a.score_horizons]
        gpu_ids = os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(map(str, range(a.num_gpus)))).split(',')
        if len(gpu_ids) < a.num_gpus:
            raise RuntimeError('Fewer visible GPUs than requested')
        (a.root / 'logs').mkdir(exist_ok=True)
        def score_worker(worker):
            failures = []
            # Each horizon belongs to one worker: report updates cannot race.
            horizons = sorted({h for _, h in metric_jobs})
            for metric, h in metric_jobs:
                # Keep H8/H9 together, leaving H16/H36/H57 on separate GPUs.
                group = 8 if h == 9 and 8 in horizons else h
                groups = sorted({8 if x == 9 and 8 in horizons else x for x in horizons})
                if groups.index(group) % a.num_gpus != worker:
                    continue
                common = ['--fake-mp4-dir', generated, '--real-mp4-dir', a.root / 'real_matched',
                    '--clip-classes-json', a.root / 'clip_classes.json', '--split', 'val',
                    '--output-txt', a.root / f'metrics_matched_H{h}.txt',
                    '--cache-dir', a.root / 'cache_matched_v2', '--max-frames', h, '--num-workers', 4]
                if metric in ('fid', 'fvd', 'cdfvd'):
                    common += ['--pre-crop', 448, 768, '--interp', 'bicubic']
                if metric in ('fid', 'fvd'):
                    common += ['--real-pool', 'matched']
                if metric == 'fid':
                    command = [py, scripts / 'compute_fid_kid.py', *common, '--resolution', 256, 448, '--batch-size', 64, '--ckpt-path', a.weights/'inception-2015-12-05.pt']
                elif metric == 'fvd':
                    command = [py, scripts / 'compute_fvd_kvd.py', *common, '--resolution', 224,
                               '--sequence-length', h, '--batch-size', 4, '--ckpt-path', a.weights/'i3d_torchscript.pt']
                elif metric == 'cdfvd':
                    command = [py, scripts / 'compute_cd_fvd.py', *common, '--sequence-length', h,
                               '--batch-size', 1, '--half-precision', '--ckpt-path',
                               a.weights / 'vit_g_hybrid_pt_1200e_ssv2_ft.pth']
                else:
                    command = [py, scripts / 'compute_fdd.py', *common, '--batch-size', 32, '--half-precision']
                log = a.root / 'logs' / f'{metric}_H{h}.log'
                print(f'[GPU {gpu_ids[worker]}] {metric} H{h} -> {log}', flush=True)
                with log.open('a') as output:
                    result = subprocess.run(list(map(str, command)),
                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu_ids[worker]},
                        stdout=output, stderr=subprocess.STDOUT)
                if result.returncode:
                    failures.append((metric, h, result.returncode))
            return failures
        with ThreadPoolExecutor(max_workers=a.num_gpus) as pool:
            failures = [f for result in pool.map(score_worker, range(a.num_gpus)) for f in result]
        if failures:
            raise SystemExit(f'Metric jobs failed: {failures}; completed scores were preserved')
        print(f'Completed all horizons: {a.root}', flush=True)


if __name__ == '__main__':
    main()
