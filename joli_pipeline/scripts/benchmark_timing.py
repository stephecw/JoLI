#!/usr/bin/env python3
"""Ten architecture timings + nine RGB generation timings, one A100 40 GB.

Each cell runs in a fresh process. Preflight resolves inputs/checkpoints into an immutable
manifest; failed/OOM cells remain explicit and make the overall command fail. No training,
optimizer step, evaluation metric, or existing generation directory is touched.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import traceback
from timing_study.common import write_json

ROOT = Path(__file__).resolve().parents[2]
CAMS = ['front', 'left', 'backleft', 'back', 'backright', 'right']
ARMS = {
    'rgb': ('ltx', 1, None, 0),
    'dual_lidar': ('ltx', 1, None, 0),
    'wan_dual': ('wan-high', 1, None, 0),
    'ring_local_t1': ('mv', 6, 1, 1),
}
GEN_ARMS = list(ARMS)


def cells(suite, only):
    selected = []
    if suite in ('all', 'micro'):
        selected += [('micro', a) for a in ARMS]
    if suite in ('all', 'generation'):
        selected += [('generation', a) for a in GEN_ARMS]
    if only:
        names = only.split(',')
        unknown = set(names) - set(ARMS) - set(GEN_ARMS)
        if unknown:
            raise ValueError(f'Unknown arms: {sorted(unknown)}')
        selected = [(p, a) for p, a in selected if a in names]
    if not selected:
        raise ValueError('Empty selection')
    return selected


def check_file(path):
    p = Path(path).expanduser().resolve()
    if not p.is_file() or p.stat().st_size == 0:
        raise FileNotFoundError(p)
    return str(p)


def checkpoint(run, single=False):
    prefix = 'single' if single else 'dual'
    candidates = sorted(run.glob('lora_weights_step_*.safetensors'),
                        key=lambda p: int(p.stem.rsplit('_', 1)[1]), reverse=True)
    for p in candidates:
        step = int(p.stem.rsplit('_', 1)[1])
        companion = run / f'{prefix}_branch_modules_step_{step:05d}.safetensors'
        if not companion.is_file():
            continue
        for f in (p, companion):
            with f.open('rb') as stream:
                n = struct.unpack('<Q', stream.read(8))[0]
                if n > 16*1024*1024:
                    raise ValueError(f'Invalid safetensors header: {f}')
                header = json.loads(stream.read(n))
            size = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
            if f.stat().st_size != 8+n+size:
                raise ValueError(f'Truncated checkpoint: {f}')
        return str(p.resolve()), str(companion.resolve()), step
    raise FileNotFoundError(f'No complete checkpoint pair in {run}')


def entry(path, stem):
    for e in json.loads(Path(path).read_text()):
        if f"{e['scene_name']}_clip{e['clip_idx']:03d}" == stem:
            return e
    raise ValueError(f'{stem} missing in {path}')


def build_manifest(args, out):
    from timing_study.bootstrap import configure_ltx_imports
    configure_ltx_imports(ROOT)
    chosen = cells(args.suite, args.only)
    daf = Path(args.data_root).expanduser().resolve()
    bench = ROOT/'joli_pipeline/benchmark'
    m = dict(schema=1, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             root=str(ROOT), stem=args.stem, cells=chosen, arms={}, raw={}, seed=42,
             steps=2 if args.smoke else args.steps, smoke=args.smoke,
             warmup=1 if args.smoke else args.warmup,
             micro_reps=1 if args.smoke else args.micro_reps,
             gen_reps=1 if args.smoke else args.gen_reps, guidance=args.guidance,
             require_a100=not getattr(args, 'allow_any_gpu', False), output=str(out),
             scope={'generation': 'initial neural encoding + denoising + RGB decode; files/weights excluded',
                    'cached': 'initial conditions cached; generated intermediate encodings remain live',
                    'micro': 'synthetic tensors at real grids; model forward, loss and backward separately',
                    'weights': 'real checkpoints; ring attention connectivity changed after strict loading; timing ablations only'})
    ltx = sorted({a for _, a in chosen if a in ARMS})
    for a in ltx:
        recipe, nc, nb, radius = ARMS[a]
        import yaml
        cfg = check_file(ROOT/'configs'/f'{recipe}.yaml')
        settings = yaml.safe_load(Path(cfg).read_text())
        cp, modules, step = checkpoint(Path(args.weights_root)/Path(settings['output_dir']).name/'checkpoints')
        if a == 'wan_dual':
            base = Path(os.environ.get('WAN_CKPT_DIR', ROOT/'ckpts/wan_models/Wan2.1-T2V-1.3B')).resolve()
            for name in ['diffusion_pytorch_model.safetensors','Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth']:
                check_file(base/name)
            m['arms'][a] = dict(config=cfg, checkpoint=cp, modules=modules, step=step, cameras=1,
                                neighbors=None,time_radius=0,rgb_grid=[15,28,48],other_grid=[15,4,64],
                                latent_dim=64,text_len=512,wan_ckpt=str(base),
                                checkpoint_usage='timing at phase-2 resolution; checkpoint may be from phase 1')
            continue
        m['arms'][a] = dict(config=cfg, checkpoint=cp, modules=modules, step=step,
                            cameras=nc, neighbors=nb, time_radius=radius,
                            rgb_grid=[8,14,24], other_grid=[8,14,24] if a=='dual_depth' else [8,8,32])
    needs_gen = {a for p,a in chosen if p=='generation'}
    if needs_gen:
        raw = m['raw']
        rows = json.loads((daf/'nuscenes_clips/val/dataset.json').read_text())
        raw['prompt'] = next(row['caption'] for row in rows if Path(row['media_path']).stem == args.stem)
        e = entry(daf/'nuscenes_clips/val/nuscenes_clips_val_cam.json', args.stem)
        tr = entry(daf/'nuscenes_clips/val/nuscenes_clips_val_traj.json', args.stem)
        raw['front'] = dict(camera=e, image=check_file(Path(args.nuscenes_root)/tr['frames'][0]))
        raw['lidar'] = entry(daf/'nuscenes_clips/val/nuscenes_clips_val_lidar.json', args.stem)
        raw['lut'] = check_file(ROOT/'joli_pipeline/src/nuscenes_lidar_ring_lut.npz')
        if 'ring_local_t1' in needs_gen:
            raw['ring'] = []
            for c in CAMS:
                e = entry(daf/f'nuscenes_clips_ring/val/nuscenes_clips_val_cam_{c}.json', args.stem)
                tr = entry(daf/f'nuscenes_clips_ring/val/nuscenes_clips_val_traj_{c}.json', args.stem)
                raw['ring'].append(dict(camera=e, image=check_file(Path(args.nuscenes_root)/tr['frames'][0])))
    paths = list((ROOT/'joli_pipeline/scripts/timing_study').glob('*.py')) + [Path(__file__)]
    paths += [ROOT/'joli_pipeline/scripts/generate_val_dual.py', ROOT/'joli_pipeline/src/ltx_dual_branch_patch.py',
              ROOT/'LTX-Video-Trainer/src/ltxv_trainer/trainer.py', ROOT/'joli_pipeline/scripts/generate_val_dual_wan.py', ROOT/'joli_pipeline/src/wan_dual_branch_patch.py',
              ROOT/'joli_pipeline/src/wan_utils.py',
              ROOT/'LTX-Video-Trainer/src/ltxv_trainer/training_strategies.py',
              ]
    paths += [Path(spec['config']) for spec in m['arms'].values() if 'config' in spec]
    m['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return m


def verify_sources(m):
    for relative, expected in m['source_sha256'].items():
        path = Path(m['root']) / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Source changed after preflight: {relative}; start a new study')


def summarize_run(m):
    rows = []
    for phase, arm in m['cells']:
        p = Path(m['output'])/f'{phase}_{arm}.json'
        r = json.loads(p.read_text()) if p.is_file() else dict(status='missing')
        row = dict(phase=phase, arm=arm, status=r['status'], smoke=m['smoke'])
        spec=m['arms'].get(arm,{})
        for key in ('width','height','frames','fps','cameras','steps','steps_per_round','guidance','dtype'):
            row[key]=r.get(key,spec.get(key,''))
        row['checkpoint']=spec.get('checkpoint','')
        row['gpu']=r.get('env',{}).get('gpu','')
        row['rgb_grid']=str(spec.get('rgb_grid',''))
        row['other_grid']=str(spec.get('other_grid',''))
        for key in ['forward','backward','loss','generation_cached','generation_total']:
            if key in r:
                for k in ['mean','std','median','p95']:
                    row[f'{key}_{k}_s'] = r[key]['wall_s'][k]
                row[f'{key}_peak_gib'] = max(r[key]['allocated_gib']['samples'])
        if 'pipeline_flops' in r:
            row['generation_tflops'] = r['pipeline_flops']['total_tflops']
        row['error'] = r.get('error','')
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (Path(m['output'])/'summary.csv').open('w') as f:
        w=csv.DictWriter(f, fieldnames=keys);w.writeheader();w.writerows(rows)
    write_json(Path(m['output'])/'summary.json', rows)
    return all(r['status']=='ok' for r in rows)


def worker(m, phase, arm):
    from timing_study.common import gpu_info
    target=Path(m['output'])/f'{phase}_{arm}.json'
    r=dict(status='running', phase=phase, arm=arm, stem=m['stem'], smoke=m['smoke'])
    write_json(target,r)
    try:
        verify_sources(m)
        r['env']=gpu_info(m['require_a100'])
        from timing_study.ltx import run
        r.update(run(m,phase,arm))
        if os.environ.get('WM_FLOPS_DIR') and phase != 'ego':
            name = arm
            if not list(Path(os.environ['WM_FLOPS_DIR']).glob(f'{name}_*.json')):
                raise RuntimeError(f'No FLOP receipt produced for {name}')
        if os.environ.get('PIPELINE_FLOPS_DIR') and 'pipeline_flops' not in r:
            raise RuntimeError('No complete pipeline FLOP receipt produced')
        r['status']='ok'
    except Exception as e:
        import torch
        r.update(status='oom' if isinstance(e,torch.cuda.OutOfMemoryError) else 'error',
                 error=str(e),traceback=traceback.format_exc())
        traceback.print_exc()
    write_json(target,r)
    return r['status']=='ok'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['preflight','run','worker','summarize'],default='run')
    p.add_argument('--suite',choices=['all','micro','generation'],default='all')
    p.add_argument('--only',default='')
    p.add_argument('--stem',default='scene-0003_clip000')
    p.add_argument('--out',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--worker-phase',default='micro')
    p.add_argument('--arm')
    p.add_argument('--data-root',default=str(ROOT))
    p.add_argument('--nuscenes-root',default='data/nuscenes')
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--guidance',type=float,default=1.5)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--micro-reps',type=int,default=20)
    p.add_argument('--gen-reps',type=int,default=5)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--weights-root', type=Path, default=ROOT/'outputs')
    p.add_argument('--allow-any-gpu', action='store_true',
                   help='Skip A100 40 GB restriction (e.g. FLOP counting); still require one CUDA GPU')
    args=p.parse_args()
    if os.environ.get('PIPELINE_FLOPS_DIR') and args.phase not in ('worker', 'summarize'):
        if os.environ.get('WM_FLOPS_DIR') or args.smoke or args.suite != 'generation':
            p.error('Pipeline FLOPs require generation suite, full steps, and no WM_FLOPS_DIR')
    if min(args.steps,args.micro_reps,args.gen_reps)<1 or args.warmup<1:
        p.error('Positive steps/repetitions and at least one warmup required')
    if args.phase in ('worker','summarize'):
        if not args.manifest:p.error('--manifest required')
        m=json.loads(args.manifest.read_text())
        ok=worker(m,args.worker_phase,args.arm) if args.phase=='worker' else summarize_run(m)
        raise SystemExit(0 if ok else 1)
    out=(args.out or ROOT/'joli_pipeline/outputs/timing_study'/time.strftime('%Y%m%dT%H%M%S')).resolve()
    if (out/'manifest.json').exists():
        raise SystemExit(f'Refusing to mix results: {out} already has a manifest; choose a new --out')
    out.mkdir(parents=True,exist_ok=True)
    m=build_manifest(args,out)
    manifest=out/'manifest.json';write_json(manifest,m)
    print(f'PREFLIGHT OK: {len(m["cells"])} cells; {manifest}',flush=True)
    if args.phase=='preflight':return
    # Prevent unrelated Accelerate configuration from launching distributed work.
    env=dict(os.environ, WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false', LTXV_RING_LOCAL_IMPL='blocks')
    for key in ('RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
        env.pop(key,None)
    for phase,arm in m['cells']:
        stage = phase
        cmd = [sys.executable, str(Path(__file__).resolve()), '--phase', 'worker', '--manifest', str(manifest),
               '--worker-phase', stage, '--arm', arm]
        with (out / f'{phase}_{arm}.log').open('w') as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if m['smoke'] and result.returncode:
            print('Smoke stopped at first failure; remaining cells are unmeasured.',flush=True)
            break
    ok=summarize_run(m)
    print(f'Results: {out}/summary.csv',flush=True)
    raise SystemExit(0 if ok else 1)

if __name__=='__main__':main()
