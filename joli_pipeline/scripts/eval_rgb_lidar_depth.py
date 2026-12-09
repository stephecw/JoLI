"""OccAny whole-clip depth cache and paired RGB/LiDAR evaluation on nuScenes val."""
from __future__ import annotations
import argparse
import hashlib
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json
from pathlib import Path
from _occany_paths import DEFAULT_OCCANY_CKPT, DEFAULT_OCCANY_REPO
import sys
import numpy as np

N = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(N))
from src.lidar_rgb import camera_from_lidar, image_geometry
from src.rgb_lidar_depth import compare_depth, average


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def signature(p):
    s = p.stat()
    return [str(p.resolve()), s.st_size, s.st_mtime_ns]


def entries(p):
    return {f"{r['scene_name']}_clip{int(r['clip_idx']):03d}": r for r in read(p)}


def save_preview(rgb_path, depth, sparse, prefix):
    """RGB overlay, estimated depth and projected LiDAR, same fixed 0..80m colours."""
    from PIL import Image, ImageDraw
    from _video_io import read_all_frames
    frames = read_all_frames(rgb_path)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    h,w = depth.shape[1:]
    canvas = Image.new('RGB', (w*3,h*len(sparse)), 'white')
    def colour(z):
        x = np.clip(np.nan_to_num(z, posinf=80)/80,0,1)
        return (np.stack([1-x,1-np.abs(2*x-1),x],axis=-1)*255).astype(np.uint8)
    for i,(t,z) in enumerate(sparse.items()):
        rgb = Image.fromarray(frames[t]).resize((w,h),Image.Resampling.BICUBIC)
        overlay = np.array(rgb).copy()
        mask = np.isfinite(z)
        colors = colour(z)
        overlay[mask] = colors[mask]
        lidar = np.zeros((h,w,3),np.uint8);lidar[mask]=colors[mask]
        for j,(array,label) in enumerate([(overlay,'RGB + LiDAR'),(colour(depth[t]),'OccAny z'),(lidar,'LiDAR z')]):
            panel=Image.fromarray(array)
            ImageDraw.Draw(panel).text((6,6),f'{label} | frame {t} | 0..80 m',fill='white',stroke_width=1,stroke_fill='black')
            canvas.paste(panel,(j*w,i*h))
    canvas.save(str(prefix)+'.png')
    np.savez_compressed(str(prefix)+'.npz',frames=np.array(list(sparse)),
                        lidar_z=np.stack(list(sparse.values())),occany_z=depth[list(sparse)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rgb-dir', type=Path, required=True)
    p.add_argument('--lidar-dir', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--val', type=Path, default=Path('data/nuscenes_clips/val'))
    p.add_argument('--phase', choices=['preflight', 'depth', 'score', 'merge'], required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=3)
    p.add_argument('--require-lidar', action='store_true')
    p.add_argument('--limit', type=int, default=0, help='Isolated smoke output required by launcher')
    p.add_argument('--occany-repo', type=Path, default=DEFAULT_OCCANY_REPO)
    p.add_argument('--occany-ckpt', type=Path, default=DEFAULT_OCCANY_CKPT)
    a = p.parse_args()
    assert 0 <= a.shard < a.shards
    cams = entries(a.val/'nuscenes_clips_val_cam.json')
    lids = entries(a.val/'nuscenes_clips_val_lidar.json')
    stems = sorted(cams)
    assert len(stems) == 1348 and set(stems) == set(lids)
    if a.limit:
        stems = stems[:a.limit]
    a.lidar_dir = a.lidar_dir or a.rgb_dir
    rgb_names = {p.name for p in a.rgb_dir.iterdir()}
    lidar_names = {p.name for p in a.lidar_dir.iterdir()}
    for s in stems:
        assert s+'_generated.mp4' in rgb_names, s
    present = sum(s+'_lidar.pt' in lidar_names for s in stems)
    print(f'{len(stems)} RGB clips; {present}/{len(stems)} LiDAR clips; phase={a.phase}', flush=True)
    if a.require_lidar or a.phase in ('score', 'merge'):
        assert present == len(stems), f'Missing paired LiDAR: {present}/{len(stems)}'
    if a.phase == 'preflight':
        assert (a.occany_ckpt).is_file()
        return
    if a.phase == 'merge':
        records = [read(a.output/'scores'/(s+'.json')) for s in stems]
        for s, r in zip(stems, records):
            assert r['stem'] == s and r['protocol'] == records[0]['protocol']
            assert r['rgb'] == signature(a.rgb_dir/(s+'_generated.mp4'))
            assert r['lidar'] == signature(a.lidar_dir/(s+'_lidar.pt'))
        write(a.output/'summary.json', dict(protocol=records[0]['protocol'], clips=len(records),
              all_frames=average([average(r['frames']) for r in records]),
              future=average([r['future'] for r in records]),
              frame0=average([r['frame0'] for r in records]), per_clip=records))
        print(a.output/'summary.json', flush=True)
        return
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from compute_depth_consistency import add_occany_paths, load_occany, occany_depth, load_frames
    from src.range_image import get_ring_lut, RangeImageConfig
    from src.viz_dual import frame_points
    model = None
    ckpt = a.occany_ckpt
    _, elev = get_ring_lut()
    protocol = dict(version=1, estimator='OccAny+ recon 1B whole 57-frame clip FP32',
        work_hw=[294,518], rgb_hw=[448,768], image_transform='center_crop',
        z_range_m=[0.1,80], zbuffer='closest per depth pixel, rounded pixel centres',
        scale_alignment=False, aggregation='equal frames then equal clips; future excludes frame0',
        checkpoint=signature(ckpt), geometry='per-sensor capture poses in common ego0')
    for s in stems[a.shard::a.shards]:
        rgb = a.rgb_dir/(s+'_generated.mp4')
        cache = a.output/'depth'/(s+'.pt')
        meta = dict(rgb=signature(rgb), protocol=protocol)
        if a.phase == 'depth':
            if cache.exists():
                saved = torch.load(cache, map_location='cpu', weights_only=True)
                assert saved['meta'] == meta, f'Stale depth cache: {cache}'
                assert saved['depth'].shape == (57,294,518)
                continue
            if model is None:
                add_occany_paths(a.occany_repo)
                model = load_occany(ckpt, (294,518), 'cuda')
            frames, native = load_frames(rgb, (448,768), (294,518), None)
            assert native == (448,768) and len(frames) == 57, (s,native,len(frames))
            depth = occany_depth(model, frames, 'cuda', 0, 'clip').cpu()
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix('.pt.tmp')
            torch.save(dict(depth=depth, meta=meta), tmp)
            tmp.replace(cache)
            print('depth',s,flush=True)
            continue
        lidar = a.lidar_dir/(s+'_lidar.pt')
        if not lidar.is_file():
            raise FileNotFoundError(f'Missing paired generated LiDAR: {lidar}')
        saved = torch.load(cache, map_location='cpu', weights_only=True)
        assert saved['meta'] == meta, f'Stale depth cache: {cache}'
        depth = saved['depth'].float().numpy()
        data = torch.load(lidar, map_location='cpu', weights_only=True)
        ri = data['range_image'].float().cpu()
        assert tuple(ri.shape) in ((57,3,256,1024),(57,3,32,1024)), ri.shape
        assert data['frame_indices'] == list(range(57))
        cam, lid = cams[s], lids[s]
        side = a.lidar_dir/(s+'_geometry.json')
        if side.exists():
            g = read(side)
            cam, lid = g.get('camera') or cam, g.get('lidar') or lid
        assert len(cam['T_ego0_ego']) == len(lid['T_ego0_ego']) == 57
        K,_ = image_geometry(cam['cam_intrinsics'], cam['src_hw'], (448,768))
        K,_ = image_geometry(K, (448,768), (294,518), 'resize')
        cfg = RangeImageConfig(H_up=int(ri.shape[2]))
        rows = []
        previews = {}
        for t in range(57):
            row,sparse = compare_depth(frame_points(ri,t,elev,cfg), camera_from_lidar(cam,lid,t), K, depth[t])
            rows.append(dict(frame=t, **row))
            if s in stems[:3] and t in (0,12,24,36,48):
                previews[t] = sparse
        result = dict(stem=s, rgb=signature(rgb), lidar=signature(lidar), protocol=protocol,
                      calibration_sha256=hashlib.sha256(json.dumps([cam,lid],sort_keys=True).encode()).hexdigest(),
                      frames=rows, future=average(rows[1:]), frame0=rows[0])
        write(a.output/'scores'/(s+'.json'), result)
        if previews:
            save_preview(rgb, depth, previews, a.output/'previews'/s)
        print('score', s, average(rows), flush=True)


if __name__ == '__main__':
    main()
