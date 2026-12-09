"""Real nuScenes RGB/raw LiDAR control for the generated RGB--LiDAR depth protocol."""
from pathlib import Path
from _occany_paths import DEFAULT_OCCANY_CKPT, DEFAULT_OCCANY_REPO
import argparse
import hashlib
import json
import numpy as np
from eval_rgb_lidar_depth import N, entries, read, write, signature
from src.lidar_rgb import camera_from_lidar, image_geometry
from src.rgb_lidar_depth import compare_depth, average


def load_real_frames(path, cam):
    import torch
    import torch.nn.functional as F
    from _video_io import read_all_frames
    from compute_depth_consistency import IMAGENET_MEAN, IMAGENET_STD
    arr = read_all_frames(path)
    assert len(arr) == 57 and tuple(arr.shape[1:3]) == tuple(cam['src_hw'])
    _, (rh, rw, top, left) = image_geometry(cam['cam_intrinsics'], cam['src_hw'], (448,768))
    # Same integer resize and floor-centred crop as the training video processor.
    x = torch.from_numpy(arr).permute(0,3,1,2).float()/255
    x = F.interpolate(x, size=(rh,rw), mode='bicubic', align_corners=False, antialias=True).clamp_(0,1)
    x = x[:,:,top:top+448,left:left+768]
    x = F.interpolate(x, size=(294,518), mode='bicubic', align_corners=False, antialias=True).clamp_(0,1)
    return ((x-IMAGENET_MEAN)/IMAGENET_STD).contiguous()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val', type=Path, default=Path('data/nuscenes_clips/val'))
    p.add_argument('--dataroot', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--output', type=Path, default=N/'metrics_rgb_lidar_depth/real_val_raw_lidar_depth_v1')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--smoke', action='store_true')
    a=p.parse_args()
    cams=entries(a.val/'nuscenes_clips_val_cam.json'); lids=entries(a.val/'nuscenes_clips_val_lidar.json')
    videos={Path(r['media_path']).stem:a.val/r['media_path'] for r in read(a.val/'dataset.json')}
    assert len(cams)==1348 and set(cams)==set(lids)==set(videos)
    stems=sorted(cams)
    if a.smoke:
        stems=stems[:3];a.output=a.output.with_name(a.output.name+'_smoke3')
    # Directory inventories avoid tens of thousands of individual network stats.
    available={str(f.relative_to(a.dataroot)) for d in ['samples/LIDAR_TOP','sweeps/LIDAR_TOP'] for f in (a.dataroot/d).glob('*.bin')}
    video_names={f.name for f in a.val.iterdir()}
    for s in stems:
        assert videos[s].name in video_names, videos[s]
        assert len(cams[s]['T_ego0_ego'])==len(lids[s]['T_ego0_ego'])==len(lids[s]['lidar_filenames'])==57
        missing=set(lids[s]['lidar_filenames'])-available
        assert not missing, (s,sorted(missing)[:3])
    ckpt=DEFAULT_OCCANY_CKPT
    assert ckpt.is_file()
    print(f'Preflight OK: {len(stems)} real videos, all 57 paired raw sweeps per clip; output={a.output}',flush=True)
    if a.preflight:return
    import torch
    from compute_depth_consistency import add_occany_paths, load_occany, occany_depth
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    protocol=dict(version=1, estimator='OccAny+ recon 1B whole 57-frame clip FP32',
        work_hw=[294,518],rgb_hw=[448,768],image_transform='center_crop',z_range_m=[0.1,80],
        zbuffer='closest per depth pixel, rounded pixel centres',scale_alignment=False,
        aggregation='equal frames then equal clips; future excludes frame0',checkpoint=signature(ckpt),
        geometry='per-sensor capture poses in common ego0',lidar_source='raw measured xyz; no VAE, range clipping or range-image quantization')
    model=None;records=[]
    for i,s in enumerate(stems):
        cam,lid=cams[s],lids[s]
        scans=[a.dataroot/f for f in lid['lidar_filenames']]
        meta=dict(rgb=signature(videos[s]),protocol=protocol,
            calibration_sha256=hashlib.sha256(json.dumps([cam,lid],sort_keys=True).encode()).hexdigest())
        source=[signature(f) for f in scans]
        score=a.output/'scores'/(s+'.json'); cache=a.output/'depth'/(s+'.pt')
        if score.exists():
            r=read(score)
            assert r['meta']==meta and r['lidar']==source, f'Stale score: {score}'
            records.append(r);continue
        if cache.exists():
            saved=torch.load(cache,map_location='cpu',weights_only=True)
            assert saved['meta']==meta, f'Stale depth: {cache}'
            depth=saved['depth']
        else:
            if model is None:
                add_occany_paths(DEFAULT_OCCANY_REPO);model=load_occany(ckpt,(294,518),'cuda')
            depth=occany_depth(model,load_real_frames(videos[s],cam),'cuda',0,'clip').cpu()
            cache.parent.mkdir(parents=True,exist_ok=True)
            tmp=cache.with_suffix('.pt.tmp');torch.save(dict(depth=depth,meta=meta),tmp);tmp.replace(cache)
        assert tuple(depth.shape)==(57,294,518)
        K,_=image_geometry(cam['cam_intrinsics'],cam['src_hw'],(448,768))
        K,_=image_geometry(K,(448,768),(294,518),'resize')
        rows=[]
        for t,f in enumerate(scans):
            xyz=np.fromfile(str(f),dtype=np.float32).reshape(-1,5)[:,:3]
            xyz=xyz[np.isfinite(xyz).all(axis=1)]
            row,_=compare_depth(xyz,camera_from_lidar(cam,lid,t),K,depth[t].numpy())
            rows.append(dict(frame=t,**row))
        r=dict(stem=s,meta=meta,lidar=source,frames=rows,future=average(rows[1:]),frame0=rows[0])
        write(score,r);records.append(r)
        print(f'[{i+1}/{len(stems)}] {s}: {average(rows)}',flush=True)
    write(a.output/'summary.json',dict(protocol=protocol,clips=len(records),all_frames=average([average(r['frames']) for r in records]),
              future=average([r['future'] for r in records]),frame0=average([r['frame0'] for r in records]),per_clip=records))
    print('Completed:',a.output/'summary.json',flush=True)


if __name__=='__main__':main()
