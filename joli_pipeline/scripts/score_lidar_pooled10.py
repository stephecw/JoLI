"""Pool ten saved scans per caption0-1 clip in one exact LaGen MMD/JSD calculation."""
import argparse
import math
import json
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time

from build_lagen_eval_set import fingerprint, iter_records
from eval_lagen_mmd_jsd import file_hash as digest, write_json

def read(path):
    return json.loads(path.read_text())

def write(path, obj, frozen=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists() and read(path) != obj:
        raise ValueError(f"Changed protocol at {path}")
    write_json(path, obj)

def link(src, dst):
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    dst.symlink_to(src.resolve(strict=True))

@contextmanager
def lock(path):
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


MODELS = ('ltx', 'wan', 'multiview', 'multiview_lidar0')


def select_frames(row, entry, start):
    times, files = entry['lidar_timestamps'], entry['lidar_filenames']
    assert len(times) == len(files) == 57
    assert times[0] == row['lidar_timestamp'] and files[0] == row['lidar_filename']
    n = row.get('n_real_frames', 57)
    targets = [start + (4.5-start)*i/9 for i in range(10)]
    selected = []
    candidates = [i for i in range(n) if start <= (times[i]-times[0])/1e6 <= 4.5]
    assert len({files[i] for i in candidates}) >= 10, row['stem']
    for slot, target in enumerate(targets):
        idx = min(candidates, key=lambda i: abs((times[i]-times[0])/1e6-target))
        actual = (times[idx]-times[0])/1e6
        candidates = [i for i in candidates if files[i] != files[idx]]
        selected.append(dict(slot=slot, frame=idx, horizon_s=target, actual_horizon_s=actual,
                             filename=files[idx], timestamp=times[idx]))
    assert len({x['frame'] for x in selected}) == len({x['filename'] for x in selected}) == 10
    return selected


def prepare(model, start, manifest_path, lidar_json, generated, raw_root):
    source = read(manifest_path)
    assert source['count'] == len(source['rows']) == 1000
    assert fingerprint(source['rows']) == source['selection_sha256']
    assert len({r['stem'] for r in source['rows']}) == 1000
    entries = {f"{e['scene_name']}_clip{e['clip_idx']:03d}": e
               for e in read(lidar_json)}
    generation = read(generated/'lagen_generation.json')
    assert generation['num_cond_lidar_latent_frames'] == int(model == 'multiview_lidar0')
    assert generation['lidar_frame_indices'] == list(range(57))
    assert generation['selection_sha256'] == source['selection_sha256']
    clips = []
    for row in source['rows']:
        path = generated/(row['stem']+'_lidar.pt')
        assert path.is_file() and path.stat().st_size, path
        clips.append(dict(stem=row['stem'], scans=select_frames(row, entries[row['stem']], start)))
    names = {s['filename'] for c in clips for s in c['scans']}
    metadata = {d['filename']:d for d in iter_records(raw_root/'v1.0-trainval/sample_data.json') if d['filename'] in names}
    assert set(metadata) == names
    for clip in clips:
        for scan in clip['scans']:
            data = metadata[scan['filename']]
            assert data['timestamp'] == scan['timestamp']
            assert (raw_root/scan['filename']).is_file()
            scan['token'] = data['token']
    manifest = dict(model=model, count=10000, n_clips=1000, scans_per_clip=10, start_s=start,
                    end_s=4.5, selection_rule="nearest distinct raw scan within the closed time interval", clips=clips,
                    source_selection_sha256=source['selection_sha256'],
                    generation_sha256=digest(generated/'lagen_generation.json'), generation=generation,
                    n_unique_references=len(names),
                    protocol='Pooled scans, equal weight per clip; repeated raw sweeps across overlapping clips retained')
    manifest['selection_sha256'] = fingerprint(clips)
    out = generated/('pooled10_start'+('00' if start == 0 else '05'))
    write(out/'selection.json', manifest, frozen=True)
    print(f'{model}: 1000 clips / 10000 scans, {len(names)} unique references; {out}', flush=True)
    return generated, out, manifest


def export(generated, out, manifest, raw_root):
    import numpy as np
    import torch
    from eval_lagen_mmd_jsd import frame_points, get_ring_lut, RING_LUT_PATH, validate_histogram, require_bins
    _, elevations = get_ring_lut()
    lut_hash = digest(RING_LUT_PATH)
    gen, ref = out/'generated', out/'reference'
    gen.mkdir(exist_ok=True); ref.mkdir(exist_ok=True)
    names = [f'{c["stem"]}_{s["slot"]:02d}.bin' for c in manifest['clips'] for s in c['scans']]
    for directory in (gen, ref):
        assert not ({p.name for p in directory.glob('*.bin')}-set(names)), directory
    for i, clip in enumerate(manifest['clips']):
        stem = clip['stem']; src = generated/(stem+'_lidar.pt')
        source_hash = digest(src)
        receipt = out/'receipts'/(stem+'.json')
        binding = dict(source_sha256=source_hash, selection_sha256=manifest['selection_sha256'], ring_lut_sha256=lut_hash)
        cached = read(receipt) if receipt.exists() else None
        if cached:
            assert cached['binding'] == binding, f'Changed source/protocol: {stem}'
            for r in cached['rows']:
                assert digest(gen/r['name']) == r['generated_sha256']
                assert (ref/r['name']).resolve() == (raw_root/r['filename']).resolve()
                assert digest(ref/r['name']) == r['reference_sha256']
        else:
            payload = torch.load(src, map_location='cpu', weights_only=True)
            rows = []
            for scan in clip['scans']:
                name = f'{stem}_{scan["slot"]:02d}.bin'
                points = frame_points(payload, stem, elevations, scan['frame'])
                raw = raw_root/scan['filename']
                assert raw.stat().st_size % 20 == 0
                gt = np.fromfile(raw, dtype=np.float32).reshape(-1, 5)
                validate_histogram(gt[:,:3], generated=False, label=str(raw))
                tmp = gen/(name+'.tmp'); points.tofile(tmp); tmp.replace(gen/name)
                link(raw, ref/name)
                rows.append(dict(name=name, filename=scan['filename'], generated_sha256=digest(gen/name),
                                 reference_sha256=digest(raw)))
            del payload
            write(receipt, dict(binding=binding, rows=rows))
        if i % 25 == 0 or i == 999: print(f'Export validated {i+1}/1000 clips', flush=True)
    require_bins(gen, names); require_bins(ref, names)
    write(out/'export.complete.json', dict(selection_sha256=manifest['selection_sha256'], count=10000, ring_lut_sha256=lut_hash))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--start', type=float, choices=(0., .5), required=True)
    p.add_argument('--processes', type=int, default=32)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--lidar-json', type=Path, required=True)
    p.add_argument('--generated', type=Path, required=True)
    p.add_argument('--dataroot', type=Path, required=True)
    a = p.parse_args()
    assert a.processes > 0
    with lock(a.generated / f'pooled10_{a.model}_{a.start}.lock'):
        generated, out, manifest = prepare(a.model, a.start, a.manifest, a.lidar_json, a.generated, a.dataroot)
        if a.prepare_only: return
        export(generated, out, manifest, a.dataroot)
        from eval_lagen_mmd_jsd import official_metrics, process_parallel_disc
        official = official_metrics()
        official._disc = process_parallel_disc(official, a.processes)
        args = (str(out/'generated'), str(out/'reference'), 10000)
        for metric in ('JSD', 'MMD'):
            target = out/(metric.lower()+'.json')
            if target.exists():
                result = read(target)
                assert result['selection_sha256'] == manifest['selection_sha256']
                assert math.isfinite(result['value'])
                continue
            print(f'Computing pooled {metric} on 10000 + 10000 scans', flush=True)
            begin = time.monotonic()
            value = float(getattr(official, 'calculate_'+metric.lower())(*args))
            assert math.isfinite(value)
            write(target, dict(value=value, selection_sha256=manifest['selection_sha256'], seconds=time.monotonic()-begin))
        jsd, mmd = read(out/'jsd.json')['value'], read(out/'mmd.json')['value']
        result = dict(status='complete', model=a.model, selection_sha256=manifest['selection_sha256'],
                      n_generated=10000, n_reference=10000, n_unique_references=manifest['n_unique_references'],
                      n_clips=1000, scans_per_clip=10, start_s=a.start, end_s=4.5,
                      MMD=mmd, JSD=jsd, MMD_times_1e4=mmd*1e4, JSD_times_1e2=jsd*1e2)
        write(out/'scores.json', result)
        print(result, flush=True)


if __name__ == '__main__':
    main()
