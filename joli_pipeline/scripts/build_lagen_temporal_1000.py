"""Extend the frozen 995 temporal starts with five valid, precomputed keyframe starts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_lagen_eval_set import ValMetadata, fingerprint, make_plan
from eval_lagen_mmd_jsd import file_hash, load_selection, write_json
from src.lidar_temporal_metrics import sample_timeline

FOLDERS = ('conditions', 'latents', 'lidar_grid', 'ray_geom_rgb', 'ray_geom_lidar', 'raxel_latents_s50')


def indexed(path):
    rows = json.loads(path.read_text())
    return {f"{r['scene_name']}_clip{r['clip_idx']:03d}": r for r in rows}


def freeze_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Refusing to replace existing data: {path}')
        return
    write_json(path, value)


def link(path, source):
    source = source.resolve(strict=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if not path.samefile(source):
            raise ValueError(f'Existing link differs: {path}')
    else:
        path.symlink_to(source)


def choose_extra(candidates, original, vista_map, lidars, vista, count=5):
    """Candidate order is seeded; eligibility never depends on generated scores."""
    excluded = {r['sample_token'] for r in original['rows']}
    extra = []
    for row in candidates:
        if row['sample_token'] in excluded:
            continue
        stem = row['stem']
        mapping, entry = vista_map[stem], lidars[stem]
        if not mapping['fits_57'] or mapping['start_idx'] != row['start_idx']:
            continue
        # Reuse VISTA geometry only when its first sweep is already the paired keyframe.
        if (mapping['caption_from'] != row['caption_from'] or entry['num_frames'] != 57
                or entry['lidar_filenames'][0] != row['lidar_filename']
                or entry['lidar_timestamps'][0] != row['lidar_timestamp']):
            continue
        try:
            ids, _ = sample_timeline(entry['lidar_timestamps'], tolerance_s=0.06)
        except ValueError:
            continue
        if len(ids) < 5 or not all((vista / '.precomputed' / f / (stem + '.pt')).is_file()
                                  for f in FOLDERS if f != 'lidar_grid'):
            continue
        extra.append(row)
        if len(extra) == count:
            return extra
    raise ValueError(f'Only {len(extra)} compatible extra starts found; need {count}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-val', type=Path, required=True)
    p.add_argument('--source-manifest', type=Path, required=True, help='Frozen eligible 995 starts')
    p.add_argument('--vista-val', type=Path, required=True)
    p.add_argument('--caption-root', type=Path, required=True)
    p.add_argument('--dataroot', type=Path, default=Path('data/nuscenes'))
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    source = load_selection(args.source_manifest, 995)
    original = load_selection(args.original_val / 'selection.json', 1000)
    if (source['parent_selection_sha256'] != original['selection_sha256']
            or source['lidar_json_sha256'] != file_hash(args.original_val / 'nuscenes_clips_val_lidar.json')):
        raise ValueError('The frozen parent or its metadata changed')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    extra_path = args.output_dir / 'additional_starts.json'
    vista_lidar = indexed(args.vista_val / 'nuscenes_clips_val_lidar.json')
    mapping = {r['stem']: r for r in json.loads((args.vista_val / 'vista_clip_map.json').read_text())}
    if extra_path.exists():
        extra = json.loads(extra_path.read_text())
        if choose_extra(extra, original, mapping, vista_lidar, args.vista_val) != extra:
            raise ValueError('Saved additions are no longer eligible')
    else:
        metadata = ValMetadata(args.dataroot)
        population, _ = make_plan(metadata, args.caption_root, original['eligible_count'], 0)
        extra = choose_extra(population['rows'], original, mapping, vista_lidar, args.vista_val)
        freeze_json(extra_path, extra)
    rows = source['rows'] + extra
    if len({r['stem'] for r in rows}) != 1000 or len({r['sample_token'] for r in rows}) != 1000:
        raise ValueError('The final population must contain 1000 unique starts')
    val = args.output_dir / 'dataset/val'
    val.mkdir(parents=True, exist_ok=True)
    parent_stems = {r['stem'] for r in source['rows']}
    for modality in ('cam', 'traj', 'lidar'):
        name = f'nuscenes_clips_val_{modality}.json'
        old = indexed(args.original_val / name)
        new = vista_lidar if modality == 'lidar' else indexed(args.vista_val / name)
        combined = [old[r['stem']] if r['stem'] in parent_stems else new[r['stem']] for r in rows]
        if modality == 'lidar':
            for row, entry in zip(rows, combined):
                if entry['lidar_filenames'][0] != row['lidar_filename']:
                    raise ValueError('Mismatched initial LiDAR')
                sample_timeline(entry['lidar_timestamps'], tolerance_s=0.06)
        freeze_json(val / name, combined)
    datasets = {base: {Path(r['media_path']).stem: r for r in json.loads((base / 'dataset.json').read_text())}
                for base in (args.original_val, args.vista_val)}
    dataset = []
    for row in rows:
        stem = row['stem']
        base = args.original_val if stem in parent_stems else args.vista_val
        dataset.append(datasets[base][stem])
        if (base / (stem + '.mp4')).is_file():
            link(val / (stem + '.mp4'), base / (stem + '.mp4'))
        for folder in FOLDERS:
            src = base / '.precomputed' / folder / (stem + '.pt')
            if folder == 'lidar_grid' and stem not in parent_stems:
                src = args.original_val / '.precomputed/lidar_grid' / (source['rows'][0]['stem'] + '.pt')
            link(val / '.precomputed' / folder / (stem + '.pt'), src)
    freeze_json(val / 'dataset.json', dataset)
    record = {**source, 'count': 1000, 'rows': rows, 'selection_sha256': fingerprint(rows),
              'population': '995 frozen valid starts plus five additional compatible validation keyframes',
              'eligible_count': 1000, 'parent_count': 995,
              'parent_selection_sha256': source['selection_sha256'],
              'original_selection_sha256': original['selection_sha256'],
              'sampling': 'preserve all 995 rows; seeded permutation of remaining keyframes, '
                          'filter on timestamps, paired initial scan and available identical precomputes',
              'additional_starts': [r['stem'] for r in extra],
              'lidar_json_sha256': file_hash(val / 'nuscenes_clips_val_lidar.json')}
    freeze_json(args.output_dir / 'selection.json', record)
    freeze_json(val / 'selection.json', record)
    stems = ''.join(r['stem'] + '\n' for r in rows)
    for dest in (args.output_dir / 'stems.txt', val / 'stems.txt'):
        if dest.exists() and dest.read_text() != stems:
            raise ValueError(f'Stems changed: {dest}')
        dest.write_text(stems)
    print('Frozen 1000 starts; additions:', record['additional_starts'], flush=True)
    print('Dataset:', val, flush=True)


if __name__ == '__main__':
    main()
