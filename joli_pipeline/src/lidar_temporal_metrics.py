"""Adapt inputs to pinned, unmodified LiDARCrafter; no metric reimplementation."""
from __future__ import annotations
import hashlib
import importlib.util
import os
from pathlib import Path
import runpy
import sys
import tempfile
import numpy as np

COMMIT = 'f42985a08fd1b742705841a1541bfe6c2960738d'
OFFICIAL_ROOT = Path(os.environ.get('LIDARCRAFTER_ROOT', Path(__file__).resolve().parents[2] / '.cache/evaluators/LiDARCrafter'))
SOURCE_HASHES = {
    'setup.py': '2ebe08516619a974bf94adfe9680dd1387172c84cfde94f32c6a62e03efd8f65',
    'lidargen/__init__.py': 'c10fd83a75c1d2d016294c6bd82eb9c1ea34de3e9c916323f7112cac32120216',
    'lidargen/metrics/temporal.py': '22117623c1b86ab68236d46db3c7e52763162f27e9d69e4636db0e4b1c169146',
    'tools/evaluation/evaluate_4d_transformation.py': 'ffe1474922b0f8882a5675f9aabf651a223d9ec7871a00ddd845900722985abe',
    'lidargen/metrics/modules/chamfer3D/dist_chamfer_3D.py': '3e6418b91e9ea8c04d92fe38a15f79f0ad60adf527820e1c6b8186da09d979f9',
    'lidargen/metrics/modules/chamfer3D/chamfer3D.cu': '4a832e6711538edd8648dd4c1acd0389be9bbf450fa2f4ee73bb5cc077e7f4f3',
    'lidargen/metrics/modules/chamfer3D/chamfer_cuda.cpp': '038c6c6301416a58532bc6654af7ac115213fbc3a6c9f165159bb37a4a87cb4c',
}


def verify_sources(root=OFFICIAL_ROOT):
    for name, expected in SOURCE_HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Official source changed: {name}')


def prepare_official_package(root=OFFICIAL_ROOT):
    """Create setup.py's generated version metadata without installing CUDA ops."""
    verify_sources(root)
    version_file = root / 'lidargen/version.py'
    if version_file.exists():
        return
    # run_name is not '__main__': neither setup() nor the unrelated CUDA builds run.
    setup = runpy.run_path(str(root / 'setup.py'))
    # Match the pinned setup.py's version expression; do not use the caller's cwd.
    version = f'0.1.0+{COMMIT[:7]}'
    # Two scoring workers may start together. Publish only a complete metadata file.
    with tempfile.TemporaryDirectory(prefix='.version-', dir=version_file.parent) as tmp:
        staged = Path(tmp) / 'version.py'
        setup['write_version_to_file'](version, staged)
        staged.replace(version_file)
    importlib.invalidate_caches()


def load_official(metrics='both', root=OFFICIAL_ROOT):
    verify_sources(root)
    if metrics not in ('both', 'ttce'):
        raise ValueError('Expected both or ttce')
    if metrics == 'both':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Official CTC requires CUDA; no CPU replacement. Use --metrics ttce for CPU.')
        if importlib.util.find_spec('chamfer_3D') is not None:
            raise RuntimeError('Installed chamfer_3D could override the official kernel; use a clean environment')
        prepare_official_package(root)
        path = root / 'lidargen/metrics/temporal.py'
    else:
        # Official CPU entrypoint, with identical TTCE functions (tested).
        path = root / 'tools/evaluation/evaluate_4d_transformation.py'
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('lidarcrafter_official_temporal', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_transform(value):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('Expected a finite 4x4 rigid transform')
    if (not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-5)):
        raise ValueError('Transform is not SE(3)')
    return a


def sample_timeline(timestamps_us, period_s=0.5, tolerance_s=0.06):
    """Nearest saved sweep on a regular grid; not necessarily keyframes."""
    ts = np.asarray(timestamps_us, dtype=np.int64)
    if ts.ndim != 1 or len(ts) < 2 or np.any(np.diff(ts) < 0):
        raise ValueError('LiDAR timestamps must be nondecreasing')
    if not np.isfinite([period_s, tolerance_s]).all() or not 0 <= tolerance_s < period_s / 2:
        raise ValueError('Require 0 <= tolerance < period / 2')
    relative = (ts - ts[0]) / 1e6
    grid = np.arange(int(np.floor(relative[-1] / period_s)) + 1) * period_s
    if len(grid) < 2:
        raise ValueError('Timeline does not cover one sampling period')
    indices = [int(np.argmin(np.abs(relative - t))) for t in grid]
    errors = np.abs(relative[indices] - grid)
    if len(set(ts[indices])) != len(indices) or np.any(errors > tolerance_s):
        raise ValueError('Timeline has missing/repeated samples or exceeds timestamp tolerance')
    return indices, errors.tolist()


def export_sequence(directory, clouds, poses):
    """Write official TXT/info inputs without changing points.

    Encode sensor->clip-ego0 as ego2global, with identity lidar2ego. Relative
    transforms and Euclidean distances are invariant to this common anchor.
    """
    from pyquaternion import Quaternion
    if len(clouds) != len(poses) or len(clouds) < 5:
        raise ValueError('Require at least five clouds with matching poses')
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError('Official sequence export requires an empty directory')
    infos = {}
    for i, (points, pose) in enumerate(zip(clouds, poses)):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Invalid Nx3 cloud')
        if np.count_nonzero(np.linalg.norm(points, axis=1) > .2) < 3:
            raise ValueError('Insufficient points after the official filter')
        pose = validate_transform(pose)
        token = f'{i:032d}'
        infos[token] = {'lidar2ego_rotation': [1., 0., 0., 0.], 'lidar2ego_translation': [0., 0., 0.],
                        'ego2global_rotation': Quaternion(matrix=pose[:3, :3]).elements.tolist(),
                        'ego2global_translation': pose[:3, 3].tolist()}
        np.savetxt(directory / f'frame_{i:03d}_{token}.txt', points, fmt='%.17g')
    return infos


def score_export(directory, infos, official, *, metrics='both'):
    """Call the complete official per-sequence functions, unchanged."""
    result = {'ttce_m': dict(official.calculate_single_sequence_TTCE(str(directory), infos))}
    if metrics == 'both':
        result['ctc_m2'] = dict(official.calculate_single_sequence_TCD(str(directory), infos))
    for name, groups in result.items():
        for gap, values in groups.items():
            if not values or not np.isfinite(values).all():
                raise ValueError(f'Undefined official result: {name}, gap {gap}')
    return result


def summarize(clips):
    """Official dataset reduction: extend pair results, then take their mean."""
    result = {}
    for name in ('ttce_m', 'ctc_m2'):
        gaps = sorted({int(g) for clip in clips for g in clip.get(name, {})})
        result[name] = {}
        for gap in gaps:
            arrays = [clip[name].get(str(gap), clip[name].get(gap, [])) for clip in clips if name in clip]
            values = [v for array in arrays for v in array]
            result[name][str(gap)] = {'mean': float(np.mean(values)), 'pairs': len(values),
                                      'clips': sum(bool(a) for a in arrays)}
    return result
