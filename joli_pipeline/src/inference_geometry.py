"""Generation-only sensor corrections; training caches and measured LiDAR stay native."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .ray_encoding import lidar_token_rays, rgb_token_rays
from .range_image import get_ring_lut

VERSION = 'sensorfix_v1'


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def restore_camera_yaw(current, original):
    """Exactly the yaw-only intervention validated on scene-9008_clip10830."""
    result = copy.deepcopy(current)
    T = np.array(current['T_ego_cam'], dtype=np.float64)
    R = np.array(original['T_ego_cam'], dtype=np.float64)
    delta = np.arctan2(R[1, 2], R[0, 2]) - np.arctan2(T[1, 2], T[0, 2])
    T[:3, :3] = rz(delta) @ T[:3, :3]
    result['T_ego_cam'] = T.tolist()
    return result


def align_lidar_yaw(entry):
    """Virtual PAI LiDAR: zero mounting yaw, preserving position and pitch/roll.

    Correct the sensor-to-ego rotation BEFORE the per-frame ego motion. Rotating
    world rays or shifting the latent columns would be wrong on turning clips.
    """
    result = copy.deepcopy(entry)
    T = np.array(entry['T_ego_lidar'], dtype=np.float64)
    yaw = np.arctan2(T[1, 0], T[0, 0])
    T[:3, :3] = rz(-yaw) @ T[:3, :3]
    result['T_ego_lidar'] = T.tolist()
    return result


def load_entries(path):
    with Path(path).open() as f:
        entries = json.load(f)
    return {f"{e['scene_name']}_clip{int(e['clip_idx']):03d}": e for e in entries}


class InferenceGeometry:
    def __init__(self, args, stems):
        root = Path(args.dataset_json).parent
        policy = args.sensor_geometry
        if policy == 'auto':
            pai = 'pai_ncore' in str(args.dual_modules_path)
            if not pai or args.mode == 'rgb_from_lidar' or args.rgb_only or args.lidar_conditioning_dir:
                policy = 'native'
            elif (root / 'opendv_clips_val_cam.json').exists():
                policy = 'opendv'
            elif (root / 'nuscenes_clips_val_lidar.json').exists():
                policy = 'nuscenes'
            else:
                policy = 'native'
        self.policy = policy
        self.cams, self.lids, self.records = {}, {}, {}
        if policy == 'native':
            return
        if args.mode == 'rgb_from_lidar' or args.lidar_conditioning_dir:
            raise ValueError('Sensor correction requires generated LiDAR, not measured LiDAR conditioning. Use --sensor_geometry native for native conditioning.')
        if args.num_cameras != 1 or args.rabeam_latents_dir:
            raise ValueError('Sensor correction currently supports single-camera RRE without rabeams.')
        prefix = 'opendv' if policy == 'opendv' else 'nuscenes'
        lids = load_entries(root / f'{prefix}_clips_val_lidar.json')
        if policy == 'opendv':
            cams = load_entries(root / 'opendv_clips_val_cam.json')
            # The paired native manifest is deliberately required: never estimate yaw
            # from a name or silently reuse the substituted PAI camera calibration.
            originals = None
            if any('pai_geometry' in cams[s] and not cams[s].get('mapanything_camera_consistent') for s in stems):
                originals = load_entries(root.parent / 'val/opendv_clips_val_cam.json')
            for s in stems:
                # These manifests already use one camera extrinsic for poses,
                # raxels and rays; a second yaw restoration would break that contract.
                if 'pai_geometry' in cams[s] and not cams[s].get('mapanything_camera_consistent'):
                    if root == root.parent / 'val':
                        raise ValueError('PAI camera manifest must have a distinct native val sibling.')
                    self.cams[s] = restore_camera_yaw(cams[s], originals[s])
                # Correct legacy OpenDV's nuScenes mount, but retain the already
                # aligned PAI mount in val_paigeom (including its small real yaw).
                yaw = np.degrees(np.arctan2(lids[s]['T_ego_lidar'][1][0], lids[s]['T_ego_lidar'][0][0]))
                if abs(yaw) > 45:
                    self.lids[s] = align_lidar_yaw(lids[s])
        else:
            self.lids = {s: align_lidar_yaw(lids[s]) for s in stems}
        _, self.elev = get_ring_lut(Path(__file__).with_name('physicalai_lidar_ring_lut.npz'))
        for s in stems:
            data = {'version': VERSION, 'policy': policy,
                    'camera': self.cams.get(s), 'lidar': self.lids.get(s, lids[s])}
            self.records[s] = {**data, 'sha256': hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()}
        print(f'[geometry] {VERSION}: {policy}, {len(self.cams)} camera corrections, {len(self.lids)} LiDAR corrections', flush=True)

    def rays(self, stem, rgb, lidar, rgb_grid, lidar_grid):
        if stem in self.cams:
            rgb = rgb_token_rays(self.cams[stem], *rgb_grid, dtype=torch.float32)
        if stem in self.lids:
            lidar = lidar_token_rays(self.lids[stem], self.elev, *lidar_grid,
                                     height_native=len(self.elev), dtype=torch.float32)
        return rgb, lidar

    def matches(self, out_dir, stem):
        path = Path(out_dir) / f'{stem}_geometry.json'
        if self.policy == 'native':
            return not path.exists()
        if not path.exists():
            return False
        return json.loads(path.read_text()).get('sha256') == self.records[stem]['sha256']

    def save(self, out_dir, stem):
        path = Path(out_dir) / f'{stem}_geometry.json'
        if self.policy == 'native':
            path.unlink(missing_ok=True)
        else:
            tmp = path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(self.records[stem], indent=2))
            tmp.replace(path)
