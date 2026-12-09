"""Calibrated RGB sampling for nuScenes LiDAR (no model or viewer dependency)."""

import numpy as np


class AccumulatedCloud:
    """Keep every coloured observation in the clip's fixed ego-0 frame.

    Colours are frozen at acquisition: later RGB frames never repaint old points.
    No decay, point budget or voxel replacement removes earlier observations.
    Moving objects therefore leave trails; only sensor ego motion is compensated.
    """

    def __init__(self):
        self.points = np.empty((0, 3), np.float64)
        self.colours = np.empty((0, 4), np.float32)

    def add(self, points, colours, T_clip_sensor):
        points = np.asarray(points)
        colours = np.asarray(colours)
        if points.shape != (len(colours), 3) or colours.shape[1:] != (4,):
            raise ValueError("Expected matching (N,3) points and (N,4) colours")
        T = np.asarray(T_clip_sensor, np.float64)
        world = points @ T[:3, :3].T + T[:3, 3]
        self.points = np.concatenate([self.points, world])
        self.colours = np.concatenate([self.colours, colours.astype(np.float32)])


def image_geometry(K, src_hw, dst_hw, mode="center_crop"):
    """Intrinsics and resize/crop dimensions matching process_videos._resize_and_crop.

    The integer resize dimensions and floor-centred crop matter. Pixel centres follow
    the half-pixel convention of torchvision/OpenCV resizing.
    """
    sh, sw = map(int, src_hw)
    dh, dw = map(int, dst_hw)
    if mode == "resize":
        rh, rw = dh, dw
    elif mode == "center_crop":
        if sw / sh > dw / dh:
            rh, rw = dh, int(sw * dh / sh)
        else:
            rh, rw = int(sh * dw / sw), dw
    else:
        raise ValueError(f"Unknown image transform: {mode}")
    top, left = (rh - dh) // 2, (rw - dw) // 2
    sx, sy = rw / sw, rh / sh
    A = np.array([[sx, 0, (sx - 1) / 2 - left],
                  [0, sy, (sy - 1) / 2 - top], [0, 0, 1.]])
    return A @ np.asarray(K), (rh, rw, top, left)


def camera_from_lidar(cam, lidar, fi):
    """Sensor -> camera using BOTH capture poses in the shared ego-0 frame.

    The selected sweep and RGB frame need not have identical timestamps. This
    compensates ego motion, but cannot undo moving-object motion or scan distortion.
    """
    world_cam = np.asarray(cam["T_ego0_ego"][fi]) @ np.asarray(cam["T_ego_cam"])
    world_lidar = np.asarray(lidar["T_ego0_ego"][fi]) @ np.asarray(lidar["T_ego_lidar"])
    return np.linalg.solve(world_cam, world_lidar)


def project_points(points, T_cam_lidar, K, image_hw):
    p = np.asarray(points, np.float64) @ T_cam_lidar[:3, :3].T + T_cam_lidar[:3, 3]
    z = p[:, 2]
    q = p @ np.asarray(K).T
    uv = np.full((len(p), 2), np.nan)
    np.divide(q[:, :2], q[:, 2:3], out=uv, where=np.abs(q[:, 2:3]) > 1e-9)
    h, w = image_hw
    valid = (np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0.1)
             & (uv[:, 0] >= 0) & (uv[:, 0] < w)
             & (uv[:, 1] >= 0) & (uv[:, 1] < h))
    return uv, z, valid


def colorize(points, rgb, T_cam_lidar, K, radius=2, tolerance_m=0.5, grey=0.35):
    """Bilinear RGB + a conservative local sparse z-buffer; uncoloured points grey.

    Reject a return if a point > tolerance_m closer projects within radius pixels.
    This suppresses some foreground/background bleeding, but sparse LiDAR cannot
    establish visibility behind every image object. It is not a dense depth mask.
    """
    if radius < 0 or tolerance_m < 0:
        raise ValueError("Occlusion radius and depth tolerance must be nonnegative")
    h, w = rgb.shape[:2]
    uv, z, valid = project_points(points, T_cam_lidar, K, (h, w))
    ids = np.flatnonzero(valid)
    cols = np.full((len(points), 4), grey, np.float32)
    cols[:, 3] = 1
    visible = np.zeros(len(points), bool)
    if not len(ids):
        return cols, visible, uv, z, valid
    xy = np.floor(uv[ids]).astype(int)
    depth = np.full((h, w), np.inf)
    np.minimum.at(depth, (xy[:, 1], xy[:, 0]), z[ids])
    nearest = np.full(len(ids), np.inf)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            x, y = xy[:, 0] + dx, xy[:, 1] + dy
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            nearest[inside] = np.minimum(nearest[inside], depth[y[inside], x[inside]])
    ids = ids[z[ids] <= nearest + tolerance_m]
    visible[ids] = True
    u, v = uv[ids].T
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (u - x0)[:, None], (v - y0)[:, None]
    cols[ids, :3] = ((1-ax)*(1-ay)*rgb[y0, x0] + ax*(1-ay)*rgb[y0, x1]
                    + (1-ax)*ay*rgb[y1, x0] + ax*ay*rgb[y1, x1]) / 255
    return cols, visible, uv, z, valid
