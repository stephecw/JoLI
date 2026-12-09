"""Analytic auxiliary modality z_raw for RGB-LiDAR Auxiliary Sampling (Pulp Motion, arXiv:2510.05097).

Pulp Motion never encodes its auxiliary modality: a linear map W sends the joint latent to it and a
decoder reconstructs it. Here the auxiliary modality is built analytically from the REAL CAM_FRONT
RGB and the REAL LiDAR projected into it, on a fixed 112x192 grid (the 448x768 training frame / 4):

    z_raw = [M, D, M*I, M*dxI, M*dyI]                      11 channels per video frame

    M     1 where a visible LiDAR return projects into the pixel, else 0
    D     camera depth z (metres) of the NEAREST visible return in the pixel, 0 where M = 0
    I     RGB in [0, 1], exactly the frames the RGB latents were encoded from, 4x4 area-averaged
    dxI   horizontal central difference of I, per RGB channel: (I[w+1] - I[w-1]) / 2
    dyI   vertical central difference of I, per RGB channel

Only the 112x192 RGB (uint8) and the depth map (fp16, 0 = no return) are stored per clip;
``aux_maps`` rebuilds M, the masked products and the gradients on the training device.

Geometry:
  * RGB: decord -> /255 -> torchvision bicubic resize of the short side -> centre crop, the exact
    path of ``LTX-Video-Trainer/scripts/process_videos.py`` (``_resize_and_crop``, "center").
  * LiDAR: the native 32x1024 range image (what the LiDAR latent encodes), turned back into points
    with the nuScenes ring LUT, projected with ``lidar_rgb.camera_from_lidar`` (full extrinsics, both
    capture poses -> ego motion between the sweep and the RGB frame is compensated) and the
    centre-crop intrinsics of ``lidar_rgb.image_geometry``.
  * Visibility: the local z-buffer rule of ``lidar_rgb.colorize`` (a return is dropped when a return
    more than ``tolerance_m`` closer projects within ``radius`` pixels at 448x768), then the nearest
    return per 112x192 cell. Pixel convention: integer coordinates are pixel CENTRES (the convention
    ``image_geometry`` builds K in), so the 448x768 pixel of ``u`` is ``floor(u + 0.5)``.

Self-test (CPU, seconds): ``python -m unittest tests.test_aux_target`` from ``joli_pipeline/``.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.lidar_rgb import camera_from_lidar, image_geometry
from src.range_image import RangeImageConfig, get_ring_lut, range_image_to_points

FRAME_HW = (448, 768)      # training frame the RGB latents were encoded at
AUX_STRIDE = 4
AUX_HW = (FRAME_HW[0] // AUX_STRIDE, FRAME_HW[1] // AUX_STRIDE)   # (112, 192)
NUM_FRAMES = 57
AUX_CHANNELS = ("M", "D",
                "MI_r", "MI_g", "MI_b",
                "MdxI_r", "MdxI_g", "MdxI_b",
                "MdyI_r", "MdyI_g", "MdyI_b")
MIN_DEPTH_M = 0.1          # same near cut as lidar_rgb.project_points
NATIVE_RANGE_CFG = RangeImageConfig(H_up=32)   # stored range images are native (32 rows)


# ------------------------------------------------------------------ RGB ---

def resize_and_center_crop(frames, frame_hw=FRAME_HW):
    """(T, 3, H, W) float -> (T, 3, *frame_hw), as ``process_videos._resize_and_crop`` ("center")."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import crop, resize

    h, w = frame_hw
    if frames.shape[3] / frames.shape[2] > w / h:
        size = [h, int(frames.shape[3] * h / frames.shape[2])]
    else:
        size = [int(frames.shape[2] * w / frames.shape[3]), w]
    out = resize(frames, size=size, interpolation=InterpolationMode.BICUBIC)
    top, left = (out.shape[2] - h) // 2, (out.shape[3] - w) // 2
    return crop(out, top=top, left=left, height=h, width=w)


def load_training_frames(mp4_path, num_frames=NUM_FRAMES, frame_hw=FRAME_HW, chunk=8):
    """The first ``num_frames`` frames at ``frame_hw``, float, as the RGB latents saw them.

    Returns ``(frames (T,3,h,w) float32, native_hw)``. Resized ``chunk`` frames at a time: the resize
    is per frame, so chunking only caps memory (57 native 900x1600 float frames are ~1 GB).
    """
    import decord

    vr = decord.VideoReader(str(mp4_path))
    if len(vr) < num_frames:
        raise ValueError(f"{mp4_path}: {len(vr)} frames < {num_frames}")
    out, native_hw = [], None
    for s in range(0, num_frames, chunk):
        idx = list(range(s, min(s + chunk, num_frames)))
        raw = torch.from_numpy(vr.get_batch(idx).asnumpy())        # (t, H, W, 3) uint8
        native_hw = tuple(raw.shape[1:3])
        x = raw.float().div_(255.0).permute(0, 3, 1, 2).contiguous()
        out.append(resize_and_center_crop(x, frame_hw))
    return torch.cat(out), native_hw


def aux_rgb(frames):
    """(T, 3, 448, 768) float -> (T, 3, 112, 192) float in [0, 1]: 4x4 area average, then clamp."""
    return F.avg_pool2d(frames, AUX_STRIDE).clamp_(0.0, 1.0)


# ---------------------------------------------------------------- LiDAR ---

def project_to_frame(points, T_cam_lidar, K, frame_hw=FRAME_HW):
    """Sensor points -> (uv (N,2), z (N,), valid (N,)). ``uv`` in the pixel-centre convention.

    Valid = finite, ``z > MIN_DEPTH_M`` and inside the image extent ``[-0.5, W - 0.5)``.
    """
    p = np.asarray(points, np.float64) @ T_cam_lidar[:3, :3].T + T_cam_lidar[:3, 3]
    z = p[:, 2]
    q = p @ np.asarray(K, np.float64).T
    uv = np.full((len(p), 2), np.nan)
    np.divide(q[:, :2], q[:, 2:3], out=uv, where=np.abs(q[:, 2:3]) > 1e-9)
    h, w = frame_hw
    valid = (np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > MIN_DEPTH_M)
             & (uv[:, 0] >= -0.5) & (uv[:, 0] < w - 0.5)
             & (uv[:, 1] >= -0.5) & (uv[:, 1] < h - 0.5))
    return uv, z, valid


def visible_returns(uv, z, valid, frame_hw=FRAME_HW, radius=2, tolerance_m=0.5):
    """Local z-buffer of ``lidar_rgb.colorize``: drop a return when a return more than
    ``tolerance_m`` closer projects within ``radius`` pixels (disc). Returns a bool mask."""
    if radius < 0 or tolerance_m < 0:
        raise ValueError("Occlusion radius and depth tolerance must be nonnegative")
    visible = np.zeros(len(z), bool)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return visible
    h, w = frame_hw
    xy = np.floor(uv[ids] + 0.5).astype(np.int64)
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
    visible[ids[z[ids] <= nearest + tolerance_m]] = True
    return visible


def depth_map(points, T_cam_lidar, K, frame_hw=FRAME_HW, stride=AUX_STRIDE,
              radius=2, tolerance_m=0.5):
    """Nearest visible return per ``stride`` x ``stride`` cell -> ``(h/stride, w/stride)`` float32
    depth in metres (0 = no return), plus per-frame counts."""
    uv, z, valid = project_to_frame(points, T_cam_lidar, K, frame_hw)
    vis = visible_returns(uv, z, valid, frame_hw, radius, tolerance_m)
    h, w = frame_hw[0] // stride, frame_hw[1] // stride
    depth = np.full((h, w), np.inf, np.float64)
    ids = np.flatnonzero(vis)
    if len(ids):
        col = np.floor((uv[ids, 0] + 0.5) / stride).astype(np.int64)
        row = np.floor((uv[ids, 1] + 0.5) / stride).astype(np.int64)
        np.minimum.at(depth, (row, col), z[ids])
    depth[~np.isfinite(depth)] = 0.0
    counts = {"points": int(len(z)), "in_image": int(valid.sum()), "visible": int(vis.sum()),
              "cells": int((depth > 0).sum())}
    return depth.astype(np.float32), counts


def clip_depth_maps(range_image, cam_entry, lidar_entry, elev_of_row=None,
                    frame_hw=FRAME_HW, radius=2, tolerance_m=0.5):
    """Native range images ``(T, 3, 32, 1024)`` -> ``(T, 112, 192)`` depth maps + per-frame counts."""
    if elev_of_row is None:
        _, elev_of_row = get_ring_lut()
    ri = torch.as_tensor(range_image).float().numpy()
    if ri.ndim != 4 or ri.shape[1:] != (3, NATIVE_RANGE_CFG.H_native, NATIVE_RANGE_CFG.W):
        raise ValueError(f"expected native (T, 3, 32, 1024) range images, got {ri.shape}")
    n = ri.shape[0]
    sizes = {len(cam_entry["T_ego0_ego"]), len(lidar_entry["T_ego0_ego"]), n}
    if len(sizes) != 1:
        raise ValueError(f"RGB poses / LiDAR poses / range frames differ: {sorted(sizes)}")
    K, _ = image_geometry(cam_entry["cam_intrinsics"], cam_entry["src_hw"], frame_hw, "center_crop")
    maps, stats = [], []
    for fi in range(n):
        pts = range_image_to_points(ri[fi, 0], ri[fi, 2], elev_of_row, NATIVE_RANGE_CFG)
        d, c = depth_map(pts, camera_from_lidar(cam_entry, lidar_entry, fi), K, frame_hw,
                         AUX_STRIDE, radius, tolerance_m)
        maps.append(d)
        stats.append(c)
    return np.stack(maps), stats, K


def build_clip_target(mp4_path, range_path, cam_entry, lidar_entry, elev_of_row=None,
                      num_frames=NUM_FRAMES):
    """Everything ``aux_maps`` needs for one clip: 112x192 RGB (uint8) + depth (fp16, metres)."""
    frames, native_hw = load_training_frames(mp4_path, num_frames)
    if tuple(native_hw) != tuple(cam_entry["src_hw"]):
        raise ValueError(f"{mp4_path}: native frames {native_hw} != calibrated {cam_entry['src_hw']}")
    rgb = aux_rgb(frames)
    ri = torch.load(range_path, map_location="cpu", weights_only=True)["range_image"]
    if ri.shape[0] != num_frames:
        raise ValueError(f"{range_path}: {ri.shape[0]} range frames != {num_frames}")
    depth, stats, K = clip_depth_maps(ri, cam_entry, lidar_entry, elev_of_row)
    return {
        "rgb": (rgb * 255.0).round_().to(torch.uint8),               # (T, 3, 112, 192)
        "depth": torch.from_numpy(depth).to(torch.float16),          # (T, 112, 192), 0 = empty
        "num_frames": num_frames,
        "height": AUX_HW[0],
        "width": AUX_HW[1],
        "K_frame": torch.tensor(K, dtype=torch.float64),             # 448x768 centre-crop intrinsics
        "frame_hw": list(FRAME_HW),
        "counts": stats,
        "source_mp4": str(mp4_path),
        "source_range": str(range_path),
    }


# ------------------------------------------------------- z_raw (torch) ---

def image_gradients(rgb):
    """Central differences of ``(..., 3, h, w)`` with replicate padding -> (dx, dy), same shape."""
    lead = rgb.shape[:-3]
    x = rgb.reshape(-1, *rgb.shape[-3:])
    px = F.pad(x, (1, 1, 0, 0), mode="replicate")
    py = F.pad(x, (0, 0, 1, 1), mode="replicate")
    dx = (px[..., :, 2:] - px[..., :, :-2]) * 0.5
    dy = (py[..., 2:, :] - py[..., :-2, :]) * 0.5
    return dx.reshape(*lead, *rgb.shape[-3:]), dy.reshape(*lead, *rgb.shape[-3:])


def aux_maps(rgb, depth):
    """Stored target -> the dense pieces of z_raw.

    ``rgb``: (..., 3, h, w) uint8 or float in [0, 1]; ``depth``: (..., h, w) metres, 0 = empty.
    Returns a dict of float tensors: ``M`` and ``D`` (..., 1, h, w), ``I``, ``dx``, ``dy`` (..., 3, h, w).
    ``I`` / ``dx`` / ``dy`` are DENSE (unmasked): the loss masks them with ``M``.
    """
    if rgb.dtype == torch.uint8:
        rgb = rgb.float() / 255.0
    else:
        rgb = rgb.float()
    depth = depth.float().unsqueeze(-3)
    m = (depth > 0).float()
    dx, dy = image_gradients(rgb)
    return {"M": m, "D": depth, "I": rgb, "dx": dx, "dy": dy}


TARGET_CHANNELS = ("D", "I_r", "I_g", "I_b", "dxI_r", "dxI_g", "dxI_b", "dyI_r", "dyI_g", "dyI_b")


def target_features(maps):
    """``aux_maps`` dict -> (..., 10, h, w): every z_raw component except M, in TARGET_CHANNELS order
    (physical units: metres, [0, 1] colour, colour differences)."""
    return torch.cat([maps["D"], maps["I"], maps["dx"], maps["dy"]], dim=-3)


def z_raw(rgb, depth):
    """The 11-channel z_raw = [M, D, M*I, M*dxI, M*dyI] on (..., h, w) (for viz / export)."""
    p = aux_maps(rgb, depth)
    m = p["M"]
    return torch.cat([m, p["D"] * m, p["I"] * m, p["dx"] * m, p["dy"] * m], dim=-3)


def target_path(split_dir, stem, subdir="aux_zraw_112x192"):
    return Path(split_dir) / ".precomputed" / subdir / f"{stem}.pt"
