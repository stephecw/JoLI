"""SC-Depth geometric consistency between adjacent frames, under a GIVEN camera motion.

Source: the geometry consistency loss of SC-Depth -- Bian et al., "Unsupervised Scale-consistent
Depth and Ego-motion Learning from Monocular Video" (NeurIPS 2019) and "Unsupervised
Scale-consistent Depth Learning from Video" (IJCV 2021); code github.com/JiawangBian/sc_depth_pl,
``losses/loss_functions.py::compute_pairwise_loss``. SC-Depth uses it as a training loss with a
PREDICTED pose; we use it as a metric with the pose the video was CONDITIONED on.

For an ordered pair of frames src -> dst, with depth maps D_src, D_dst, intrinsics K and the
relative pose T_dst<-src (maps camera-src coordinates to camera-dst coordinates):

  1. back-project every pixel p of src:        X  = D_src(p) K^-1 p~
  2. move it into the dst camera:              X' = R X + tr
  3. D_warped(p) = z(X')                        (the depth src PREDICTS for dst)
     D_target(p) = D_dst sampled at pi(K X')    (bilinear: the projection is off-grid)
  4. D_diff(p)   = |D_warped - D_target| / (D_warped + D_target)        in [0, 1)

A pixel counts only if its depth is valid on BOTH sides and its projection lands inside the
image. The score of a pair is the mean of D_diff over its valid pixels, the score of a clip
the mean over its pairs, the score of a run the mean over its clips. Lower is better.

Pixel convention: continuous image coordinates in which the image spans [0, W] x [0, H] and
the centre of pixel (row i, column j) sits at (j + 0.5, i + 0.5). It is the convention in
which resizing an image scales K by diag(W'/W, H'/H, 1) -- what ``plucker.scale_intrinsics``
does -- so one K is right at every resolution, and it is exactly the grid
``grid_sample(align_corners=False)`` samples on. "Inside the image" means that all four
bilinear neighbours exist: 0.5 <= u' <= W - 0.5 and 0.5 <= v' <= H - 0.5. A target sample is
valid only if every neighbour that carries weight is valid, so an invalid pixel (a depth out
of range, a NaN) never leaks into D_target.

Self-test (CPU, seconds): ``python -m src.depth_consistency``.
"""

import math

import torch
import torch.nn.functional as F


DEFAULT_MIN_DEPTH = 1e-3   # metres; only guards the division, no real depth is this small
DEFAULT_MAX_DEPTH = 80.0   # metres; the usual cap of driving depth evaluation (KITTI)
# K^-1 then K leaves a round-off of ~1e-14 px, which would push a border pixel that maps onto
# itself to u = 0.4999999999999 and drop it. Far below any real geometric effect.
_BORDER_TOL = 1e-6


def pixel_centres(H: int, W: int, device=None, dtype=torch.float64) -> torch.Tensor:
    """(H*W, 3) homogeneous pixel centres (j + 0.5, i + 0.5, 1), row-major."""
    v, u = torch.meshgrid(torch.arange(H, device=device, dtype=dtype) + 0.5,
                          torch.arange(W, device=device, dtype=dtype) + 0.5, indexing="ij")
    return torch.stack([u, v, torch.ones_like(u)], dim=-1).reshape(-1, 3)


def relative_poses(c2w: torch.Tensor) -> torch.Tensor:
    """(T, 4, 4) camera-to-world -> (T-1, 4, 4) with T_{t+1<-t} = inv(c2w[t+1]) @ c2w[t]."""
    return torch.linalg.inv(c2w[1:]) @ c2w[:-1]


def _so3_log(R: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotation -> (..., 3) axis * angle (angles well below pi here)."""
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    theta = torch.acos(cos)
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                     R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    scale = torch.where(theta > 1e-9, theta / (2.0 * torch.sin(theta).clamp_min(1e-12)),
                        torch.full_like(theta, 0.5))
    return w * scale[..., None]


def _so3_exp(v: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis * angle -> (..., 3, 3) rotation (Rodrigues)."""
    theta = v.norm(dim=-1, keepdim=True)
    k = v / theta.clamp_min(1e-12)
    K = torch.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype, device=v.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = k[..., 2], -k[..., 1], k[..., 0]
    th = theta[..., None]
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand(K.shape)
    return eye + torch.sin(th) * K + (1.0 - torch.cos(th)) * (K @ K)


def interpolate_poses(poses: torch.Tensor, times: torch.Tensor, query: torch.Tensor,
                      max_extrapolation_s: float = 0.1) -> torch.Tensor:
    """Rigid poses at arbitrary times: translation lerp, rotation slerp (geodesic).

    poses: (N, 4, 4) at increasing ``times`` (N,); query: (M,) -> (M, 4, 4). A query up to
    ``max_extrapolation_s`` past either end continues the nearest segment (constant velocity);
    further out is an error rather than a guess.
    """
    poses = poses.to(torch.float64)
    times = times.to(torch.float64)
    query = query.to(torch.float64)
    if bool((query < times[0] - max_extrapolation_s).any()
            or (query > times[-1] + max_extrapolation_s).any()):
        raise ValueError(f"query times {float(query.min()):.3f}..{float(query.max()):.3f} s fall "
                         f"outside the trajectory {float(times[0]):.3f}..{float(times[-1]):.3f} s "
                         f"by more than {max_extrapolation_s} s")
    i = (torch.searchsorted(times, query, right=True) - 1).clamp(0, len(times) - 2)
    t0, t1 = times[i], times[i + 1]
    a = ((query - t0) / (t1 - t0))[:, None]                       # may leave [0, 1] at the ends
    P0, P1 = poses[i], poses[i + 1]
    R0, R1 = P0[:, :3, :3], P1[:, :3, :3]
    out = torch.eye(4, dtype=torch.float64).repeat(len(query), 1, 1)
    out[:, :3, :3] = R0 @ _so3_exp(a * _so3_log(R0.transpose(-1, -2) @ R1))
    out[:, :3, 3] = (1.0 - a) * P0[:, :3, 3] + a * P1[:, :3, 3]
    return out


def valid_depth(depth: torch.Tensor, min_depth: float = DEFAULT_MIN_DEPTH,
                max_depth: float = DEFAULT_MAX_DEPTH) -> torch.Tensor:
    """Pixels whose depth can be used: finite and in (min_depth, max_depth]."""
    return torch.isfinite(depth) & (depth > min_depth) & (depth <= max_depth)


def warp_pairs(depth_src: torch.Tensor, depth_dst: torch.Tensor,
               valid_src: torch.Tensor, valid_dst: torch.Tensor,
               K: torch.Tensor, T_dst_src: torch.Tensor,
               min_depth: float = DEFAULT_MIN_DEPTH) -> tuple[torch.Tensor, torch.Tensor]:
    """D_diff summed over the valid pixels of P pairs at once.

    depth_*: (P, H, W) metres; valid_*: (P, H, W) bool; K: (3, 3) at this resolution;
    T_dst_src: (P, 4, 4). Returns ``(diff_sum, n_valid)``, each (P,), in float64: the mean
    of a pair is ``diff_sum / n_valid`` (undefined when n_valid is 0).
    """
    P, H, W = depth_src.shape
    f64 = torch.float64
    dev = depth_src.device
    K = K.to(dev, f64)
    T_dst_src = T_dst_src.to(dev, f64)
    rays = pixel_centres(H, W, dev, f64) @ torch.linalg.inv(K).T          # (HW, 3), z = 1

    d_src = depth_src.to(f64).reshape(P, -1, 1)
    X = rays[None] * d_src                                                 # (P, HW, 3)
    Xd = X @ T_dst_src[:, :3, :3].transpose(-1, -2) + T_dst_src[:, None, :3, 3]
    z = Xd[..., 2]                                                         # D_warped
    front = z > min_depth
    proj = Xd @ K.T
    z_safe = torch.where(front, proj[..., 2], torch.ones_like(z))
    # Points behind the camera get a far-off coordinate: zero padding, and never inside.
    u = torch.where(front, proj[..., 0] / z_safe, torch.full_like(z, -1e6))
    v = torch.where(front, proj[..., 1] / z_safe, torch.full_like(z, -1e6))
    lo = 0.5 - _BORDER_TOL
    inside = (front & (u >= lo) & (u <= W - lo) & (v >= lo) & (v <= H - lo))

    grid = torch.stack([2.0 * u / W - 1.0, 2.0 * v / H - 1.0], dim=-1).reshape(P, 1, H * W, 2)
    # Invalid target pixels are zeroed before sampling: whatever they held (a depth beyond the
    # cap, a NaN) can then never enter D_target, and any weight they receive pulls m_tgt below 1.
    dst_clean = torch.where(valid_dst, depth_dst.to(f64), torch.zeros((), dtype=f64, device=dev))
    d_tgt = F.grid_sample(dst_clean[:, None], grid, mode="bilinear", padding_mode="zeros",
                          align_corners=False).reshape(P, -1)
    m_tgt = F.grid_sample(valid_dst.to(f64)[:, None], grid, mode="bilinear",
                          padding_mode="zeros", align_corners=False).reshape(P, -1)

    ok = valid_src.reshape(P, -1) & inside & (m_tgt >= 1.0 - 1e-6)
    diff = torch.where(ok, (z - d_tgt).abs() / (z + d_tgt).clamp_min(min_depth),
                       torch.zeros((), dtype=f64, device=dev))
    return diff.sum(dim=1), ok.sum(dim=1).to(f64)


def _direction(depth, valid, K, T_rel, reverse, min_depth, pair_chunk):
    """Per-pair (diff_sum, n_valid) for one direction of the adjacent pairs."""
    if reverse:     # t+1 -> t, with T_{t<-t+1} = inv(T_{t+1<-t})
        src, dst, vs, vd = depth[1:], depth[:-1], valid[1:], valid[:-1]
        T = torch.linalg.inv(T_rel)
    else:           # t -> t+1
        src, dst, vs, vd = depth[:-1], depth[1:], valid[:-1], valid[1:]
        T = T_rel
    sums, counts = [], []
    for s in range(0, src.shape[0], pair_chunk):
        a, b = warp_pairs(src[s:s + pair_chunk], dst[s:s + pair_chunk],
                          vs[s:s + pair_chunk], vd[s:s + pair_chunk],
                          K, T[s:s + pair_chunk], min_depth)
        sums.append(a)
        counts.append(b)
    return torch.cat(sums), torch.cat(counts)


def aggregate_pairs(diff_sum: torch.Tensor, n_valid: torch.Tensor, n_pixels: int) -> dict:
    """Mean over the valid pixels of each pair, then over the pairs that have any.

    A pair with no valid pixel has no mean; it is left out of the clip mean and counted.
    """
    has = n_valid > 0
    per_pair = torch.where(has, diff_sum / n_valid.clamp_min(1),
                           torch.full_like(diff_sum, float("nan")))
    return {
        "gc": float(per_pair[has].mean()) if bool(has.any()) else float("nan"),
        "per_pair": [None if not h else round(float(x), 6) for x, h in zip(per_pair, has)],
        "coverage": float((n_valid / n_pixels).mean()),
        "n_pairs": int(has.sum()),
        "n_empty_pairs": int((~has).sum()),
    }


@torch.no_grad()
def clip_consistency(depth: torch.Tensor, valid: torch.Tensor, K: torch.Tensor,
                     c2w: torch.Tensor, min_depth: float = DEFAULT_MIN_DEPTH,
                     pair_chunk: int = 8) -> dict:
    """Both directions of the adjacent pairs of one clip.

    depth: (T, H, W) metres; valid: (T, H, W) bool; K: (3, 3) at (H, W); c2w: (T, 4, 4)
    camera-to-world of the conditioning trajectory. ``fwd`` = t -> t+1 (the headline),
    ``bwd`` = t+1 -> t (a check: the direction should not change the ranking).
    """
    T, H, W = depth.shape
    assert valid.shape == depth.shape, f"valid {tuple(valid.shape)} != depth {tuple(depth.shape)}"
    assert c2w.shape == (T, 4, 4), f"c2w {tuple(c2w.shape)} does not match T={T}"
    T_rel = relative_poses(c2w.to(depth.device, torch.float64))
    out = {}
    for name, reverse in (("fwd", False), ("bwd", True)):
        s, n = _direction(depth, valid, K, T_rel, reverse, min_depth, pair_chunk)
        agg = aggregate_pairs(s, n, H * W)
        out[f"gc_{name}"] = agg["gc"]
        out[f"gc_{name}_per_pair"] = agg["per_pair"]
        out[f"coverage_{name}"] = agg["coverage"]
        out[f"n_pairs_{name}"] = agg["n_pairs"]
        out[f"n_empty_pairs_{name}"] = agg["n_empty_pairs"]
    return out


# ---------------------------------------------------------------------------
# Self-test on synthetic scenes whose answer is known exactly
# ---------------------------------------------------------------------------

def _plane_depth(K, c2w, n, d, H, W):
    """z-depth of the world plane {X : n.X = d} seen by a camera c2w; NaN where missed."""
    rays_c = pixel_centres(H, W, dtype=torch.float64) @ torch.linalg.inv(K).T     # z = 1
    rays_w = rays_c @ c2w[:3, :3].T
    o = c2w[:3, 3]
    denom = rays_w @ n
    lam = (d - n @ o) / denom
    lam = torch.where((denom.abs() > 1e-12) & (lam > 0), lam, torch.full_like(lam, float("nan")))
    return lam.reshape(H, W)          # the camera-frame ray has z = 1, so lambda IS the z-depth


def _scene_depth(K, c2w, planes, H, W):
    """z-depth of the nearest of several planes (NaN where the ray hits none)."""
    d = torch.stack([_plane_depth(K, c2w, n, dist, H, W) for n, dist in planes])
    return torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d).amin(0).nan_to_num(
        posinf=float("nan"))


def _pose(yaw_deg=0.0, t=(0.0, 0.0, 0.0)):
    """Camera-to-world in the OpenCV camera frame: yaw = rotation about the camera y axis."""
    a = math.radians(yaw_deg)
    c2w = torch.eye(4, dtype=torch.float64)
    c2w[:3, :3] = torch.tensor([[math.cos(a), 0.0, math.sin(a)],
                                [0.0, 1.0, 0.0],
                                [-math.sin(a), 0.0, math.cos(a)]], dtype=torch.float64)
    c2w[:3, 3] = torch.tensor(t, dtype=torch.float64)
    return c2w


def _score(depths, K, c2ws, reverse=False):
    depth = torch.stack(depths)
    valid = valid_depth(depth, max_depth=1e9)
    s, n = _direction(depth, valid, K, relative_poses(torch.stack(c2ws)), reverse,
                      DEFAULT_MIN_DEPTH, 8)
    return aggregate_pairs(s, n, depth.shape[1] * depth.shape[2])


def _run_tests() -> None:
    H, W = 60, 100
    K = torch.tensor([[80.0, 0.0, 50.0], [0.0, 80.0, 30.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    wall = (torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64), 20.0)      # z = 20 m, facing
    ground = (torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), 1.5)     # y = 1.5 m (y down)

    # 1. Same depth, identity motion: every pixel samples itself exactly -> 0, full coverage.
    D = _plane_depth(K, _pose(), *ground, H, W)
    D = torch.where(torch.isnan(D), torch.full_like(D, 30.0), D)
    r = _score([D, D.clone()], K, [_pose(), _pose()])
    assert abs(r["gc"]) < 1e-12 and r["coverage"] == 1.0, r
    print(f"identity motion          : OK (gc {r['gc']:.1e}, coverage {r['coverage']})")

    # 2. Facing wall, 1 m forward: the wall is at 19 m everywhere in frame 1 -> exactly 0.
    #    Coverage = share of frame-0 pixels whose projection stays inside after the 20/19 zoom.
    c0, c1 = _pose(), _pose(t=(0.0, 0.0, 1.0))
    r = _score([_plane_depth(K, c0, *wall, H, W), _plane_depth(K, c1, *wall, H, W)], K, [c0, c1])
    uu = torch.arange(W, dtype=torch.float64) + 0.5
    vv = torch.arange(H, dtype=torch.float64) + 0.5
    zoom = 20.0 / 19.0
    in_u = ((50 + (uu - 50) * zoom >= 0.5) & (50 + (uu - 50) * zoom <= W - 0.5)).double().mean()
    in_v = ((30 + (vv - 30) * zoom >= 0.5) & (30 + (vv - 30) * zoom <= H - 0.5)).double().mean()
    assert abs(r["gc"]) < 1e-12 and abs(r["coverage"] - float(in_u * in_v)) < 1e-12, r
    print(f"wall, 1 m forward        : OK (gc {r['gc']:.1e}, coverage {r['coverage']:.4f} "
          f"= analytic {float(in_u * in_v):.4f})")

    # 3. Same wall with BOTH depth maps scaled by s (a wrong metric scale): closed form
    #    |20s - 1 - 19s| / (20s - 1 + 19s) = |s - 1| / (39 s - 1).
    for s in (0.5, 1.5, 2.0):
        r = _score([_plane_depth(K, c0, *wall, H, W) * s, _plane_depth(K, c1, *wall, H, W) * s],
                   K, [c0, c1])
        expect = abs(s - 1) / (39 * s - 1)
        assert abs(r["gc"] - expect) < 1e-12, (s, r["gc"], expect)
    print("wrong depth scale        : OK (matches |s-1|/(39s-1) at s = 0.5, 1.5, 2)")

    # 4. Lateral move that shifts the wall by exactly 10 px to the left: the first 10
    #    columns leave the image, nothing else does.
    c1 = _pose(t=(10 * 20.0 / 80.0, 0.0, 0.0))
    r = _score([_plane_depth(K, c0, *wall, H, W), _plane_depth(K, c1, *wall, H, W)], K, [c0, c1])
    assert abs(r["gc"]) < 1e-12 and abs(r["coverage"] - (W - 10) / W) < 1e-12, r
    print(f"10 px lateral shift      : OK (coverage {r['coverage']:.2f} = {(W - 10) / W:.2f})")

    # 5. Ground + an oblique wall, 1.2 m forward plus a 3 degree yaw: near 0 with the TRUE
    #    motion (only the bilinear interpolation error is left), far from 0 when the yaw sign
    #    or the travelled distance is wrong. This pins the pose composition order and both
    #    sign conventions. (A ground plane ALONE would not do: its depth map is the same from
    #    any position and heading on the plane, so every such motion scores alike.)
    #    The oblique wall alone has a smooth depth map, so the true motion must be exact up to
    #    the bilinear error (~1e-6); with the ground added, the fold where the two planes meet
    #    leaves ~3e-4 of interpolation error, still 50x below either wrong motion.
    oblique = (torch.tensor([0.35, 0.0, 1.0], dtype=torch.float64) / math.hypot(0.35, 1.0), 18.0)
    c1 = _pose(yaw_deg=3.0, t=(0.0, 0.0, 1.2))
    wrong_yaw, wrong_dist = _pose(yaw_deg=-3.0, t=(0.0, 0.0, 1.2)), _pose(yaw_deg=3.0, t=(0.0, 0.0, 2.4))
    for label, scene, tol in (("oblique wall", [oblique], 1e-5),
                              ("wall + ground", [oblique, ground], 1e-3)):
        D0, D1 = _scene_depth(K, c0, scene, H, W), _scene_depth(K, c1, scene, H, W)
        good = _score([D0, D1], K, [c0, c1])["gc"]
        back = _score([D0, D1], K, [c0, c1], reverse=True)["gc"]
        bad_yaw = _score([D0, D1], K, [c0, wrong_yaw])["gc"]
        bad_dist = _score([D0, D1], K, [c0, wrong_dist])["gc"]
        assert good < tol and back < tol, (label, good, back)
        assert bad_yaw > 1e-2 and bad_dist > 1e-2, (label, bad_yaw, bad_dist)
        print(f"{label + ', move + yaw':<25s}: OK (true {good:.1e}, reverse {back:.1e}; "
              f"wrong yaw {bad_yaw:.1e}, wrong distance {bad_dist:.1e})")
    scene = [oblique, ground]

    # 6. One invalid target pixel, identity motion: only the source pixel sampling it drops.
    D = torch.full((H, W), 25.0, dtype=torch.float64)
    Dt = D.clone()
    Dt[17, 42] = float("nan")
    r = _score([D, Dt], K, [_pose(), _pose()])
    assert abs(r["gc"]) < 1e-12 and abs(r["coverage"] - (1 - 1 / (H * W))) < 1e-12, r
    print(f"one invalid target pixel : OK (coverage {r['coverage']:.6f} = 1 - 1/{H * W})")

    # 7. Aggregation is per pair, then over pairs -- NOT pooled over the pixels of all pairs.
    agg = aggregate_pairs(torch.tensor([10.0, 3.0, 0.0], dtype=torch.float64),
                          torch.tensor([100.0, 10.0, 0.0], dtype=torch.float64), n_pixels=100)
    assert abs(agg["gc"] - 0.2) < 1e-12 and agg["n_pairs"] == 2 and agg["n_empty_pairs"] == 1, agg
    assert agg["per_pair"][2] is None
    print("aggregation              : OK (0.1 and 0.3 -> 0.2, empty pair left out, not pooled)")

    # 8. clip_consistency end to end: three frames driving and turning in the same scene, and
    #    the same frames scored against a trajectory that goes twice as far.
    cs = [_pose(yaw_deg=2.0 * i, t=(0.2 * i, 0.0, 1.0 * i)) for i in range(3)]
    depth = torch.stack([_scene_depth(K, c, scene, H, W) for c in cs])
    out = clip_consistency(depth, valid_depth(depth), K, torch.stack(cs))
    far = torch.stack([_pose(yaw_deg=2.0 * i, t=(0.4 * i, 0.0, 2.0 * i)) for i in range(3)])
    out_far = clip_consistency(depth, valid_depth(depth), K, far)
    assert out["gc_fwd"] < 1e-3 and out["gc_bwd"] < 1e-3 and out["n_pairs_fwd"] == 2, out
    assert out_far["gc_fwd"] > 1e-2, (out["gc_fwd"], out_far["gc_fwd"])
    print(f"clip_consistency         : OK (fwd {out['gc_fwd']:.1e}, bwd {out['gc_bwd']:.1e}; "
          f"trajectory x2 {out_far['gc_fwd']:.1e})")

    # 9. Pose interpolation: exact at the knots, the geodesic midpoint in between, a short
    #    constant-velocity continuation past the end, and a refusal further out.
    knots = torch.stack([_pose(), _pose(yaw_deg=10.0, t=(0.0, 0.0, 2.0)),
                         _pose(yaw_deg=10.0, t=(1.0, 0.0, 3.0))])
    times = torch.tensor([0.0, 1.0, 1.5], dtype=torch.float64)
    got = interpolate_poses(knots, times, torch.tensor([0.0, 1.0, 1.5, 0.5, 1.55],
                                                        dtype=torch.float64))
    assert torch.allclose(got[:3], knots, atol=1e-12), "interpolation is not exact at the knots"
    assert torch.allclose(got[3], _pose(yaw_deg=5.0, t=(0.0, 0.0, 1.0)), atol=1e-12), got[3]
    assert torch.allclose(got[4], _pose(yaw_deg=10.0, t=(1.1, 0.0, 3.1)), atol=1e-12), got[4]
    try:
        interpolate_poses(knots, times, torch.tensor([1.7], dtype=torch.float64))
        raise AssertionError("a query 0.2 s past the end must be refused")
    except ValueError:
        pass
    print("pose interpolation       : OK (knots exact, yaw 0->10 deg midpoint = 5 deg, "
          "continuation past the end, refusal beyond 0.1 s)")


if __name__ == "__main__":
    _run_tests()
    print("\nall checks passed.")
