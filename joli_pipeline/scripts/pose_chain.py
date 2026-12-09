"""Stitch camera trajectories reconstructed on overlapping windows of the same clip.

Why: OccAny+ cannot place a camera much more than ~100 m from the first frame it is given
(errors.md, 2026-09-10): on fast OpenDV clips the reconstructed position plateaus near 100 m and then
jitters. Reconstructing each half of such a clip separately (user decision, 2026-09-10) keeps every
window under that ceiling; this module puts the halves back together.

Input: windows as (start frame, camera-to-world matrices (L, 4, 4)), each in its OWN world frame (the
frame of its first camera, whatever OccAny returned is re-expressed relative to it). The first window
must start at frame 0 and defines the clip frame. Each next window must overlap the frames already
stitched by at least one frame; it is brought into the clip frame by the similarity (R, t, s) that
best maps its poses onto the stitched poses over the shared frames:

  R  rotation mean of  R_prev[f] @ R_win[f]^T  over the shared frames (chordal mean, SVD projection)
  s  distance travelled across the shared frames, stitched / window — measurable only when both
     exceed ``min_baseline_m``; otherwise 1. Clipped to ``scale_clip``. ``scale=False`` forces 1.
  t  mean over the shared frames of  p_prev[f] - s R p_win[f]

On the shared frames the two estimates are blended (weights ramping linearly from the previous
window to the new one; positions averaged, rotations averaged then projected back onto SO(3)), so the
stitched trajectory has no step at the junction. After them, the new window alone.

Per junction the diagnostics report the residual over the shared frames after alignment (position in
metres, rotation in degrees) and the scale; per window, its extent (largest distance from its first
camera), which is how a window that still reached the ~100 m ceiling is detected.

numpy only (runs in every venv).
"""

from __future__ import annotations

import numpy as np


def _project_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation (Frobenius) to a 3x3 matrix."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _rot_angle_deg(R: np.ndarray) -> float:
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def to_homogeneous(c2w: np.ndarray) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape[-2:] == (4, 4):
        return c2w.copy()
    if c2w.shape[-2:] == (3, 4):
        out = np.zeros(c2w.shape[:-2] + (4, 4))
        out[..., :3, :] = c2w
        out[..., 3, 3] = 1.0
        return out
    raise ValueError(f"c2w must be (...,3,4) or (...,4,4), got {c2w.shape}")


def relative_to_first(c2w: np.ndarray) -> np.ndarray:
    """Re-express a window's poses in the frame of its own first camera."""
    c2w = to_homogeneous(c2w)
    return np.linalg.inv(c2w[0]) @ c2w


def parse_windows(spec: str, n_frames: int) -> list[tuple[int, int]]:
    """'0:31,26:57' -> [(0, 31), (26, 57)] (python slices, end exclusive), checked against n_frames."""
    out = []
    for part in spec.split(","):
        a, b = part.split(":")
        out.append((int(a), int(b)))
    out.sort()
    if out[0][0] != 0:
        raise ValueError(f"windows {spec!r}: the first must start at frame 0")
    if out[-1][1] != n_frames:
        raise ValueError(f"windows {spec!r}: the last must end at the clip length {n_frames}")
    for (a0, b0), (a1, b1) in zip(out, out[1:]):
        if not (a0 < a1 < b0 < b1):
            raise ValueError(f"windows {spec!r}: consecutive windows must overlap by >= 1 frame")
    return out


def stitch_windows(windows: list[tuple[int, np.ndarray]], n_frames: int, scale: bool = True,
                   min_baseline_m: float = 2.0, scale_clip: tuple[float, float] = (0.8, 1.25)):
    """Stitch overlapping window trajectories into one (n_frames, 4, 4) camera-to-clip trajectory.

    Returns (c2w (n_frames, 4, 4), diagnostics dict).
    """
    wins = sorted(((int(s), relative_to_first(c)) for s, c in windows), key=lambda w: w[0])
    if wins[0][0] != 0:
        raise ValueError("the first window must start at frame 0")
    C = np.full((n_frames, 4, 4), np.nan)
    s0, W0 = wins[0]
    C[s0:s0 + len(W0)] = W0
    diag = {"window_extent_m": [float(np.linalg.norm(W0[:, :3, 3], axis=1).max())], "junctions": []}

    for s, W in wins[1:]:
        L = len(W)
        if s + L > n_frames:
            raise ValueError(f"window at {s} of length {L} overruns the clip ({n_frames} frames)")
        frames = np.arange(s, s + L)
        shared = frames[~np.isnan(C[frames, 0, 0])]
        if len(shared) == 0:
            raise ValueError(f"window starting at frame {s} shares no frame with the stitched part")
        idx = shared - s
        Rp, pp = C[shared, :3, :3], C[shared, :3, 3]
        Rw, pw = W[idx, :3, :3], W[idx, :3, 3]
        R = _project_so3(np.einsum("nij,nkj->ik", Rp, Rw))          # mean of Rp @ Rw^T
        sc, scale_used = 1.0, False
        if scale and len(shared) >= 2:
            dp = np.linalg.norm(pp[-1] - pp[0])
            dw = np.linalg.norm(pw[-1] - pw[0])
            if dp > min_baseline_m and dw > min_baseline_m:
                sc = float(np.clip(dp / dw, *scale_clip))
                scale_used = True
        t = (pp - sc * (R @ pw.T).T).mean(axis=0)
        A = np.eye(4)
        A[:3, :3] = R
        A[:3, 3] = t
        S = np.diag([sc, sc, sc, 1.0])
        aligned = A @ S @ W                                          # translations scaled, rotations R @ Rw
        aligned[:, :3, :3] = np.einsum("ij,njk->nik", R, W[:, :3, :3])

        res_pos = np.linalg.norm(aligned[idx, :3, 3] - pp, axis=1)
        res_rot = [_rot_angle_deg(a.T @ b) for a, b in zip(aligned[idx, :3, :3], Rp)]
        n = len(shared)
        for k, f in enumerate(shared):                               # blend over the shared frames
            a = (k + 1) / (n + 1)
            p = (1 - a) * C[f, :3, 3] + a * aligned[f - s, :3, 3]
            Rb = _project_so3((1 - a) * C[f, :3, :3] + a * aligned[f - s, :3, :3])
            C[f] = np.eye(4)
            C[f, :3, :3] = Rb
            C[f, :3, 3] = p
        rest = frames[np.isnan(C[frames, 0, 0])]
        C[rest] = aligned[rest - s]
        diag["window_extent_m"].append(float(np.linalg.norm(W[:, :3, 3], axis=1).max()))
        diag["junctions"].append({
            "start": int(s), "n_shared": int(n), "scale": sc, "scale_measured": scale_used,
            "res_pos_m_mean": float(res_pos.mean()), "res_pos_m_max": float(res_pos.max()),
            "res_rot_deg_mean": float(np.mean(res_rot)), "res_rot_deg_max": float(np.max(res_rot)),
        })
    if np.isnan(C).any():
        raise ValueError("the windows do not cover every frame of the clip")
    return C, diag


# ----------------------------------------------------------------------------------- self-test ----

def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rand_rot(rng, deg):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    a = np.radians(deg)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _synthetic(n=57, speed=30.0, yaw_rate=0.004, fps=12.0):
    """Camera (OpenCV axes: z forward, y down) on a car turning gently, `speed` m/s."""
    R_cam_in_ego = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])   # camera -> ego (x fwd, y left, z up)
    T = []
    x = y = yaw = 0.0
    for k in range(n):
        E = np.eye(4)
        E[:3, :3] = _rot_z(yaw) @ R_cam_in_ego
        E[:3, 3] = [x, y, 1.5]
        T.append(E)
        x += speed / fps * np.cos(yaw)
        y += speed / fps * np.sin(yaw)
        yaw += yaw_rate
    T = np.stack(T)
    return np.linalg.inv(T[0]) @ T                                  # relative to the first camera


def self_test() -> None:
    rng = np.random.default_rng(0)
    gt = _synthetic()
    n = len(gt)
    assert parse_windows("0:31,26:57", n) == [(0, 31), (26, 57)]
    for bad in ("1:31,26:57", "0:31,31:57", "0:31,26:56"):
        try:
            parse_windows(bad, n)
            raise AssertionError(f"{bad} should be refused")
        except ValueError:
            pass

    def make(spec, scale_second=1.0, noise_m=0.0, noise_deg=0.0):
        wins = []
        for i, (a, b) in enumerate(parse_windows(spec, n)):
            w = np.linalg.inv(gt[a]) @ gt[a:b]                       # each window in its own frame
            G = np.eye(4)
            G[:3, :3] = _rand_rot(rng, 30.0)
            G[:3, 3] = rng.normal(size=3) * 5.0
            w = G @ w                                               # arbitrary world frame per window
            if i > 0:
                w[:, :3, 3] *= scale_second
            w[:, :3, 3] += rng.normal(size=(len(w), 3)) * noise_m
            for k in range(len(w)):
                w[k, :3, :3] = w[k, :3, :3] @ _rand_rot(rng, noise_deg)
            wins.append((a, w))
        return wins

    # exact data, two halves: exact recovery
    C, d = stitch_windows(make("0:31,26:57"), n)
    assert np.abs(C - gt).max() < 1e-9, np.abs(C - gt).max()
    assert d["junctions"][0]["n_shared"] == 5 and abs(d["junctions"][0]["scale"] - 1.0) < 1e-9
    # second window 10 % too large: the overlap measures it and undoes it
    C, d = stitch_windows(make("0:31,26:57", scale_second=1.1), n)
    assert abs(d["junctions"][0]["scale"] - 1 / 1.1) < 1e-6, d
    assert np.abs(C[:, :3, 3] - gt[:, :3, 3]).max() < 1e-6
    # ...and without scale estimation the far end is off by ~10 % of the second half
    C, _ = stitch_windows(make("0:31,26:57", scale_second=1.1), n, scale=False)
    assert np.linalg.norm(C[-1, :3, 3] - gt[-1, :3, 3]) > 3.0
    # thirds, with noise: final-position error stays small next to a ~130 m trajectory
    C, d = stitch_windows(make("0:21,18:39,36:57", noise_m=0.05, noise_deg=0.1), n)
    err = np.linalg.norm(C[:, :3, 3] - gt[:, :3, 3], axis=1)
    assert err.max() < 2.0, err.max()
    assert len(d["junctions"]) == 2 and len(d["window_extent_m"]) == 3
    # stitched rotations stay rotations and the trajectory has no step at the junctions
    for R in C[:, :3, :3]:
        assert abs(np.linalg.det(R) - 1) < 1e-9 and np.abs(R @ R.T - np.eye(3)).max() < 1e-9
    steps = np.linalg.norm(np.diff(C[:, :3, 3], axis=0), axis=1)
    assert steps.max() < 1.5 * (30.0 / 12.0) + 0.3, steps.max()
    # a stationary clip: no measurable baseline, scale stays 1
    still = np.tile(np.eye(4), (n, 1, 1))
    C, d = stitch_windows([(0, still[:31]), (26, still[26:])], n)
    assert d["junctions"][0]["scale_measured"] is False and np.abs(C - still).max() < 1e-12
    # window extent = the farthest camera of the window from its first one (30 frames at 30 m/s ~ 75 m)
    ext0 = stitch_windows(make("0:31,26:57"), n)[1]["window_extent_m"][0]
    assert abs(ext0 - np.linalg.norm(gt[30, :3, 3] - gt[0, :3, 3])) < 1e-6 and 74.0 < ext0 < 75.1, ext0
    print("pose_chain self-test: OK (exact, scaled, noisy thirds, stationary, extents)")


if __name__ == "__main__":
    self_test()
