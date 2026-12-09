"""Shared camera calibration, clip IDs and pixel geometry for JoLI ray conditioning."""
import json
from pathlib import Path

import torch


def entry_stem(entry: dict) -> str:
    """Build the canonical stem (= ``.pt`` basename) for a cam/traj JSON entry.

    Single-camera datasets (legacy) have no ``cam_short`` key and fall back to
    the bare ``scene-XXXX_clipYYY`` form, preserving backwards compatibility.
    Multi-camera datasets (e.g. nuscenes_clips_aug) carry a ``cam_short``
    field set to ``"front"`` / ``"left"`` / ``"right"`` and produce
    ``scene-XXXX_clipYYY_<cam_short>`` stems that match the suffixed mp4 and
    ``.pt`` filenames.
    """
    base = f"{entry['scene_name']}_clip{entry['clip_idx']:03d}"
    cam_short = entry.get("cam_short")
    return f"{base}_{cam_short}" if cam_short else base


def scale_intrinsics(
    K_3x3: torch.Tensor,
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
) -> torch.Tensor:
    assert K_3x3.shape[-2:] == (3, 3), f"expected (..., 3, 3), got {tuple(K_3x3.shape)}"
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    sx = dst_w / src_w
    sy = dst_h / src_h
    S = K_3x3.new_tensor([[sx, 0.0, 0.0],
                          [0.0, sy, 0.0],
                          [0.0, 0.0, 1.0]])
    return S @ K_3x3


def k3x3_to_fxfycxcy(K_3x3: torch.Tensor) -> torch.Tensor:
    fx = K_3x3[..., 0, 0]
    fy = K_3x3[..., 1, 1]
    cx = K_3x3[..., 0, 2]
    cy = K_3x3[..., 1, 2]
    return torch.stack([fx, fy, cx, cy], dim=-1)


_PIXEL_GRID_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def pixel_centre_grid(H: int, W: int, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached ``(i, j)`` pixel-centre grids, each ``(1, 1, H*W)``.

    ``i`` = column + 0.5, ``j`` = row + 0.5, row-major (h then w) — the grid both
    :func:`ray_condition` and :func:`src.raxel.raxel_condition` build. It is a deterministic
    function of ``(H, W, device, dtype)``, all constant across a run, yet the batched variants
    (``compute_plucker_for_batch`` / ``compute_raxel_for_batch``) run once per TRAINING STEP —
    so it is built once and shared. The tensors are only ever read (every consumer writes into
    a fresh tensor), so sharing them is safe.
    """
    key = (int(H), int(W), str(device), dtype)
    grid = _PIXEL_GRID_CACHE.get(key)
    if grid is None:
        j, i = torch.meshgrid(
            torch.linspace(0, H - 1, H, device=device, dtype=dtype),
            torch.linspace(0, W - 1, W, device=device, dtype=dtype),
            indexing="ij",
        )
        grid = (i.reshape(1, 1, H * W) + 0.5, j.reshape(1, 1, H * W) + 0.5)
        _PIXEL_GRID_CACHE[key] = grid
    return grid


def build_c2w(T_ego0_ego: torch.Tensor, T_ego_cam: torch.Tensor) -> torch.Tensor:
    assert T_ego0_ego.shape[-2:] == (4, 4)
    assert T_ego_cam.shape == (4, 4)
    return T_ego0_ego @ T_ego_cam


class PluckerCamLookup:
    """In-memory map ``stem -> camera params`` for Plücker conditioning.

    Loads the per-split camera JSON once at trainer init (≈18 MB stacked for
    the full nuScenes train split). At each step the trainer fetches a batch
    of cam params by clip stem and feeds them to ``compute_plucker_for_batch``.
    Avoids any per-clip precompute: the heavy ``(T, 6, H, W)`` Plücker maps
    are reconstructed lazily on the GPU.
    """

    def __init__(self, cam_json_path: str | Path):
        cam_json_path = Path(cam_json_path)
        with open(cam_json_path) as f:
            entries = json.load(f)
        assert len(entries) > 0, f"empty cam JSON: {cam_json_path}"

        self._idx: dict[str, int] = {}
        intrinsics: list = []
        src_hws: list = []
        T_ego_cams: list = []
        T_ego0_egos: list = []
        T_first = int(entries[0]["num_frames"])
        for i, e in enumerate(entries):
            stem = entry_stem(e)
            self._idx[stem] = i
            assert int(e["num_frames"]) == T_first, (
                f"non-uniform num_frames in {cam_json_path}: "
                f"{stem} has {e['num_frames']} vs {T_first}"
            )
            intrinsics.append(e["cam_intrinsics"])
            src_hws.append(e["src_hw"])
            T_ego_cams.append(e["T_ego_cam"])
            T_ego0_egos.append(e["T_ego0_ego"])

        self.cam_intrinsics = torch.tensor(intrinsics, dtype=torch.float32)   # (N, 3, 3)
        self.src_hw = torch.tensor(src_hws, dtype=torch.int32)                # (N, 2)
        self.T_ego_cam = torch.tensor(T_ego_cams, dtype=torch.float32)        # (N, 4, 4)
        self.T_ego0_ego = torch.tensor(T_ego0_egos, dtype=torch.float32)      # (N, T, 4, 4)
        self.num_frames = T_first
        self.num_clips = len(entries)

    def __contains__(self, stem: str) -> bool:
        return stem in self._idx

    def get_batch(
        self,
        stems: list[str],
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Return a default-collate-style dict for ``compute_plucker_for_batch``."""
        try:
            idx = torch.tensor([self._idx[s] for s in stems], dtype=torch.long)
        except KeyError as e:
            raise KeyError(
                f"stem {e.args[0]!r} not found in cam lookup "
                f"({self.num_clips} clips); is the cam JSON the same split as the dataset?"
            ) from e
        return {
            "cam_intrinsics": self.cam_intrinsics[idx].to(device=device, dtype=dtype),
            "src_hw": self.src_hw[idx].to(device=device),
            "T_ego_cam": self.T_ego_cam[idx].to(device=device, dtype=dtype),
            "T_ego0_ego": self.T_ego0_ego[idx].to(device=device, dtype=dtype),
        }
