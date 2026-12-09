"""Dataset for the dedicated LiDAR range-image VAE fine-tune.

Each item is a ``(3, T, H_up, W)`` range-image clip, where ``T`` is a contiguous
``8n+1`` window of the 57-frame clip (LTX temporal compression ×8). Two sources:

  - **precomputed** (``range_images_dir`` set): load the compact native
    ``(T_full, 3, 32, W)`` ``.pt`` written by ``scripts/precompute_lidar_range_images.py``
    (drop-in under ``.precomputed/lidar_range_images/``, readable from DAF on any node),
    slice the window, and upsample 32→256 (nearest, bit-identical to on-the-fly). This
    is the path used for training on a node without the raw sweeps.
  - **on the fly** (no ``range_images_dir``): build from the raw nuScenes ``.pcd.bin``
    sweeps at ``dataroot`` via ``range_image.sweep_to_range_tensor`` (needs the 217 GB of
    raw sweeps locally; pure numpy, no devkit).

``random_window`` samples the window start per item (train) or pins it to 0 (val).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plucker import entry_stem  # noqa: E402
from src.range_image import (  # noqa: E402
    RangeImageConfig,
    get_ring_lut,
    load_sweep,
    sweep_to_range_tensor,
    upsample_range_image,
)


def _check_temporal_bucket(t: int, factor: int = 8) -> int:
    assert t >= 1 and (t - 1) % factor == 0, (
        f"num_frames must be {factor}n+1 for the VAE temporal x{factor} (got {t}); "
        f"use e.g. 9, 17, 25, 33, 57 (LTX x8) / any 4n+1 (Wan x4)."
    )
    return t


class RangeImageVaeDataset(Dataset):
    """Per-clip range-image windows ``(3, T, H_up, W)`` for VAE fine-tuning.

    Returns ``seq`` (fp32) and, when ``return_meta``, also ``(stem, start)``.
    Pass ``range_images_dir`` to read the precomputed native ``.pt`` (preferred on a
    node without the raw sweeps); otherwise builds on the fly from ``dataroot``.
    """

    def __init__(
        self,
        lidar_json: str | Path,
        dataroot: str | Path,
        *,
        num_frames: int = 57,
        cfg: RangeImageConfig | None = None,
        range_images_dir: str | Path | None = None,
        random_window: bool = True,
        return_meta: bool = False,
        seed: int = 0,
        temporal_factor: int = 8,
    ):
        lidar_json = Path(lidar_json)
        with open(lidar_json) as f:
            entries = json.load(f)
        self.num_frames = _check_temporal_bucket(num_frames, temporal_factor)
        self.cfg = cfg or RangeImageConfig()
        self.range_images_dir = Path(range_images_dir) if range_images_dir is not None else None
        self.dataroot = Path(dataroot)

        if self.range_images_dir is not None:
            # Precomputed: keep clips whose .pt exists (lets a subset precompute work).
            self.entries = [e for e in entries
                            if (self.range_images_dir / f"{entry_stem(e)}.pt").exists()]
            assert self.entries, (
                f"no precomputed range images in {self.range_images_dir} for {lidar_json} "
                f"(total {len(entries)}); run scripts/precompute_lidar_range_images.py first."
            )
            self.row_of_ring = None
        else:
            # On the fly: keep clips long enough for one window; needs the ring LUT.
            self.entries = [e for e in entries if len(e["lidar_filenames"]) >= self.num_frames]
            assert self.entries, (
                f"no clips with >= {self.num_frames} sweeps in {lidar_json} (total {len(entries)})"
            )
            self.row_of_ring, _ = get_ring_lut()

        self.random_window = random_window
        self.return_meta = return_meta
        self._seed = seed

    def __len__(self) -> int:
        return len(self.entries)

    def _window_start(self, idx: int, n_total: int) -> int:
        """Window start for clip ``idx`` — a pure function of ``(seed, idx, span)``.

        NOT a draw from the global RNG. The previous version added
        ``torch.randint(0, 1 << 30, (1,))`` to the seed, which made the two other terms
        decorative: the window then depended on how many times the global RNG had been advanced
        before this call, i.e. on num_workers, on the shuffled visit order and on the worker fork
        point. Same ``--seed``, different windows — the opposite of what ``seed=`` promises.

        Consequence to keep in mind: a given clip now gets the SAME window for the whole run
        (a fixed 8n+1 crop out of 57), so the temporal crop is no longer an augmentation that
        varies epoch to epoch. Reintroducing that variety reproducibly needs an explicit epoch
        input (``set_epoch``) mixed in below — and would also need ``persistent_workers=False``,
        since attributes set on the main-process dataset never reach forked worker copies.
        """
        span = n_total - self.num_frames
        if span <= 0 or not self.random_window:
            return 0
        # blake2b rather than `seed + idx * 1009`: the affine form collides across runs
        # (seed=0,idx=1 and seed=1009,idx=0 give the same stream) and correlates neighbouring idx.
        digest = hashlib.blake2b(f"{self._seed}:{idx}".encode(), digest_size=8).digest()
        g = torch.Generator().manual_seed(int.from_bytes(digest, "big") >> 1)  # < 2**63, torch-safe
        return int(torch.randint(0, span + 1, (1,), generator=g).item())

    def _load_precomputed(self, idx: int, stem: str) -> tuple[torch.Tensor, int]:
        d = torch.load(str(self.range_images_dir / f"{stem}.pt"), map_location="cpu", weights_only=True)
        native = d["range_image"]                          # (T_full, 3, 32, W)
        assert native.shape[0] >= self.num_frames, (
            f"{stem}: stored T={native.shape[0]} < num_frames={self.num_frames}"
        )
        start = self._window_start(idx, native.shape[0])
        win = native[start:start + self.num_frames].float()  # (T, 3, 32, W)
        return upsample_range_image(win, self.cfg), start   # (T, 3, H_up, W)

    def _build_on_the_fly(self, idx: int, e: dict) -> tuple[torch.Tensor, int]:
        files = e["lidar_filenames"]
        start = self._window_start(idx, len(files))
        frames = [sweep_to_range_tensor(load_sweep(self.dataroot / rel), self.row_of_ring, self.cfg)
                  for rel in files[start:start + self.num_frames]]
        return torch.stack(frames, dim=0), start            # (T, 3, H_up, W)

    def __getitem__(self, idx: int):
        e = self.entries[idx]
        stem = entry_stem(e)
        # `start` must come back from the loader that actually drew it: with random_window=True it is
        # a fresh draw per __getitem__, so it cannot be recomputed here (and hardcoding 0 silently
        # mislabels every metric with the wrong window).
        seq, start = (self._load_precomputed(idx, stem) if self.range_images_dir is not None
                      else self._build_on_the_fly(idx, e))  # (T, 3, H_up, W)
        seq = seq.permute(1, 0, 2, 3).contiguous()          # (3, T, H_up, W) — VAE input layout
        if self.return_meta:
            return seq, stem, start
        return seq
