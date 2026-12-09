# Modified for JoLI from Lightricks/LTX-Video-Trainer (Apache-2.0).
# Adapted from https://github.com/a-r-r-o-w/finetrainers/blob/main/finetrainers/dataset.py

import bisect
from itertools import accumulate
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ltxv_trainer import logger

# Constants for precomputed data directories
PRECOMPUTED_DIR_NAME = ".precomputed"


class DummyDataset(Dataset):
    """Produce random latents and prompt embeddings. For minimal demonstration and benchmarking purposes"""

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        num_frames: int = 25,
        fps: int = 24,
        dataset_length: int = 200,
        latent_dim: int = 128,
        latent_spatial_compression_ratio: int = 32,
        latent_temporal_compression_ratio: int = 8,
        prompt_embed_dim: int = 4096,
        prompt_sequence_length: int = 256,
    ) -> None:
        if width % 32 != 0:
            raise ValueError(f"Width must be divisible by 32, got {width=}")

        if height % 32 != 0:
            raise ValueError(f"Height must be divisible by 32, got {height=}")

        if num_frames % 8 != 1:
            raise ValueError(f"Number of frames must have a remainder of 1 when divided by 8, got {num_frames=}")

        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.fps = fps
        self.dataset_length = dataset_length
        self.latent_dim = latent_dim
        self.num_latent_frames = (num_frames - 1) // latent_temporal_compression_ratio + 1
        self.latent_height = height // latent_spatial_compression_ratio
        self.latent_width = width // latent_spatial_compression_ratio
        self.latent_sequence_length = self.num_latent_frames * self.latent_height * self.latent_width
        self.prompt_embed_dim = prompt_embed_dim
        self.prompt_sequence_length = prompt_sequence_length

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int) -> dict[str, dict[str, Tensor]]:
        return {
            "latent_conditions": {
                "latents": torch.randn(1, self.latent_sequence_length, self.latent_dim),  # random video latents
                "num_frames": self.num_latent_frames,
                "height": self.latent_height,
                "width": self.latent_width,
                "fps": self.fps,
            },
            "text_conditions": {
                "prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),  # random text embeddings
                "prompt_attention_mask": torch.ones(
                    self.prompt_sequence_length,
                    dtype=torch.bool,
                ),  # random attention mask
            },
        }


class PrecomputedDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        data_sources: dict[str, str] | list[str] | None = None,
    ) -> None:
        """
        Generic dataset for loading precomputed data from multiple sources.

        Args:
            data_root: Root directory containing preprocessed data
            data_sources: Either:
                         - Dict mapping directory names to output keys
                         - List of directory names (keys will equal values)
                         - None (defaults to ["latents", "conditions"])

        Example:
            # Standard mode (list)
            dataset = PrecomputedDataset("data/", ["latents", "conditions"])

            # Standard mode (dict)
            dataset = PrecomputedDataset("data/", {"latents": "latent_conditions", "conditions": "text_conditions"})

            # IC-LoRA mode
            dataset = PrecomputedDataset("data/", ["latents", "conditions", "ref_latents"])
        """
        super().__init__()

        self.data_root = self._setup_data_root(data_root)
        self.data_sources = self._normalize_data_sources(data_sources)
        self.source_paths = self._setup_source_paths()
        self.sample_files = self._discover_samples()
        self._validate_setup()

    @staticmethod
    def _setup_data_root(data_root: str) -> Path:
        """Setup and validate the data root directory."""
        data_root = Path(data_root)

        if not data_root.exists():
            raise FileNotFoundError(f"Data root directory does not exist: {data_root}")

        # If the given path is the dataset root, use the precomputed sub-directory
        if (data_root / PRECOMPUTED_DIR_NAME).exists():
            data_root = data_root / PRECOMPUTED_DIR_NAME

        return data_root

    @staticmethod
    def _normalize_data_sources(data_sources: dict[str, str] | list[str] | None) -> dict[str, str]:
        """Normalize data_sources input to a consistent dict format."""
        if data_sources is None:
            # Default sources
            return {"latents": "latent_conditions", "conditions": "text_conditions"}
        elif isinstance(data_sources, list):
            # Convert list to dict where keys equal values
            return {source: source for source in data_sources}
        elif isinstance(data_sources, dict):
            return data_sources.copy()
        else:
            raise TypeError(f"data_sources must be dict, list, or None, got {type(data_sources)}")

    def _setup_source_paths(self) -> dict[str, Path]:
        """Map data source names to their actual directory paths."""
        source_paths = {}

        for dir_name in self.data_sources:
            source_path = self.data_root / dir_name
            source_paths[dir_name] = source_path

            # Check that all sources exist.
            if not source_path.exists():
                raise FileNotFoundError(f"Required {dir_name} directory does not exist: {source_path}")

        return source_paths

    def _discover_samples(self) -> dict[str, list[Path]]:
        """Discover all valid sample files across all data sources."""
        # Use first data source as the reference to discover samples
        data_key = "latents" if "latents" in self.data_sources else next(iter(self.data_sources.keys()))
        data_path = self.source_paths[data_key]
        data_files = list(data_path.glob("**/*.pt"))

        # Skip legacy horizontal-flip pre-baked augmentation stems (no longer used).
        data_files = [p for p in data_files if not p.stem.endswith("_fliph")]

        if not data_files:
            raise ValueError(f"No data files found in {data_path}")

        # Initialize sample files dict
        sample_files = {output_key: [] for output_key in self.data_sources.values()}

        # For each data file, find corresponding files in other sources
        for data_file in data_files:
            rel_path = data_file.relative_to(data_path)

            # Check if corresponding files exist in ALL sources
            if self._all_source_files_exist(data_file, rel_path):
                self._fill_sample_data_files(data_file, rel_path, sample_files)

        return sample_files

    def _all_source_files_exist(self, data_file: Path, rel_path: Path) -> bool:
        """Check if corresponding files exist in all data sources."""
        for dir_name in self.data_sources:
            expected_path = self._get_expected_file_path(dir_name, data_file, rel_path)
            if not expected_path.exists():
                logger.warning(
                    f"No matching {dir_name} file found for: {data_file.name} (expected in: {expected_path})"
                )
                return False

        return True

    def _get_expected_file_path(self, dir_name: str, data_file: Path, rel_path: Path) -> Path:
        """Get the expected file path for a given data source."""
        source_path = self.source_paths[dir_name]

        # For conditions, handle legacy naming where latent_X.pt maps to condition_X.pt
        if dir_name == "conditions" and data_file.name.startswith("latent_"):
            return source_path / f"condition_{data_file.stem[7:]}.pt"

        return source_path / rel_path

    def _fill_sample_data_files(self, data_file: Path, rel_path: Path, sample_files: dict[str, list[Path]]) -> None:
        """Add a valid sample to the sample_files tracking."""
        for dir_name, output_key in self.data_sources.items():
            expected_path = self._get_expected_file_path(dir_name, data_file, rel_path)
            sample_files[output_key].append(expected_path.relative_to(self.source_paths[dir_name]))

    def _validate_setup(self) -> None:
        """Validate that the dataset setup is correct."""
        if not self.sample_files:
            raise ValueError("No valid samples found - all data sources must have matching files")

        # Verify all output keys have the same number of samples
        sample_counts = {key: len(files) for key, files in self.sample_files.items()}
        if len(set(sample_counts.values())) > 1:
            raise ValueError(f"Mismatched sample counts across sources: {sample_counts}")

    def __len__(self) -> int:
        # Use the first output key as reference count
        first_key = next(iter(self.sample_files.keys()))
        return len(self.sample_files[first_key])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        result = {}

        for dir_name, output_key in self.data_sources.items():
            source_path = self.source_paths[dir_name]
            file_rel_path = self.sample_files[output_key][index]
            file_path = source_path / file_rel_path

            try:
                data = torch.load(file_path, map_location="cpu", weights_only=True)
                result[output_key] = data
            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} from {file_path}: {e}") from e

        # Add index for debugging
        result["idx"] = index
        # Expose the per-sample file stem so trainers that need to look up
        # external metadata (e.g. Plücker camera params keyed by clip name) can
        # do so without re-implementing file discovery.
        first_output_key = next(iter(self.data_sources.values()))
        stem = self.sample_files[first_output_key][index].stem
        result["stem"] = stem


        return result


#: nuScenes camera ring, in geometric order starting at the front. The order itself is arbitrary for
#: the model (the RRE ray geometry is what identifies a view), but it MUST be identical between
#: training and inference, so it is versioned here and echoed in the run config.
RING_CAMERAS = ("front", "left", "backleft", "back", "backright", "right")

#: Per-view metadata that legitimately DIFFERS between the cameras of one clip, so the "all views agree"
#: check of MultiCamPrecomputedDataset skips it. ``depth_subdir`` is pure provenance: the ring's front
#: depth latents were copied from nuscenes_clips ('occany_depth') while the five other views were encoded
#: from a chunk staging dir ('depth') -- checking it crashed the depth-ring run on its first sample.
#: ``depth_scale`` is a deliberate PER-CAMERA calibration (the wide-angle CAM_BACK depth is rescaled
#: against the LiDAR, 2026-09-11). Everything else (grid, fps, normalisation, VAE source) must agree.
PER_VIEW_METADATA = frozenset({"depth_subdir", "depth_scale"})


class MultiCamPrecomputedDataset(Dataset):
    """One sample = one clip seen by ALL cameras of the ring, for the multi-camera dual-branch run.

    ``PrecomputedDataset`` keys strictly by file stem, and the camera is baked INTO that stem
    (``scene-0001_clip000_front``), so each view is an independent sample there. Here the views of a
    clip are grouped: per-camera sources are stacked on a new axis 1 in the fixed ``cameras`` order,
    giving ``latents (B, n_cams, L_cam, 128)`` / ``ray_geom_rgb (B, n_cams, L_cam, 6)`` etc., which
    ``JointRgbLidarTrainingStrategy`` flattens to the canonical ``(cam, t, h, w)`` token axis.

    Three source keyings, **auto-detected** per directory at construction (a directory that has
    neither form is a hard error, never a silently dropped source):

    * **per-camera, stacked** — ``<base>_<cam>.pt`` exists: ``latents``, ``raxel_latents``,
      ``ray_geom_rgb``. All ``n_cams`` files are loaded and stacked.
    * **per-camera, front only** — same file layout, but the content is identical across views and
      the model consumes ONE copy: ``conditions`` (the ring shares a single caption by design, and
      the non-front files are symlinks to the front one — stacking would multiply a 2 MB T5 tensor
      by six for nothing).
    * **bare stem** — ``<base>.pt``: the LiDAR sources (``lidar_range_latents_*``, ``ray_geom_lidar``,
      ``rabeam_latents_*``). One 360° sensor, one file per clip, passed through unchanged.

    A clip is kept only if EVERY camera is present in every per-camera source and the bare stem is
    present in every shared source; incomplete groups are dropped with a count (they are the tail
    windows where one camera's sweep stream ran out).

    ``concat_sources``: per-camera sources whose views do NOT share one latent grid (the front at full
    resolution, the side views reduced — ``model.lidar_other_views_downsample``). Their views are
    concatenated on the TOKEN axis in ``cameras`` order instead of stacked, giving ``(B, L_total, C)``,
    and the payload gains ``view_grids`` ``(n_cams, 3)`` = ``[num_frames, height, width]`` per view
    (``height``/``width`` keep view 0's values).
    """

    def __init__(
        self,
        data_root: str,
        data_sources: dict[str, str] | list[str] | None = None,
        cameras: tuple[str, ...] | list[str] = RING_CAMERAS,
        *,
        front_only_sources: tuple[str, ...] = ("conditions",),
        concat_sources: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.data_root = PrecomputedDataset._setup_data_root(data_root)
        self.data_sources = PrecomputedDataset._normalize_data_sources(data_sources)
        self.cameras = tuple(cameras)
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"duplicate camera in {self.cameras}")
        if len(self.cameras) < 2:
            raise ValueError(f"multi-cam needs >= 2 cameras, got {self.cameras}")
        self._front_only = frozenset(front_only_sources)
        self._concat = frozenset(concat_sources)
        if self._concat & self._front_only:
            raise ValueError(f"sources both front-only and concatenated: {sorted(self._concat & self._front_only)}")

        self.source_paths: dict[str, Path] = {}
        for dir_name in self.data_sources:
            p = self.data_root / dir_name
            if not p.exists():
                raise FileNotFoundError(f"Required {dir_name} directory does not exist: {p}")
            self.source_paths[dir_name] = p

        self._keying = self._detect_keying()
        self.bases = self._discover_groups()
        # Bare-stem paths, so Trainer._load_dataset_class_labels() looks classes up by clip (the key
        # clip_classes.json uses), not by a camera-suffixed stem.
        self.sample_files = {
            output_key: [Path(f"{b}.pt") for b in self.bases] for output_key in self.data_sources.values()
        }
        logger.info(
            f"MultiCamPrecomputedDataset: {len(self.bases)} clips x {len(self.cameras)} cameras "
            f"({', '.join(self.cameras)}); per-camera sources "
            f"{sorted(d for d, k in self._keying.items() if k == 'per_cam')}, shared "
            f"{sorted(d for d, k in self._keying.items() if k == 'bare')}"
        )

    def _detect_keying(self) -> dict[str, str]:
        """Per source dir: ``'per_cam'`` (``<base>_<cam>.pt``) or ``'bare'`` (``<base>.pt``)."""
        cam0 = self.cameras[0]
        suffix = f"_{cam0}"
        keying: dict[str, str] = {}
        for dir_name, path in self.source_paths.items():
            has_per_cam = next(path.glob(f"*{suffix}.pt"), None) is not None
            if has_per_cam:
                keying[dir_name] = "per_cam"
                continue
            any_file = next(path.glob("*.pt"), None)
            if any_file is None:
                raise ValueError(f"{dir_name} directory is empty: {path}")
            keying[dir_name] = "bare"
        return keying

    def _discover_groups(self) -> list[str]:
        """Base stems (``scene-XXXX_clipYYY``) present in EVERY source, for EVERY camera."""
        ref = "latents" if "latents" in self.data_sources else next(iter(self.data_sources))
        if self._keying[ref] != "per_cam":
            raise ValueError(
                f"the reference source '{ref}' is not camera-suffixed — is {self.source_paths[ref]} "
                f"really a multi-camera dataset? (expected files like <stem>_{self.cameras[0]}.pt)"
            )
        cam0 = self.cameras[0]
        bases = sorted(
            p.stem[: -len(f"_{cam0}")]
            for p in self.source_paths[ref].glob(f"*_{cam0}.pt")
            if not p.stem.endswith("_fliph")
        )
        if not bases:
            raise ValueError(f"No `*_{cam0}.pt` files found in {self.source_paths[ref]}")

        kept, dropped = [], 0
        for base in bases:
            ok = True
            for dir_name, path in self.source_paths.items():
                if self._keying[dir_name] == "bare":
                    ok = (path / f"{base}.pt").exists()
                elif dir_name in self._front_only:
                    ok = (path / f"{base}_{cam0}.pt").exists()
                else:
                    ok = all((path / f"{base}_{c}.pt").exists() for c in self.cameras)
                if not ok:
                    break
            if ok:
                kept.append(base)
            else:
                dropped += 1
        if not kept:
            raise ValueError("No complete camera groups found — every clip is missing some source/camera")
        if dropped:
            logger.warning(
                f"MultiCamPrecomputedDataset: dropped {dropped}/{len(bases)} clips with an incomplete "
                f"camera ring or a missing shared source"
            )
        return kept

    @staticmethod
    def _stack_views(views: list[dict], base: str, dir_name: str) -> dict:
        """Stack the per-camera payload tensors on a new axis 0; scalars must agree across views.

        Keys in ``PER_VIEW_METADATA`` (provenance / per-camera calibration) are dropped from the
        output instead of being compared: they may differ or be absent from some views, and keeping
        them would make the collated batch depend on which camera happens to come first.
        """
        out = {}
        for key, val in views[0].items():
            if key in PER_VIEW_METADATA:
                continue
            others = [v[key] for v in views[1:]]
            if isinstance(val, Tensor) and val.ndim >= 2:
                out[key] = torch.stack([val] + others, dim=0)
            else:
                for i, o in enumerate(others, start=1):
                    same = torch.equal(o, val) if isinstance(val, Tensor) else o == val
                    if not same:
                        raise RuntimeError(
                            f"{dir_name}: metadata '{key}' differs across cameras for {base} "
                            f"({val!r} vs {o!r}) — all views must share one latent grid"
                        )
                out[key] = val
        return out

    @staticmethod
    def _concat_views(views: list[dict], base: str, dir_name: str) -> dict:
        """Concatenate the per-camera payload tensors on the TOKEN axis (dim 0), for views whose latent
        grids differ. ``height``/``width`` may differ across views (view 0's are kept, every view's grid
        goes to ``view_grids``); every other scalar must agree, as in :meth:`_stack_views`."""
        out = {}
        for key, val in views[0].items():
            if key in PER_VIEW_METADATA:
                continue
            others = [v[key] for v in views[1:]]
            if isinstance(val, Tensor) and val.ndim >= 2:
                out[key] = torch.cat([val] + others, dim=0)
            elif key in ("height", "width"):
                out[key] = val
            else:
                for o in others:
                    same = torch.equal(o, val) if isinstance(val, Tensor) else o == val
                    if not same:
                        raise RuntimeError(
                            f"{dir_name}: metadata '{key}' differs across cameras for {base} ({val!r} vs {o!r})")
                out[key] = val
        out["view_grids"] = torch.tensor(
            [[int(v["num_frames"]), int(v["height"]), int(v["width"])] for v in views], dtype=torch.long)
        return out

    def __len__(self) -> int:
        return len(self.bases)

    def __getitem__(self, index: int) -> dict:
        base = self.bases[index]
        result: dict = {}
        for dir_name, output_key in self.data_sources.items():
            path = self.source_paths[dir_name]
            try:
                if self._keying[dir_name] == "bare":
                    result[output_key] = torch.load(path / f"{base}.pt", map_location="cpu", weights_only=True)
                elif dir_name in self._front_only:
                    result[output_key] = torch.load(
                        path / f"{base}_{self.cameras[0]}.pt", map_location="cpu", weights_only=True)
                else:
                    views = [
                        torch.load(path / f"{base}_{c}.pt", map_location="cpu", weights_only=True)
                        for c in self.cameras
                    ]
                    if dir_name in self._concat:
                        result[output_key] = self._concat_views(views, base, dir_name)
                    else:
                        result[output_key] = self._stack_views(views, base, dir_name)
            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} for clip {base}: {e}") from e
        result["idx"] = index
        result["stem"] = base
        return result


class MultiRootPrecomputedDataset(Dataset):
    """Concatenate several ``PrecomputedDataset`` roots into one training set.

    Used to mix multiple datasets that share the same ``.precomputed/`` subdir
    layout (e.g. nuScenes + NCore). It re-exposes the two attributes the trainer
    relies on beyond ``__len__`` / ``__getitem__`` — ``data_sources`` and
    ``sample_files`` — with ``sample_files`` concatenated in the SAME order as the
    global ``__getitem__`` index, so the class-weighted sampler and stem lookups
    in ``Trainer._load_dataset_class_labels`` keep working unchanged.

    Every root must yield the same ``data_sources`` mapping (identical subdirs).
    A single root is functionally identical to ``PrecomputedDataset`` itself.
    """

    def __init__(
        self,
        data_roots: list[str],
        data_sources: dict[str, str] | list[str] | None = None,
    ) -> None:
        super().__init__()
        if not data_roots:
            raise ValueError("MultiRootPrecomputedDataset requires at least one data root")

        self._datasets = [
            PrecomputedDataset(root, data_sources=data_sources)
            for root in data_roots
        ]

        self.data_sources = self._datasets[0].data_sources
        for ds in self._datasets[1:]:
            if ds.data_sources != self.data_sources:
                raise ValueError(
                    "All data roots must share the same data_sources mapping; got "
                    f"{ds.data_sources} vs {self.data_sources}"
                )

        self._lengths = [len(ds) for ds in self._datasets]
        self._cum = list(accumulate(self._lengths))

        # Concatenate per-source sample files in global index order (root 0, then
        # root 1, ...) so ``sample_files[key][i].stem`` lines up with item ``i``.
        self.sample_files = {
            key: [rel for ds in self._datasets for rel in ds.sample_files[key]]
            for key in self._datasets[0].sample_files
        }

        logger.info(
            f"MultiRootPrecomputedDataset: {len(self)} samples across {len(self._datasets)} roots "
            f"(per-root: {self._lengths})."
        )

    def __len__(self) -> int:
        return self._cum[-1] if self._cum else 0

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        ds_idx = bisect.bisect_right(self._cum, index)
        prev = self._cum[ds_idx - 1] if ds_idx > 0 else 0
        item = self._datasets[ds_idx][index - prev]
        item["idx"] = index  # overwrite the sub-dataset's local idx with the global one
        return item
