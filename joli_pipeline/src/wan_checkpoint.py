"""Transactional Wan resumes. A manifest is published only after every rank and both weights.

Weight filenames stay compatible with generation. Optimizer shards are step-specific; incomplete
saves cannot overwrite the previous resume. No torch import in the chain's lightweight selector.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

FORMAT = "wan_resume_v1"


def step_dir(root: Path, step: int) -> Path:
    return Path(root) / "wan_resume" / f"step_{step:05d}"


def optimizer_path(root: Path, step: int, rank: int) -> Path:
    return step_dir(root, step) / f"optimizer_state_rank{rank}.pt"


def marker_path(root: Path, step: int) -> Path:
    return step_dir(root, step) / "complete.json"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def record_optimizer(root: Path, step: int, rank: int, world_size: int, state: dict) -> None:
    import torch

    if marker_path(root, step).exists():
        validate_checkpoint(root, step, world_size)
        return  # published steps are immutable, including duplicate final saves
    path = optimizer_path(root, step, rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save({"step": step, "world_size": world_size, "rank": rank, "optimizer": state}, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    atomic_json(path.with_suffix(".json"), dict(step=step, world_size=world_size, rank=rank,
                                               size=path.stat().st_size))


def _check_file(path: Path, size: int) -> None:
    if size <= 0 or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"missing/truncated checkpoint file: {path}")
    if path.suffix == ".safetensors":
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                if not list(f.keys()):
                    raise ValueError(f"empty tensor checkpoint: {path}")
        except SafetensorError as e:
            raise ValueError(f"invalid safetensors checkpoint: {path}") from e
    else:
        # torch.save's central directory catches truncated files without reading GB of tensor data.
        with zipfile.ZipFile(path) as f:
            if not any(n.endswith("/data.pkl") for n in f.namelist()):
                raise ValueError(f"not a torch checkpoint: {path}")


def _expected_files(root: Path, step: int, world_size: int) -> list[Path]:
    return [Path(root) / f"{kind}_step_{step:05d}.safetensors"
            for kind in ("lora_weights", "dual_branch_modules")] + [
                optimizer_path(root, step, rank) for rank in range(world_size)]


def validate_checkpoint(root: Path, step: int, world_size: int) -> dict:
    root = Path(root)
    rec = json.loads(marker_path(root, step).read_text())
    if (rec.get("format"), rec.get("step"), rec.get("world_size")) != (FORMAT, step, world_size):
        raise ValueError(f"incompatible Wan resume manifest for step {step}, world_size {world_size}")
    expected = {str(p.relative_to(root)) for p in _expected_files(root, step, world_size)}
    if set(rec["files"]) != expected:
        raise ValueError(f"incomplete Wan resume manifest at step {step}")
    for rel, size in rec["files"].items():
        _check_file(root / rel, size)
    return rec


def publish_checkpoint(root: Path, step: int, world_size: int) -> None:
    root = Path(root)
    for rank in range(world_size):
        path = optimizer_path(root, step, rank)
        rec = json.loads(path.with_suffix(".json").read_text())
        if (rec.get("step"), rec.get("world_size"), rec.get("rank")) != (step, world_size, rank):
            raise ValueError(f"optimizer receipt mismatch: {path}")
        _check_file(path, rec["size"])
    files = {}
    for path in _expected_files(root, step, world_size):
        size = path.stat().st_size
        _check_file(path, size)
        # Writers closed their handles before publication; flush weights too.
        with path.open("rb") as f:
            os.fsync(f.fileno())
        files[str(path.relative_to(root))] = size
    atomic_json(marker_path(root, step), dict(format=FORMAT, step=step, world_size=world_size, files=files))


def latest_step(root: Path, world_size: int) -> int:
    root = Path(root)
    candidates = sorted((int(p.parent.name.removeprefix("step_"))
                         for p in (root / "wan_resume").glob("step_*/complete.json")), reverse=True)
    for step in candidates:
        try:
            validate_checkpoint(root, step, world_size)
        except (ValueError, OSError, KeyError, zipfile.BadZipFile) as e:
            print(f"Ignoring invalid Wan checkpoint {step}: {e}", file=sys.stderr)
            continue
        return step
    # Never silently restart a run from zero when it already has saved weights/states.
    if candidates or list(root.glob("lora_weights_step_*.safetensors")) or list((root / "wan_resume").glob("step_*")):
        raise RuntimeError(f"No complete Wan resume in {root}; refusing a fresh start in an existing run")
    return 0


def prune_optimizer_states(root: Path, world_size: int, keep: int = 2) -> None:
    """Keep two complete resumes and the mandated phase boundary; retain every weight checkpoint."""
    root = Path(root)
    complete = []
    for path in (root / "wan_resume").glob("step_*/complete.json"):
        step = int(path.parent.name.removeprefix("step_"))
        try:
            validate_checkpoint(root, step, world_size)
        except (ValueError, OSError, KeyError, zipfile.BadZipFile):
            continue  # leave a corrupt checkpoint for diagnosis; do not fail a newly committed save
        complete.append(step)
    retain = set(sorted(complete, reverse=True)[:keep]) | {25000}
    for step in complete:
        if step not in retain:
            shutil.rmtree(step_dir(root, step))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="training output_dir/checkpoints")
    parser.add_argument("--world-size", type=int, default=8)
    args = parser.parse_args()
    print(latest_step(args.root, args.world_size))
