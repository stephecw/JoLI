"""CUDA timing, paired repetitions and initial-condition replay."""
from __future__ import annotations
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import statistics
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def stats(values):
    if not values or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError('Expected nonempty finite, nonnegative timings')
    ordered = sorted(values)
    return dict(mean=statistics.mean(values), std=statistics.pstdev(values),
                median=statistics.median(values), p95=ordered[math.ceil(.95 * len(values))-1],
                count=len(values), samples=list(values))


def gpu_info(require_a100=True):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA GPU is required')
    prop = torch.cuda.get_device_properties(0)
    gib = prop.total_memory / 1024**3
    if require_a100 and ('A100' not in prop.name or not 38 <= gib <= 42):
        raise RuntimeError(f'Expected A100 40 GB, got {prop.name}, {gib:.2f} GiB')
    return dict(gpu=prop.name, total_gib=gib, torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), hostname=os.uname().nodename,
                allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))


def measure(fn):
    import torch
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.reset_peak_memory_stats()
    wall = time.perf_counter()
    start.record()
    value = fn()
    end.record()
    torch.cuda.synchronize()
    row = dict(wall_s=time.perf_counter()-wall, cuda_s=start.elapsed_time(end)/1000,
               allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
               reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
    return value, row


def summarize(rows):
    return {k: stats([r[k] for r in rows]) for k in rows[0]}


def repeat(fn, warmup, reps, setup=lambda: None, consume=lambda value: None):
    rows = []
    for i in range(warmup + reps):
        setup()
        value, row = measure(fn)
        consume(value)
        del value
        if i >= warmup:
            rows.append(row)
    return summarize(rows)


def clone_tree(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        # Preserve Diffusers BaseOutput attribute access (e.g. .latent_dist).
        result = copy.copy(value)
        for k, v in value.items():
            result[k] = clone_tree(v)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(clone_tree(v) for v in value)
    return copy.deepcopy(value)


class ConditionReplay:
    """Memoize selected INITIAL encodings, preserving the global RNG consumed by them.

    Each run resets call counters. Predicates exclude autoregressive encodings and MAD's
    generated pose video. Cache lives on the same device, and is populated outside timing.
    Generator-based VAE sampling stays outside the cached encode() call and remains live.
    """
    def __init__(self):
        self.mode = 'off'
        self.calls = {}
        self.cache = {}
        self.originals = []

    def reset(self, mode):
        self.mode = mode
        self.calls = {}

    def wrap(self, obj, attr, tag, predicate=lambda index, args, kwargs: True):
        original = getattr(obj, attr)
        self.originals.append((obj, attr, original))

        def wrapped(*args, **kwargs):
            import torch
            index = self.calls.get(tag, 0)
            self.calls[tag] = index + 1
            key = (tag, index)
            if self.mode == 'off' or not predicate(index, args, kwargs):
                return original(*args, **kwargs)
            if self.mode == 'record':
                out = original(*args, **kwargs)
                self.cache[key] = (clone_tree(out), torch.get_rng_state(), torch.cuda.get_rng_state())
                return out
            if key not in self.cache:
                raise RuntimeError(f'Unrecorded encoding {key}')
            out, cpu_rng, cuda_rng = self.cache[key]
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
            return clone_tree(out)
        setattr(obj, attr, wrapped)

    def restore(self):
        for obj, attr, original in reversed(self.originals):
            setattr(obj, attr, original)
        self.originals.clear()
        self.cache.clear()


@contextlib.contextmanager
def temporary_attr(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)
