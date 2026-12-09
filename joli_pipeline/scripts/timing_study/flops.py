"""Opt-in inference-only WM arithmetic count; multiply-add = two FLOPs.

Enable WM_FLOPS_DIR with the generation timing smoke. Outputs retain actual
CFG batch shapes: divide by cfg_copies for the single conditional forward.
Counts matmul/convolution/SDPA and xFormers attention, not elementwise ops.
"""
import os
from pathlib import Path
from .common import write_json


class ForwardCounted(Exception):
    """Successful early exit, after the FLOP receipt has been saved."""


def attach(model, name, frame_batch=1, stop_after=False):
    if pipeline_enabled():
        return
    directory = os.environ.get('WM_FLOPS_DIR')
    if not directory:
        return
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    original = model.forward
    seen = set()

    def shapes(value):
        if torch.is_tensor(value):
            return list(value.shape)
        if isinstance(value, dict):
            return {k: shapes(v) for k, v in value.items() if torch.is_tensor(v)}
        if isinstance(value, (tuple, list)):
            return [shapes(v) for v in value]
        return None

    def forward(*args, **kwargs):
        signature = repr((shapes(args), shapes(kwargs)))
        if signature in seen or torch.is_grad_enabled():
            return original(*args, **kwargs)
        seen.add(signature)
        extra = [0, 0]
        try:
            import xformers.ops as xo
        except ImportError:
            xo = None
        xf = xo.memory_efficient_attention if xo else None
        if xo:
            def attention(q, k, v, *a, **kw):
                # Native SVD uses BMHK; dense attention including masked entries.
                if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
                    raise RuntimeError('Unsupported xFormers layout for FLOPs')
                b, nq, d = q.shape[0], q.shape[1], q.shape[-1]
                heads = q.shape[2] if q.ndim == 4 else 1
                extra[0] += 2*b*heads*nq*k.shape[1]*(d+v.shape[-1])
                extra[1] += 1
                return xf(q, k, v, *a, **kw)
            xo.memory_efficient_attention = attention
        counter = FlopCounterMode(display=False)
        try:
            with counter:
                result = original(*args, **kwargs)
        finally:
            if xo:
                xo.memory_efficient_attention = xf
        ops = {str(k): int(v) for k, v in counter.get_flop_counts()['Global'].items()}
        if extra[1] and any('efficient_attention' in op or 'flash_attention' in op for op in ops):
            raise RuntimeError('Potential double counting of xFormers attention')
        tensors = [v for v in (*args, *kwargs.values()) if torch.is_tensor(v) and v.ndim >= 3]
        if not tensors:
            raise RuntimeError('Cannot establish effective diffusion batch')
        effective_batch = tensors[0].shape[0]
        if effective_batch % frame_batch:
            raise RuntimeError('Unexpected video batch layout')
        copies = effective_batch // frame_batch
        if copies not in (1, 2):
            raise RuntimeError(f'Unexpected CFG batch: {copies}')
        total = counter.get_total_flops() + extra[0]
        write_json(Path(directory)/f'{name}_{len(seen):02d}.json', dict(
            scope='WM forward only; no encoders, decoders, sampler or backward',
            convention='2 FLOPs per multiply-add; matmul/conv/attention only; elementwise excluded',
            args=shapes(args), kwargs=shapes(kwargs), cfg_copies=copies,
            actual_call_flops=total, single_sample_forward_flops=total//copies,
            single_sample_forward_tflops=total/copies/1e12,
            aten_operations=ops, xformers_attention_flops=extra[0],
            xformers_attention_calls=extra[1], torch=torch.__version__))
        if stop_after:
            raise ForwardCounted(name)
        return result
    model.forward = forward


def pipeline_enabled():
    return bool(os.environ.get('PIPELINE_FLOPS_DIR'))


def count_pipeline(fn, name):
    """Count one uncached generation, preserving CFG batches and every sampler call.

    Same arithmetic convention as the forward receipts: dense matmul/conv/attention,
    two FLOPs per MAC. File I/O, weight loading and elementwise ops are excluded.
    A failed generation never produces a receipt. No extrapolation across steps.
    """
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    directory = Path(os.environ['PIPELINE_FLOPS_DIR'])
    destination = directory / f'{name}.json'
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite FLOP receipt: {destination}')
    try:
        import xformers.ops as xo
    except ImportError:
        xo = None
    xf = xo.memory_efficient_attention if xo else None
    extra = [0, 0]
    if xo:
        def attention(q, k, v, *args, **kwargs):
            if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
                raise RuntimeError('Unsupported xFormers layout for FLOPs')
            b, nq, dim = q.shape[0], q.shape[1], q.shape[-1]
            heads = q.shape[2] if q.ndim == 4 else 1
            dense = 2*b*heads*nq*k.shape[1]*(dim+v.shape[-1])
            before = counter.get_total_flops()
            result = xf(q, k, v, *args, **kwargs)
            observed = counter.get_total_flops() - before
            if observed > dense:
                raise RuntimeError('xFormers arithmetic exceeds dense attention estimate')
            extra[0] += dense - observed
            extra[1] += 1
            return result
        xo.memory_efficient_attention = attention
    counter = FlopCounterMode(display=False)
    try:
        with torch.no_grad(), counter:
            value = fn()
    finally:
        if xo:
            xo.memory_efficient_attention = xf
    ops = {str(k): int(v) for k, v in counter.get_flop_counts()['Global'].items()}
    total = counter.get_total_flops() + extra[0]
    receipt = dict(
        scope='One complete uncached generation: encoders, all diffusion calls including CFG, RGB decoders; MAD stages summed separately',
        convention='2 FLOPs per multiply-add; matmul/conv/dense attention; elementwise, file I/O and weight loading excluded',
        total_flops=total, total_tflops=total/1e12,
        aten_operations=ops, xformers_attention_flops=extra[0],
        xformers_attention_calls=extra[1], torch=torch.__version__)
    write_json(destination, receipt)
    return value, receipt
