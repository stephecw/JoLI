"""Rank-sharded fp32 EMA of the TRAINABLE weights (evaluation shadow).

Distinct from ``selfflow.ema_update``: that one maintains a *teacher module* used INSIDE the
training loss. This one maintains a passive **shadow of the trainable params** (LoRA + the new
modules) that is never used in the forward — it is written to disk as a parallel checkpoint and
evaluated instead of the raw weights. It exists to replace an LR decay: with a constant LR the
last-iterate weights sit at the noise floor of SGD, and the EMA is what averages that noise out.

Three design points, all load-bearing:

1. **fp32, not bf16.** The update is ``shadow = d*shadow + (1-d)*p`` with ``1-d`` down to 1e-4,
   while bf16 has an 8-bit mantissa (eps 3.9e-3). In bf16 the increment is rounded away almost
   entirely: measured on random tensors, **72 % of the intended motion is lost at d=0.999 and
   98 % at d=0.9999**. fp32 (24-bit mantissa) is exact to ~1e-7. See ``_run_tests``.

2. **Sharded across ranks, bit-identically.** Under DDP and DeepSpeed ZeRO-1/2 the params stay
   REPLICATED and bit-identical on every rank after each optimizer step (ZeRO-1/2 all-gather the
   updated params; DDP all-reduces the grads and every rank runs the same elementwise update).
   So rank ``r`` can own a subset of the tensors and EMA only those: the result is *the same
   numbers*, at ``1/world_size`` of the VRAM (2.44 G params -> 9.8 GB replicated vs 1.2 GB
   sharded) and ``1/world_size`` of the HBM traffic. The premise is CHECKED at runtime
   (``verify_replicated``), once at build and once after the first EMA step — a silent rank
   divergence would otherwise corrupt the shadow with no visible symptom.
   Ownership is whole-tensor (never a sliced tensor), assigned by a deterministic greedy
   longest-processing-time pass -> the same layout on every rank and across restarts.

3. **Decay ramp.** ``d_k = min(decay, (1+k)/(10+k))`` with ``k`` the steps since the EMA started.
   Without it, an EMA at decay 0.9999 still carries ``0.9999^9000 = 41 %`` of its init at step
   10000, i.e. every intermediate EMA checkpoint would be junk; with it, the shadow is a genuine
   average over the last ~k/9 steps at *every* checkpoint.

Pure torch (no diffusers / no accelerate) so it imports anywhere and is CPU unit-testable:
``python -m src.weight_ema``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor

__all__ = ["ShardedWeightEMA", "assign_shards", "effective_decay"]

STATE_FORMAT = "sharded_weight_ema_v1"


def effective_decay(decay: float, k: int, ramp: bool) -> float:
    """Decay actually applied at step ``k`` after the EMA start (see module docstring)."""
    if not ramp:
        return decay
    return min(decay, (1.0 + k) / (10.0 + k))


def assign_shards(numels: dict[str, int], world_size: int) -> dict[str, int]:
    """Map each tensor name to the rank that owns its shadow. Deterministic, load-balanced.

    Greedy LPT: largest tensors first (ties broken by name so the order never depends on dict
    iteration), each assigned to the currently lightest rank. With ~2000 tensors the imbalance is
    well under 1 %.
    """
    if world_size <= 1:
        return dict.fromkeys(numels, 0)
    load = [0] * world_size
    owner: dict[str, int] = {}
    for name in sorted(numels, key=lambda n: (-numels[n], n)):
        r = min(range(world_size), key=lambda i: (load[i], i))
        owner[name] = r
        load[r] += numels[name]
    return owner


class ShardedWeightEMA:
    """fp32 EMA shadow of ``named_params``, optionally sharded over the ranks.

    ``named_params`` MUST be built AFTER ``accelerator.prepare`` (final device/dtype) and filtered
    to ``requires_grad`` params — the frozen backbone is thereby excluded by construction (it is
    also tied/shared between the branches, so shadowing it would be both pointless and wrong).
    """

    def __init__(
        self,
        named_params: list[tuple[str, Tensor]],
        *,
        decay: float,
        rank: int = 0,
        world_size: int = 1,
        shard: bool = True,
        ramp: bool = True,
        start_step: int = 0,
    ) -> None:
        if not named_params:
            raise ValueError("ShardedWeightEMA got an empty parameter list.")
        self.decay = float(decay)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.shard = bool(shard) and self.world_size > 1
        self.ramp = bool(ramp)
        self.start_step = int(start_step)

        self._params: dict[str, Tensor] = dict(named_params)
        if len(self._params) != len(named_params):
            raise ValueError("Duplicate parameter names in ShardedWeightEMA input.")
        self.names: list[str] = sorted(self._params)  # global, rank-independent order

        numels = {n: self._params[n].numel() for n in self.names}
        if self.shard:
            self.owner = assign_shards(numels, self.world_size)
        else:
            # Every rank owns everything; rank 0 is nominally the gather destination.
            self.owner = dict.fromkeys(self.names, 0)
        self.owned: list[str] = [
            n for n in self.names if (not self.shard) or self.owner[n] == self.rank
        ]
        self.shadow: dict[str, Tensor] = {
            n: self._params[n].detach().float().clone() for n in self.owned
        }
        self._verified = False
        # Largest tensor per dtype: the collectives below reuse ONE buffer of that size instead of
        # allocating a fresh temporary per tensor. Measured on the GPU smoke (2026-08-24), the
        # per-tensor version pushed max_memory_RESERVED to 33.7 GB for 25.5 GB actually allocated —
        # 1489 alloc/free of ~15 different sizes in a tight loop fragment the caching allocator, and
        # `reserved` is what OOMs. One buffer per dtype = one block size = no fragmentation.
        self._max_numel: dict[torch.dtype, int] = {}
        for p in self._params.values():
            self._max_numel[p.dtype] = max(self._max_numel.get(p.dtype, 0), p.numel())

    # ---------------------------------------------------------------- introspection
    @property
    def total_numel(self) -> int:
        return sum(p.numel() for p in self._params.values())

    @property
    def local_numel(self) -> int:
        return sum(self._params[n].numel() for n in self.owned)

    @property
    def local_bytes(self) -> int:
        return self.local_numel * 4  # fp32

    def params_by_name(self) -> dict[str, Tensor]:
        return self._params

    def summary(self) -> str:
        mode = f"sharded over {self.world_size} ranks" if self.shard else "replicated"
        return (
            f"weight EMA ({mode}): {len(self.names)} tensors / {self.total_numel:,} params; "
            f"this rank owns {len(self.owned)} / {self.local_numel:,} "
            f"({self.local_bytes / 1e9:.2f} GB fp32); decay {self.decay} "
            f"(ramp={'on' if self.ramp else 'off'}), starts at step {self.start_step}"
        )

    # ---------------------------------------------------------------- update
    def update(self, global_step: int) -> float:
        """One EMA step. Before ``start_step`` the shadow TRACKS the weights (no averaging of the
        warmup transient); from then on it is a proper EMA. Returns the decay applied."""
        if global_step < self.start_step:
            with torch.no_grad():
                for n in self.owned:
                    self.shadow[n].copy_(self._params[n].detach())
            return 0.0
        d = effective_decay(self.decay, global_step - self.start_step, self.ramp)
        with torch.no_grad():
            for n in self.owned:
                # in-place fp32 <- fp32*d + bf16*(1-d): no fp32 temp is materialised, the cast
                # happens inside the kernel.
                self.shadow[n].mul_(d).add_(self._params[n].detach(), alpha=1.0 - d)
        return d

    # ---------------------------------------------------------------- collectives
    def _dist_ready(self) -> bool:
        return self.world_size > 1 and dist.is_available() and dist.is_initialized()

    def _scratch(self, cache: dict, param: Tensor) -> Tensor:
        """A contiguous view, shaped like ``param``, into this dtype's single reusable buffer."""
        buf = cache.get(param.dtype)
        if buf is None:
            buf = torch.empty(self._max_numel[param.dtype], dtype=param.dtype, device=param.device)
            cache[param.dtype] = buf
        return buf[: param.numel()].view(param.shape)

    @staticmethod
    def _release(cache: dict) -> None:
        """Drop the collective buffers and hand their segments back to the driver: these passes run
        a handful of times per run, so keeping ~40 MB reserved for them until the next OOM is pure
        loss."""
        cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def verify_replicated(self) -> int:
        """Assert the sharding premise: params must be bit-identical on every rank.

        Broadcasts rank 0's params tensor by tensor and compares exactly. The per-rank mismatch
        counts are then SUMMED across ranks, so every rank returns the same number and a divergence
        makes the whole job fail identically (rank 0 compares against itself and would otherwise
        always report 0 — only the drifting rank sees its own drift). Returns the total number of
        mismatching (rank, tensor) pairs; 0 = premise holds. Collective: EVERY rank must call it.
        """
        if not self.shard or not self._dist_ready():
            self._verified = True
            return 0
        bad = 0
        cache: dict = {}
        with torch.no_grad():
            for n in self.names:
                p = self._params[n].detach()
                ref = self._scratch(cache, p)
                if self.rank == 0:
                    ref.copy_(p)      # rank 0 is the source: the buffer must carry ITS value
                dist.broadcast(ref, src=0)
                if not torch.equal(ref, p):
                    bad += 1
            total = torch.tensor([bad], dtype=torch.long, device=self._params[self.names[0]].device)
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        self._release(cache)
        self._verified = True
        return int(total.item())

    def gather_to_cpu(self, dst: int = 0) -> dict[str, Tensor] | None:
        """Collect the full shadow on rank ``dst`` as CPU tensors in each param's own dtype.

        Collective: EVERY rank must call it (tensors owned by ``dst`` — and every tensor when the
        shadow is replicated — need no communication, and all ranks skip them together, so the
        broadcast sequence stays identical on every rank). Traffic is the model dtype (bf16), i.e.
        half the fp32 shadow, and the temporary receive buffer is one tensor at a time.
        """
        out: dict[str, Tensor] | None = {} if self.rank == dst else None
        cache: dict = {}
        with torch.no_grad():
            for n in self.names:
                p = self._params[n]
                if not self.shard or self.owner[n] == dst:
                    if self.rank == dst:
                        # copy=True is load-bearing: `.to()`/`.cpu()` are NO-OPS when the tensor is
                        # already in the target dtype/device and would hand back the LIVE shadow,
                        # which the caller would then see mutate under it.
                        out[n] = self.shadow[n].to(dtype=p.dtype, device="cpu", copy=True)
                    continue
                if not self._dist_ready():
                    raise RuntimeError("Sharded EMA gather needs an initialised process group.")
                src = self.owner[n]
                buf = self._scratch(cache, p)
                if self.rank == src:
                    buf.copy_(self.shadow[n])   # fp32 shadow -> the param's dtype, in place
                dist.broadcast(buf, src=src)
                if self.rank == dst:
                    # copy=True, NOT `.cpu()`: on a CPU process group `.cpu()` returns the tensor
                    # ITSELF, so every entry of `out` would alias the one reusable buffer and end up
                    # holding the last tensor broadcast. (Caught by the 4-rank gloo gate; invisible
                    # on CUDA, where `.cpu()` genuinely copies.)
                    out[n] = buf.to("cpu", copy=True)
        self._release(cache)
        return out

    # ---------------------------------------------------------------- persistence
    def state_dict(self, global_step: int) -> dict:
        return {
            "format": STATE_FORMAT,
            "step": int(global_step),
            "world_size": self.world_size,
            "rank": self.rank,
            "shard": self.shard,
            "decay": self.decay,
            "ramp": self.ramp,
            "start_step": self.start_step,
            "names": list(self.owned),
            "shadow": {n: self.shadow[n].detach().cpu() for n in self.owned},
        }

    def load_state_dict(self, state: dict, *, expect_step: int | None = None) -> None:
        """Restore this rank's slice. Raises on ANY mismatch — the caller decides whether that is
        fatal (it is not: a cold shadow re-tracks the weights within a few hundred steps)."""
        if state.get("format") != STATE_FORMAT:
            raise ValueError(f"unexpected EMA state format {state.get('format')!r}")
        if state["world_size"] != self.world_size or state["rank"] != self.rank:
            raise ValueError(
                f"EMA shard was written by rank {state['rank']}/{state['world_size']}, "
                f"this is rank {self.rank}/{self.world_size}"
            )
        if bool(state["shard"]) != self.shard:
            raise ValueError(f"EMA shard flag changed (file {state['shard']}, config {self.shard})")
        if list(state["names"]) != list(self.owned):
            raise ValueError("EMA shard owns a different tensor set than the file")
        if expect_step is not None and int(state["step"]) != int(expect_step):
            raise ValueError(f"EMA state is at step {state['step']}, expected {expect_step}")
        with torch.no_grad():
            for n in self.owned:
                src = state["shadow"][n]
                if src.shape != self.shadow[n].shape:
                    raise ValueError(f"EMA shard shape mismatch on {n}")
                self.shadow[n].copy_(src.to(self.shadow[n].device, torch.float32))


# ============================================================================
# CPU self-tests
# ============================================================================

def _run_tests() -> None:  # noqa: C901
    torch.manual_seed(0)

    # --- the fp32-vs-bf16 premise ------------------------------------------------
    for dtype, decay, max_kept in ((torch.bfloat16, 0.999, 0.45), (torch.float32, 0.9999, 1.05)):
        s = torch.randn(4096, dtype=dtype)
        p = torch.randn(4096, dtype=dtype)
        s0 = s.clone().float()
        for _ in range(50):
            s.mul_(decay).add_(p.to(s.dtype), alpha=1 - decay)
        ideal = s0 * decay**50 + p.float() * (1 - decay**50)
        moved = (s.float() - s0).abs().mean().item()
        want = (ideal - s0).abs().mean().item()
        kept = moved / want
        assert kept <= max_kept, f"{dtype} d={decay}: kept {kept:.3f} of the intended motion"
        if dtype is torch.float32:
            assert kept >= 0.95, kept
    # bf16 really does eat the update -> the shadow MUST be fp32 (point 1 of the docstring).

    # --- in-place fp32 <- bf16 add keeps fp32 precision --------------------------
    sh = torch.zeros(3, dtype=torch.float32)
    pb = torch.ones(3, dtype=torch.bfloat16)
    sh.mul_(0.9999).add_(pb, alpha=1e-4)
    assert torch.allclose(sh, torch.full((3,), 1e-4)), sh

    # --- shard assignment: deterministic, complete, balanced ---------------------
    numels = {f"t{i}": (i % 7 + 1) * 1000 for i in range(200)}
    a = assign_shards(numels, 8)
    b = assign_shards(dict(reversed(list(numels.items()))), 8)
    assert a == b, "assignment must not depend on dict order"
    assert set(a) == set(numels)
    load = [0] * 8
    for n, r in a.items():
        load[r] += numels[n]
    assert max(load) - min(load) <= max(numels.values()), load
    assert assign_shards(numels, 1) == dict.fromkeys(numels, 0)

    # --- sharded == replicated, bit for bit --------------------------------------
    def make(seed: int) -> list[tuple[str, Tensor]]:
        g = torch.Generator().manual_seed(seed)
        return [(f"p{i}", torch.randn(16, 8, generator=g)) for i in range(11)]

    ref_params = make(1)
    ranks = [ShardedWeightEMA(make(1), decay=0.99, rank=r, world_size=4, shard=True) for r in range(4)]
    replicated = ShardedWeightEMA(ref_params, decay=0.99, rank=0, world_size=1, shard=False)
    assert sum(len(e.owned) for e in ranks) == len(ref_params), "ownership must partition exactly"
    for step in range(40):
        with torch.no_grad():
            # advance the shared weights, identically on every simulated rank
            for i, (name, p) in enumerate(ref_params):
                p.add_(torch.full_like(p, 0.01 * (i + 1)))
                for e in ranks:
                    e._params[name].copy_(p)
        replicated.update(step)
        for e in ranks:
            e.update(step)
    for name, _ in ref_params:
        owner = next(e for e in ranks if name in e.shadow)
        assert torch.equal(owner.shadow[name], replicated.shadow[name]), name

    # --- decay ramp ---------------------------------------------------------------
    assert effective_decay(0.9999, 0, True) == 0.1
    assert abs(effective_decay(0.9999, 29000, True) - 29001 / 29010) < 1e-12
    assert effective_decay(0.9999, 10**9, True) == 0.9999
    assert effective_decay(0.9999, 0, False) == 0.9999

    # --- start_step: tracks the weights, then averages -----------------------------
    ps = [("w", torch.zeros(4))]
    ema = ShardedWeightEMA(ps, decay=0.5, rank=0, world_size=1, shard=False, ramp=False, start_step=3)
    for step in range(3):
        ps[0][1].fill_(float(step))
        ema.update(step)
        assert torch.equal(ema.shadow["w"], torch.full((4,), float(step))), step
    ps[0][1].fill_(10.0)
    ema.update(3)
    assert torch.allclose(ema.shadow["w"], torch.full((4,), 6.0)), ema.shadow["w"]  # 0.5*2 + 0.5*10

    # --- gather (single process) + state round-trip --------------------------------
    got = ema.gather_to_cpu()
    assert set(got) == {"w"} and got["w"].dtype == torch.float32
    # the gathered tensors must be COPIES: `.to()`/`.cpu()` no-op when dtype+device already match,
    # which would alias the live shadow (or the one reusable collective buffer) and make the saved
    # checkpoint follow later updates.
    assert got["w"].data_ptr() != ema.shadow["w"].data_ptr(), "gather returned an alias"
    before = got["w"].clone()
    ema.update(99)
    assert torch.equal(got["w"], before), "the gathered copy moved when the shadow was updated"
    st = ema.state_dict(global_step=3)
    ema2 = ShardedWeightEMA([("w", torch.zeros(4))], decay=0.5, rank=0, world_size=1, shard=False,
                            ramp=False, start_step=3)
    ema2.load_state_dict(st, expect_step=3)
    assert torch.equal(ema2.shadow["w"], ema.shadow["w"])
    for bad, kw in (
        ({**st, "world_size": 8}, {}),
        ({**st, "names": ["zz"]}, {}),
        ({**st, "format": "nope"}, {}),
        (st, {"expect_step": 999}),
    ):
        try:
            ema2.load_state_dict(bad, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"load_state_dict should have rejected {kw or bad.get('format')}")

    print("weight_ema.py: all CPU self-tests passed ✓")


if __name__ == "__main__":
    _run_tests()
