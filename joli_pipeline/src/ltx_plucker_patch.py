"""Shared SwiGLU projection and per-block AdaLN for JoLI trajectory conditioning."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedPluckerSwiGLU(nn.Module):
    """Token-wise SwiGLU shared across all transformer blocks.

    Applied once at the transformer level on the per-token Plücker context:
    ``(B, N, plucker_dim) -> (B, N, shared_dim)``. Each block then projects
    this compact representation into AdaLN modulation space via its own
    ``PluckerAdaProj``.

    No zero-init: the zero residual on AdaLN at step 0 is handled by the
    downstream ``PluckerAdaProj.linear`` zero-init (see below). Without bias,
    SwiGLU(0)=0, so dropping ``plucker_context`` for CFG still propagates a
    zero contribution end-to-end.
    """

    def __init__(self, plucker_dim: int, hidden_dim: int, shared_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(plucker_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(plucker_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, shared_dim, bias=False)

    def forward(self, plucker_ctx: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(plucker_ctx)) * self.w_up(plucker_ctx))


class PluckerAdaProj(nn.Module):
    """Per-block linear that lifts the shared Plücker representation into AdaLN
    modulation space (``6 * transformer_dim``). Zero-initialised so AdaLN starts
    unchanged.

    Inner attribute is named ``linear`` (not ``proj``) so the LoRA suffix matcher
    on ``target_modules=["proj", ...]`` does not wrap this Linear with adapters.
    """

    def __init__(self, shared_dim: int, transformer_dim: int):
        super().__init__()
        self.transformer_dim = transformer_dim
        self.linear = nn.Linear(shared_dim, 6 * transformer_dim, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, shared_plucker: torch.Tensor) -> torch.Tensor:
        return self.linear(shared_plucker)
