"""Checkpoint-identity helpers shared by the VAE fine-tunes (train_lidar_vae, train_depth_vae).

Both trainers split a resume across two flags: ``--resume`` restores the AdamW state + step
counter from ``train_state.pt``, while the WEIGHTS come from ``--model_id``. Forget to move
``--model_id`` to the checkpoint and the run silently restarts from the pretrained VAE with a
warm optimizer — no error, no crash, just a wasted run. ``vae_weights_fingerprint`` is written
into ``train_state.pt`` at save time so the resume path can refuse that combination.
"""

from __future__ import annotations

import hashlib

import torch


def vae_weights_fingerprint(vae) -> str:
    """Stable 128-bit hex digest of ``vae``'s weights.

    Same weights -> same string, on any machine: the digest is taken over the raw little-endian
    bytes of every tensor in ``state_dict()``, in sorted key order, each prefixed by its name,
    shape and dtype. No floating-point reduction is involved, so this cannot drift between GPU
    models or reduction orders the way a checksum built from ``.sum()`` would.

    ``torch.compile`` is handled: it replaces ``vae.encoder``/``vae.decoder`` with an
    ``OptimizedModule`` whose state-dict keys gain an ``_orig_mod.`` infix. The originals are
    swapped back for the walk (params are shared, so nothing is copied) and restored after, which
    matches what ``save_ckpt`` does — a fingerprint therefore compares equal whether or not the
    run that produced it used ``--compile``.
    """
    swapped = {}
    for attr in ("encoder", "decoder"):
        mod = getattr(vae, attr, None)
        if mod is not None and hasattr(mod, "_orig_mod"):
            swapped[attr] = mod
            setattr(vae, attr, mod._orig_mod)
    try:
        h = hashlib.blake2b(digest_size=16)
        for name, t in sorted(vae.state_dict().items()):
            t = t.detach().to("cpu").contiguous()
            h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
            # .view(torch.uint8) rather than .numpy(): dtype-agnostic (bf16 has no numpy dtype)
            # and copy-free. Needs a flat contiguous tensor, hence the reshape(-1) above/here.
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    finally:
        for attr, mod in swapped.items():
            setattr(vae, attr, mod)
    return h.hexdigest()


def check_resume_weights(state: dict, vae, resume_dir, model_id: str) -> None:
    """Assert the VAE loaded from ``--model_id`` is the one ``--resume``'s optimizer belongs to.

    ``state`` is the loaded ``train_state.pt``. Checkpoints written before the fingerprint existed
    have no key to compare — those warn loudly rather than fail, so old runs stay resumable.
    """
    saved = state.get("vae_fingerprint")
    if saved is None:
        print(f"[resume] WARNING: {resume_dir}/train_state.pt predates the weight fingerprint — "
              f"cannot verify that --model_id {model_id} holds this checkpoint's weights. "
              f"Check it by hand: resuming from the PRETRAINED VAE with a warm optimizer is "
              f"silent and wastes the whole run.", flush=True)
        return
    current = vae_weights_fingerprint(vae)
    assert current == saved, (
        f"--resume {resume_dir} carries an optimizer for VAE weights {saved}, but --model_id "
        f"{model_id} loaded weights {current}. The optimizer state and the weights are from "
        f"different models — training would restart from the pretrained VAE with a warm AdamW. "
        f"Pass --model_id {resume_dir}/vae (the checkpoint's own weights)."
    )
