"""umT5-xxl caption embeddings for the Wan dual-branch run (Wan counterpart of ``conditions/``).

Same captions as the LTX run (``caption`` of ``<split>/dataset.json``, stems from ``media_path``),
encoded with Wan2.1's own text encoder: the official umT5-xxl code (``src/wan_t5``, copied from Wan2.1
via memWM) and the official ``models_t5_umt5-xxl-enc-bf16.pth`` + ``google/umt5-xxl`` tokenizer of the
release. Wan's convention is reproduced exactly: tokenise to 512 with padding, encode, keep the
``seq_len`` real tokens and ZERO the rest (``WanModel`` pads the trimmed context with zeros and its
cross-attention attends to all 512 positions, without a mask).

Per clip ``.precomputed/conditions_umt5/<stem>.pt`` = ``{prompt_embeds (512, 4096) bf16,
prompt_attention_mask (512,) bool, seq_len}`` (~4 MB). ``--special`` also writes
``.precomputed/conditions_umt5_special/{negative,empty}.pt`` (the default negative prompt of the
cfg_cadrop recipe, and ""), read by the Wan generation.

The weights are memory-mapped and assigned into a ``meta``-built encoder, so loading costs ~0 RAM
(the stock ``T5EncoderModel`` builds the 5.7 B model in fp32 first: ~35 GB, see memWM notes).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.wan_t5.t5 import T5Encoder  # noqa: E402
from src.wan_t5.tokenizers import HuggingfaceTokenizer  # noqa: E402
from src.wan_utils import wan_ckpt_dir  # noqa: E402

NUSCENES_CLIPS = Path("data/nuscenes_clips")
TEXT_LEN = 512
DEFAULT_NEGATIVE = "worst quality, inconsistent motion, blurry, jittery, distorted"  # LTX-run default
UMT5_XXL = dict(vocab=256384, dim=4096, dim_attn=4096, dim_ffn=10240, num_heads=64, num_layers=24,
                num_buckets=32, shared_pos=False, dropout=0.1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--clips_root", default=str(NUSCENES_CLIPS))
    p.add_argument("--out_subdir", default="conditions_umt5")
    p.add_argument("--wan_ckpt", default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--special", action="store_true", help="also encode the negative and empty prompts")
    p.add_argument("--special_only", action="store_true", help="encode ONLY the negative and empty prompts")
    p.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE)
    return p.parse_args()


class UMT5:
    """Wan2.1's umT5-xxl encoder (official code), weights mmapped + assigned (bf16)."""

    def __init__(self, ckpt: Path, device):
        with torch.device("meta"):
            model = T5Encoder(**UMT5_XXL)
        path = ckpt / "models_t5_umt5-xxl-enc-bf16.pth"
        try:
            sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        except RuntimeError as e:  # e.g. "unable to mmap ... Cannot allocate memory" under a strict overcommit
            print(f"[umt5] mmap refused ({str(e)[:80]}...); plain load (~11 GB RAM, bf16)", flush=True)
            sd = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True, assign=True)
        assert not any(t.is_meta for t in list(model.parameters()) + list(model.buffers())), "meta tensor left"
        self.model = model.eval().requires_grad_(False).to(device)
        self.tokenizer = HuggingfaceTokenizer(name=str(ckpt / "google" / "umt5-xxl"), seq_len=TEXT_LEN,
                                              clean="whitespace")
        self.device = device

    @torch.inference_mode()
    def __call__(self, texts: list[str]):
        ids, mask = self.tokenizer(texts, return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(self.device), mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        ctx = self.model(ids, mask)                                  # (B, 512, 4096)
        keep = torch.arange(TEXT_LEN, device=ctx.device)[None] < seq_lens[:, None]
        ctx = torch.where(keep[..., None], ctx, torch.zeros_like(ctx))  # Wan: trim, then zero-pad
        return ctx.to(torch.bfloat16).cpu(), keep.cpu(), seq_lens.cpu()


def _save(path: Path, emb, mask, seq_len, extra=None):
    # clone: emb/mask are views into the (B, 512, 4096) batch, and torch.save writes a view's WHOLE storage
    # (134 MB per caption at batch 32 instead of 4 MB, 2026-10-06)
    rec = {"prompt_embeds": emb.clone(), "prompt_attention_mask": mask.clone(), "seq_len": int(seq_len),
           "encoder": "umt5-xxl (Wan2.1 official)"}
    rec.update(extra or {})
    tmp = path.with_suffix(".pt.tmp")
    torch.save(rec, tmp)
    tmp.replace(path)


def main():
    args = parse_args()
    ckpt = wan_ckpt_dir(args.wan_ckpt)
    split_dir = Path(args.clips_root) / args.split
    out_dir = split_dir / ".precomputed" / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = json.loads((split_dir / "dataset.json").read_text())
    items = [(str(Path(r["media_path"]).with_suffix("")), r["caption"]) for r in rows
             if not Path(r["media_path"]).stem.endswith("_fliph")]
    items = items[args.shard_id::args.num_shards]
    if args.limit:
        items = items[: args.limit]
    if args.skip_existing:
        items = [(s, c) for s, c in items if not (out_dir / f"{s}.pt").exists()]

    t0 = time.time()
    enc = UMT5(ckpt, dev)
    print(f"[umt5] encoder ready on {dev} in {time.time() - t0:.0f} s; {len(items)} captions -> {out_dir}", flush=True)

    if args.special or args.special_only:
        sp = split_dir / ".precomputed" / f"{args.out_subdir}_special"
        sp.mkdir(parents=True, exist_ok=True)
        for name, text in (("negative", args.negative_prompt), ("empty", "")):
            e, m, n = enc([text])
            _save(sp / f"{name}.pt", e[0], m[0], n[0], {"prompt": text})
            print(f"[umt5] special '{name}' ({int(n[0])} tokens) -> {sp / f'{name}.pt'}", flush=True)
        if args.special_only:
            return

    t0, n_trunc = time.time(), 0
    for i in range(0, len(items), args.batch_size):
        chunk = items[i: i + args.batch_size]
        e, m, n = enc([c for _, c in chunk])
        for j, (stem, _) in enumerate(chunk):
            out = out_dir / f"{stem}.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            _save(out, e[j], m[j], n[j])
            n_trunc += int(n[j]) >= TEXT_LEN
        if (i // args.batch_size) % 25 == 0 or i + args.batch_size >= len(items):
            done = min(i + args.batch_size, len(items))
            print(f"[umt5] {done}/{len(items)} {(time.time() - t0) / max(done, 1):.2f} s/caption, "
                  f"{n_trunc} truncated at {TEXT_LEN}", flush=True)
    print("[umt5] done", flush=True)


if __name__ == "__main__":
    main()
