"""FUSED PhysicalAI LiDAR: draco -> range image IN MEMORY -> VAE-v2 -> latent. ONE GPU job.

Replaces the two-pass NCore flow (extract_physicalai_lidar.py writing native range images,
then precompute_lidar_range_latents.py encoding them) which does NOT scale here: a native
(57,3,128,1024) fp16 range image is **42.8 MB**, and at our ~585k windows that disposable
intermediate would be **~24.5 TB** (NCore only has 7.6k windows = 319 GB). The latent we
actually keep is **0.5 MB** -> ~300 GB total, 85x less. So we never write the range image.

Per clip (CPU DataLoader workers): read the draco spins from the chunk zip, project each
needed spin to a (3,128,1024) range image (ri_cache dedups spins shared by overlapping
windows), stack the 57 frames per KEPT window. Main process (GPU): upsample 128->256 and
VAE-v2 encode -> lidar_range_latents_vae_v2/<stem>.pt + the lidar JSON entry.

Only OUR windows are built (--classes_json = physicalai_balanced_classes.json, the 900k kept
stems); clips route to their tree automatically (uuid in balanced_split -> _balanced).
Idempotent: windows whose latent .pt already exists are not re-decoded.

The encode path (VAE load + circular patch + normalize/pack/save) is imported verbatim from
precompute_lidar_range_latents.py so latents are bit-identical to the NCore/nuScenes ones
((2048,128) = 8x8x32 grid).

Runs in the LTX **trainer** venv (torch+diffusers AND DracoPy+pyarrow installed via uv).
The camera/FTheta path (ncore SDK) is NOT needed — physicalai_io soft-imports it.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from src.physicalai_io import FRONT_WIDE, LIDAR_TOP, PhysicalAIClip  # noqa: E402
from src.range_image import RangeImageConfig, save_ring_lut, sweep_to_range_tensor, upsample_range_image  # noqa: E402

# NB: the certified encode/save path (precompute_lidar_range_latents, which imports diffusers) is
# imported LAZILY inside main() so --manifest_only works in a venv without diffusers/GPU.

PAI_RING_LUT = REPO_ROOT / "src" / "physicalai_lidar_ring_lut.npz"
H_NATIVE, W = 128, 1024
STEM_RX = re.compile(r"physicalai-pai_(.+)_clip(\d+)$")


def resample_indices(ts_us: np.ndarray, fps: float) -> np.ndarray:
    t0, t1 = float(ts_us[0]), float(ts_us[-1])
    ticks = np.arange(t0, t1 + 1e-3, 1e6 / fps)
    pos = np.clip(np.searchsorted(ts_us, ticks), 1, len(ts_us) - 1)
    take_left = (ticks - ts_us[pos - 1]) <= (ts_us[pos] - ticks)
    return np.where(take_left, pos - 1, pos).astype(np.int64)


def windows(seq: np.ndarray, clip_frames: int, step: int) -> list[np.ndarray]:
    out, start = [], 0
    while start + clip_frames <= len(seq):
        out.append(seq[start:start + clip_frames]); start += step
    return out


def nearest_indices(query_ts: np.ndarray, ref_ts: np.ndarray) -> np.ndarray:
    pos = np.clip(np.searchsorted(ref_ts, query_ts), 1, len(ref_ts) - 1)
    take_left = (query_ts - ref_ts[pos - 1]) <= (ref_ts[pos] - query_ts)
    return np.where(take_left, pos - 1, pos).astype(np.int64)


def _identity_collate(batch):
    """batch_size=1 + variable-length per-clip payloads -> hand the item through as-is
    (a module-level fn, not a lambda, so DataLoader workers can pickle it)."""
    return batch[0]


def present_chunks(lidar_dir: Path) -> set:
    out = set()
    for f in lidar_dir.glob(f"{LIDAR_TOP}.chunk_*.zip"):
        m = re.search(r"chunk_(\d+)\.zip$", f.name)
        if m:
            out.add(int(m.group(1)))
    return out


class FusedLidarClipDataset(Dataset):
    """One item = one clip: its kept windows' range-image seqs (only those still needing a
    latent) + the JSON entries for ALL its kept windows. Heavy CPU work happens in workers."""

    def __init__(self, todo, keep, u2chunk, bal, cfg):
        self.todo, self.keep, self.u2chunk, self.bal, self.cfg = todo, keep, u2chunk, bal, cfg

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, i):
        uuid = self.todo[i]
        cfg = self.cfg
        tree = "balanced" if uuid in self.bal else "original"
        out_lat = (cfg["out_b"] if tree == "balanced" else cfg["out_o"]) / "train" / ".precomputed" / cfg["out_subdir"]
        kept = sorted(self.keep[uuid])
        scene = f"physicalai-pai_{uuid}"
        # manifest_only: always emit entries (poses/timestamps) for ALL kept windows, no VAE encode.
        # (the normal skip-when-done shortcut returns EMPTY entries -> fragmented multi-run manifests.)
        need = [] if cfg.get("manifest_only") else [
            ci for ci in kept
            if cfg["overwrite"] or not (out_lat / f"{scene}_clip{ci:03d}.pt").exists()]
        if not need and not cfg.get("manifest_only"):
            return (uuid, tree, [], [], "done")     # nothing to do: no zip read, no decode
        try:
            clip = PhysicalAIClip(uuid, cfg["data_root"], camera_id=cfg["camera"],
                                  lidar_id=cfg["lidar"], chunk=self.u2chunk[uuid])
            rgb_ts = clip.timestamps_us()
            lidar_ts = clip.lidar_timestamps_us()      # reads the chunk zip
            row_of_ring, _ = clip.lidar_ring_lut()
            T_ego_lidar = clip.T_ego_lidar()
        except Exception as e:  # noqa: BLE001
            return (uuid, tree, [], [], "no_lidar" if "chunk zip absent" in repr(e) else f"fail:{repr(e)[:120]}")

        wins = windows(resample_indices(rgb_ts, cfg["fps"]), cfg["clip_frames"], cfg["step"])
        ri_cache: dict = {}

        def native_ri(li: int):
            t = ri_cache.get(li)
            if t is None:
                t = sweep_to_range_tensor(clip.lidar_points(li), row_of_ring, cfg["ricfg"], upsample=False)
                ri_cache[li] = t
            return t

        seqs, entries = [], []
        for ci, win in enumerate(wins):
            if ci not in self.keep[uuid]:
                continue
            rgb_win_ts = rgb_ts[win]
            li = nearest_indices(rgb_win_ts, lidar_ts)
            T_w0_inv = np.linalg.inv(clip.T_world_rig(np.array([win[0]]))[0])
            T_ego0_ego = T_w0_inv @ clip.T_world_rig_at_lidar(li)
            entries.append({
                "scene_name": scene, "clip_idx": ci, "num_frames": int(len(win)),
                "lidar_timestamps": lidar_ts[li].astype(np.int64).tolist(),
                "dt_us": (rgb_win_ts - lidar_ts[li]).astype(np.int64).tolist(),
                "T_ego_lidar": T_ego_lidar.tolist(),
                "T_ego0_ego": [T.astype(np.float64).tolist() for T in T_ego0_ego],
                "dataset": "physicalai",
            })
            if ci in need:   # build the (57,3,128,1024) seq ONLY when its latent is missing
                seqs.append((ci, torch.stack([native_ri(int(k)) for k in li], 0).half()))
        return (uuid, tree, seqs, entries, "ok")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--classes_json", type=Path, required=True)
    p.add_argument("--split_json", type=Path, required=True)
    p.add_argument("--balanced_split_json", type=Path, required=True)
    p.add_argument("--out_root_original", type=Path, required=True)
    p.add_argument("--out_root_balanced", type=Path, required=True)
    p.add_argument("--vae_dir", type=Path, default=None, help="fine-tuned LiDAR VAE dir (required unless --manifest_only).")
    p.add_argument("--camera", type=str, default=FRONT_WIDE)
    p.add_argument("--lidar", type=str, default=LIDAR_TOP)
    p.add_argument("--clip_duration", type=float, default=4.75)
    p.add_argument("--overlap", type=float, default=3.0)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--lidar_scale", type=float, default=1.0)
    p.add_argument("--vae_dtype", type=str, default="bfloat16")
    p.add_argument("--save_dtype", type=str, default="bfloat16",
                   help="MUST match the NCore/nuScenes lidar latents (bfloat16) — they feed the "
                        "same dual-branch model.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--workers", type=int, default=16, help="CPU DataLoader workers (draco decode).")
    p.add_argument("--enc_batch", type=int, default=2, help="windows per VAE encode batch.")
    p.add_argument("--chunks", type=str, default=None)
    p.add_argument("--shard", type=str, default=None)
    p.add_argument("--json_suffix", type=str, default="")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_clips", type=int, default=None)
    p.add_argument("--out_subdir", type=str, default="lidar_range_latents_vae_v2",
                   help="output .precomputed subdir for the latents (use a distinct name per VAE, e.g. "
                        "lidar_range_latents_vae_v2_ncore_s3, so a 2nd VAE's latents don't clobber the 1st).")
    p.add_argument("--manifest_only", action="store_true",
                   help="Regenerate ONLY the lidar JSON manifest (poses/timestamps) for all windows — "
                        "no VAE, no GPU, no draco decode. Use to rebuild a complete manifest after the "
                        "latents were made across fragmented runs (skip-when-done left it incomplete).")
    args = p.parse_args()
    assert args.manifest_only or args.vae_dir is not None, "--vae_dir required unless --manifest_only"

    keep = defaultdict(set)
    for s in json.load(open(args.classes_json))["by_split"]["train"]:
        m = STEM_RX.match(s)
        if m:
            keep[m.group(1)].add(int(m.group(2)))
    u2chunk, bal = {}, set()
    for _, v in json.load(open(args.balanced_split_json))["by_clip"].items():
        u2chunk[v["uuid"]] = v["chunk"]; bal.add(v["uuid"])
    for _, v in json.load(open(args.split_json))["by_clip"].items():
        u2chunk.setdefault(v["uuid"], v["chunk"])

    have = present_chunks(args.data_root / "lidar" / args.lidar)
    pilot = set(int(c) for c in args.chunks.split(",")) if args.chunks else None
    todo = [u for u in sorted(keep)
            if u2chunk.get(u) in have and (pilot is None or u2chunk[u] in pilot)]
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        todo = [u for k, u in enumerate(todo) if k % sn == si]
    if args.max_clips:
        todo = todo[: args.max_clips]
    print(f"[*] kept clips {len(keep)} | clips to process {len(todo)} | workers={args.workers}", flush=True)

    cfg = {
        "data_root": args.data_root, "camera": args.camera, "lidar": args.lidar, "fps": args.fps,
        "clip_frames": int(args.clip_duration * args.fps),
        "step": int((args.clip_duration - args.overlap) * args.fps),
        "out_o": args.out_root_original, "out_b": args.out_root_balanced,
        "overwrite": args.overwrite, "ricfg": RangeImageConfig(H_native=H_NATIVE, H_up=256, W=W),
        "manifest_only": args.manifest_only, "out_subdir": args.out_subdir,
    }
    for tree_root in (args.out_root_original, args.out_root_balanced):
        (tree_root / "train" / ".precomputed" / args.out_subdir).mkdir(parents=True, exist_ok=True)

    # freeze the ring LUT once (downstream ray_geom(lidar)/rabeam need the elevations)
    if not PAI_RING_LUT.exists():
        for u in todo:
            try:
                ror, eor = PhysicalAIClip(u, args.data_root, camera_id=args.camera,
                                          lidar_id=args.lidar, chunk=u2chunk[u]).lidar_ring_lut()
                save_ring_lut(ror, eor, PAI_RING_LUT)
                print(f"[*] froze ring LUT ({len(eor)} rows) -> {PAI_RING_LUT}", flush=True)
                break
            except Exception:  # noqa: BLE001
                continue

    # ---- VAE (same load + circular patch as precompute_lidar_range_latents) ----
    vae = None
    if not args.manifest_only:
        import precompute_lidar_range_latents as prl  # noqa: PLC0415  (imports diffusers)
        from diffusers import AutoencoderKLLTXVideo  # noqa: PLC0415
        vae_dtype = getattr(torch, args.vae_dtype)
        print(f"Loading fine-tuned LiDAR VAE from {args.vae_dir} in {args.vae_dtype}...", flush=True)
        vae = AutoencoderKLLTXVideo.from_pretrained(str(args.vae_dir), torch_dtype=vae_dtype).to(args.device).eval()
        from src.ltx_circular_conv import maybe_patch_vae_circular_from_marker  # noqa: PLC0415
        maybe_patch_vae_circular_from_marker(vae, args.vae_dir)
        assert int(vae.latents_mean.numel()) == 128, f"unexpected VAE latent channels {int(vae.latents_mean.numel())}"
        print("VAE OK (latent C=128).", flush=True)
    else:
        print("MANIFEST_ONLY: no VAE, no encode — regenerating the full lidar JSON manifest.", flush=True)

    out_dtype = getattr(torch, args.save_dtype)
    torch.set_num_threads(1)   # workers do the CPU work; keep the main thread from oversubscribing
    ds = FusedLidarClipDataset(todo, keep, u2chunk, bal, cfg)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers,
                    collate_fn=_identity_collate, prefetch_factor=2 if args.workers > 0 else None)

    entries = {"original": [], "balanced": []}
    stats = {"clips": 0, "encoded": 0, "skipped_done": 0, "no_lidar": 0, "failed": 0}

    for uuid, tree, seqs, ents, status in tqdm(dl, total=len(todo), desc="PhysicalAI LiDAR fused"):
        if status == "done":
            stats["skipped_done"] += 1; continue
        if status == "no_lidar":
            stats["no_lidar"] += 1; continue
        if status.startswith("fail"):
            stats["failed"] += 1
            if stats["failed"] <= 10:
                print(f"[warn] {uuid}: {status}", flush=True)
            continue
        stats["clips"] += 1
        entries[tree].extend(ents)
        out_lat = (args.out_root_balanced if tree == "balanced" else args.out_root_original) / "train" / ".precomputed" / args.out_subdir
        for i in range(0, len(seqs), args.enc_batch):
            batch = seqs[i: i + args.enc_batch]
            native = torch.stack([s for _, s in batch], 0).float()          # (B,57,3,128,1024)
            up = torch.stack([upsample_range_image(n, cfg["ricfg"]) for n in native], 0)  # (B,57,3,256,1024)
            packed, t_lat, h_lat, w_lat = prl.encode_batch_to_latent(vae, up, out_dtype, args.lidar_scale)
            for (ci, _), pk in zip(batch, packed):
                stem = f"physicalai-pai_{uuid}_clip{ci:03d}"
                # .clone(): packed[i] is a VIEW into the (B,·,·) batch tensor and torch.save
                # persists the whole underlying storage -> each .pt would be enc_batch x too big
                # (mirrors precompute_lidar_range_latents.process_split).
                prl._save_one(out_lat / f"{stem}.pt", pk.clone(), t_lat, h_lat, w_lat,
                              float(args.fps), args.lidar_scale)
                stats["encoded"] += 1

    for tree, root in (("original", args.out_root_original), ("balanced", args.out_root_balanced)):
        sp = root / "train"; sp.mkdir(parents=True, exist_ok=True)
        name = f"physicalai_clips{'_balanced' if tree == 'balanced' else ''}_train_lidar{args.json_suffix}.json"
        with open(sp / name, "w") as f:
            json.dump(entries[tree], f)
        print(f"  {tree}: {len(entries[tree])} lidar entries -> {sp / name}")
    print(f"\n=== PhysicalAI LiDAR FUSED === {stats}")


if __name__ == "__main__":
    main()
