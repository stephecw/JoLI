"""Assemble the NCore + PhysicalAI training mix for the dedicated LiDAR VAE.

``RangeImageVaeDataset`` reads ONE lidar JSON and derives the range-image dir from it
(``train_lidar_json.parent / ".precomputed" / range_images_subdir``, see
``train_lidar_vae/train.py``). So a two-source mix needs exactly two things in one tree:

  * one merged JSON  -> ``<mix>/train/lidar_vae_mix_train_lidar.json``
  * one range-image dir containing both sources -> ``<mix>/train/.precomputed/lidar_range_images/``

The PhysicalAI ``.pt`` are written straight into that dir by ``extract_pai_lidar_vae_windows.sh``;
the 7623 NCore ones already exist (319 GB, extract_ncore_lidar.sh) and are **symlinked** in — no
copy, no extra byte. Stems are disjoint by construction (``ncore-pai_*`` vs ``physicalai-pai_*``),
which this script asserts rather than assumes.

Entries whose ``.pt`` is missing are dropped with a loud count (the PhysicalAI chunk zips are
transient, so a partial extraction is normal) — the dataset would silently drop them otherwise.

⚠️ Needs a venv WITH the Python module loaded, not the bare login `python3`: this imports
``entry_stem`` from ``src.plucker``, which imports numpy AND torch at module level (plain `python3`
-> `No module named numpy`; venv without the module -> `libffi.so.8: cannot open shared object
file`). On Karolina:

    ml purge && ml Python/3.11.5-GCCcore-13.2.0
    python scripts/build_lidar_vae_mix_manifest.py \
        --mix_root $SCRATCH/lidar_vae_mix \
        --ncore_json $SCRATCH/ncore_clips/train/ncore_clips_train_lidar.json
    python scripts/build_lidar_vae_mix_manifest.py --self_check
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plucker import entry_stem  # noqa: E402

PAI_GLOB = "physicalai_clips*_train_lidar*.json"
BYTES_PER_WINDOW = 44_828_850          # measured on a native (57,3,128,1024) fp16 range image
VAE_DRAWS = 15_000 * 32                # steps x effective batch = the whole data budget


def load_entries(paths: list[Path]) -> list[dict]:
    """Concatenate lidar JSONs, dedup on (scene_name, clip_idx) — shards may overlap."""
    out, seen = [], set()
    for p in sorted(paths):
        for e in json.load(open(p)):
            k = (e["scene_name"], e["clip_idx"])
            if k not in seen:
                seen.add(k)
                out.append(e)
    return out


def link_ncore(entries: list[dict], src_dir: Path, dst_dir: Path) -> tuple[int, int]:
    """Symlink each NCore <stem>.pt into the mix dir. Returns (linked, missing)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    linked = missing = 0
    for e in entries:
        stem = entry_stem(e)
        src, dst = src_dir / f"{stem}.pt", dst_dir / f"{stem}.pt"
        if dst.exists() or dst.is_symlink():
            continue
        if not src.exists():
            missing += 1
            continue
        dst.symlink_to(src.resolve())
        linked += 1
    return linked, missing


def keep_present(entries: list[dict], ri_dir: Path) -> tuple[list[dict], int]:
    kept = [e for e in entries if (ri_dir / f"{entry_stem(e)}.pt").exists()]
    return kept, len(entries) - len(kept)


def build(mix_root: Path, ncore_json: Path | None, ncore_ri_dir: Path | None,
          *, out_name: str, do_link: bool) -> dict:
    train = mix_root / "train"
    ri_dir = train / ".precomputed" / "lidar_range_images"
    ri_dir.mkdir(parents=True, exist_ok=True)

    pai_jsons = sorted(train.glob(PAI_GLOB))
    pai = load_entries(pai_jsons)
    pai, pai_dropped = keep_present(pai, ri_dir)

    ncore: list[dict] = []
    linked = nc_missing = nc_dropped = 0
    if ncore_json is not None:
        ncore = load_entries([ncore_json])
        if do_link:
            src = ncore_ri_dir or (ncore_json.parent / ".precomputed" / "lidar_range_images")
            linked, nc_missing = link_ncore(ncore, src, ri_dir)
        ncore, nc_dropped = keep_present(ncore, ri_dir)

    stems_p = {entry_stem(e) for e in pai}
    stems_n = {entry_stem(e) for e in ncore}
    clash = stems_p & stems_n
    assert not clash, f"stem collision between the two sources: {sorted(clash)[:5]}"

    merged = ncore + pai
    out_path = train / out_name
    json.dump(merged, open(out_path, "w"))

    n = len(merged)
    return {
        "out": str(out_path), "range_images_dir": str(ri_dir),
        "ncore": len(ncore), "physicalai": len(pai), "total": n,
        "pai_json_files": len(pai_jsons),
        "dropped_missing_pt": {"physicalai": pai_dropped, "ncore": nc_dropped},
        "ncore_symlinked": linked, "ncore_pt_missing": nc_missing,
        "repeats_at_15000_steps": round(VAE_DRAWS / n, 1) if n else 0,
        "physicalai_gib": round(len(pai) * BYTES_PER_WINDOW / 2**30, 1),
    }


def _self_check() -> None:
    """End-to-end on a synthetic tree: merge, symlink, drop-missing, collision assert."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mix, nc = root / "mix", root / "ncore_clips/train"
        ri = mix / "train/.precomputed/lidar_range_images"
        nc_ri = nc / ".precomputed/lidar_range_images"
        ri.mkdir(parents=True)
        nc_ri.mkdir(parents=True)

        def ent(scene, idx):
            return {"scene_name": scene, "clip_idx": idx, "num_frames": 57}

        # 5 PAI windows, one of which was never extracted (transient zip) -> must be dropped.
        pai = [ent(f"physicalai-pai_u{k}", 0) for k in range(5)]
        for e in pai[:4]:
            (ri / f"{entry_stem(e)}.pt").write_bytes(b"x")
        json.dump(pai[:3], open(mix / "train/physicalai_clips_train_lidar_vaemix.json", "w"))
        json.dump(pai[2:], open(mix / "train/physicalai_clips_balanced_train_lidar_vaemix.json", "w"))

        # 3 NCore clips, one with no .pt on disk -> not linked, dropped.
        ncore = [ent(f"ncore-pai_v{k}", 1) for k in range(3)]
        for e in ncore[:2]:
            (nc_ri / f"{entry_stem(e)}.pt").write_bytes(b"y")
        nc_json = nc / "ncore_clips_train_lidar.json"
        json.dump(ncore, open(nc_json, "w"))

        st = build(mix, nc_json, None, out_name="lidar_vae_mix_train_lidar.json", do_link=True)
        assert st["physicalai"] == 4 and st["dropped_missing_pt"]["physicalai"] == 1, st
        assert st["ncore"] == 2 and st["ncore_symlinked"] == 2 and st["ncore_pt_missing"] == 1, st
        assert st["total"] == 6 and st["pai_json_files"] == 2, st          # dedup across the 2 shards
        merged = json.load(open(st["out"]))
        assert len({entry_stem(e) for e in merged}) == 6, "duplicate stems in the merged manifest"
        assert (ri / f"{entry_stem(ncore[0])}.pt").is_symlink(), "NCore .pt was not symlinked"

        # idempotent: a second pass re-links nothing and yields the same manifest
        st2 = build(mix, nc_json, None, out_name="lidar_vae_mix_train_lidar.json", do_link=True)
        assert st2["ncore_symlinked"] == 0 and st2["total"] == 6, st2

        # the dataset's own view of the tree agrees with the manifest
        from train_lidar_vae.dataset import RangeImageVaeDataset  # noqa: PLC0415
        ds = RangeImageVaeDataset(st["out"], root, num_frames=57, range_images_dir=ri,
                                  random_window=False)
        assert len(ds) == 6, f"dataset sees {len(ds)} clips, manifest says 6"

        # stem collision is fatal, not silently merged
        json.dump([ent("ncore-pai_v0", 1)], open(mix / "train/physicalai_clips_train_lidar_dup.json", "w"))
        (ri / "ncore-pai_v0_clip001.pt").exists() or None
        try:
            build(mix, nc_json, None, out_name="x.json", do_link=False)
        except AssertionError:
            pass
        else:
            raise AssertionError("stem collision was not detected")
    print("[self_check] OK — merge, dedup, symlink, drop-missing, collision guard, dataset agreement")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix_root", type=Path, help="$SCRATCH/lidar_vae_mix (holds train/.precomputed/...).")
    p.add_argument("--ncore_json", type=Path, default=None,
                   help="ncore_clips_train_lidar.json; omit for a PhysicalAI-only manifest.")
    p.add_argument("--ncore_range_images", type=Path, default=None,
                   help="override the NCore lidar_range_images dir (default: sibling of --ncore_json).")
    p.add_argument("--out_name", type=str, default="lidar_vae_mix_train_lidar.json")
    p.add_argument("--no_link", action="store_true", help="do not create the NCore symlinks.")
    p.add_argument("--self_check", action="store_true")
    args = p.parse_args()

    if args.self_check:
        _self_check()
        return
    if args.mix_root is None:
        p.error("--mix_root is required (or use --self_check)")

    st = build(args.mix_root, args.ncore_json, args.ncore_range_images,
               out_name=args.out_name, do_link=not args.no_link)
    print(json.dumps(st, indent=2))
    if st["total"] == 0:
        sys.exit("empty manifest — nothing to train on")
    print(f"\n[*] {st['total']} windows (NCore {st['ncore']} + PhysicalAI {st['physicalai']}) "
          f"-> {st['repeats_at_15000_steps']} repeats at 15000 steps x batch 32")
    print(f"[*] train with --train_lidar_json {st['out']}")


if __name__ == "__main__":
    main()
