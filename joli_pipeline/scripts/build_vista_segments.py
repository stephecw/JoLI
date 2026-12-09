"""Build a val clip set that matches VISTA's own nuScenes evaluation clips.

VISTA (arXiv:2405.17398) reports FID/FVD on a fixed list of 5369 nuScenes val clips of 25 CAM_FRONT
frames each (its ``annos/nuScenes_val.json``; our copy is ``OccAny/vista_nuscenes_val_traj.json``).
``build_vista_clip_index.py`` locates each of those clips inside the scene frame sequence our own
dataset is cut from, and shows they are contiguous windows of that very sequence -- so matching their
evaluation is a matter of moving our clip STARTS, not of building a new temporal grid.

This script materialises the resulting clip set as a **sibling tree** of ``nuscenes_clips`` (the val
tree is never touched), in exactly the layout the existing generation and precompute scripts consume:

    <vista_root>/val/
        scene-XXXX_clipNNN.mp4                  # 57 frames, native 1600x900 @ 12 fps
        nuscenes_clips_val_cam.json             # extract_nuscenes_cameras.py schema
        nuscenes_clips_val_traj.json            # extract_nuscenes_traj.py schema
        nuscenes_clips_val_lidar.json           # extract_nuscenes_lidar.py schema
        dataset.json                            # caption + media_path, for the VAE latents pass
        vista_clip_map.json                     # stem <-> VISTA anno index <-> borrowed caption
        .precomputed/
            conditions/<stem>.pt                # symlink to the nearest val clip's T5 caption embed
            lidar_grid_stub/<stem>.pt           # symlink -- SEE THE WARNING BELOW

**Clips are 57 frames, not 25.** The model was trained at 57 frames (4.75 s @ 12 fps); we generate at
that length and cut to VISTA's 25 frames at scoring time. That costs us the 850 VISTA clips that start
too late in their scene to leave room for 57 frames -- the CAM_FRONT chain stops at the scene's last
keyframe, and consecutive scenes of a log are not contiguous (median gap 1.3 s), so those windows
genuinely do not exist. **4519 of VISTA's 5369 clips (84.2 %) are built.**

**Stems reuse the ``scene-XXXX_clipNNN`` convention** (as ``build_rollout_segments.py`` does): here
``clipNNN`` is the clip's rank among that scene's VISTA clips, NOT a val clip index. The whole toolchain
(``entry_stem``, the PSNR/SSIM and trajectory stem regexes, the manoeuvre-class lookup) parses that
shape, so a distinct infix would break it. The tree being separate, nothing can collide.

**Captions are borrowed, no captioner is run** -- the same decision as ``build_rollout_segments.py``.
Each clip takes the caption of the existing val clip of the same scene whose window starts closest to
it. The borrowed window is 0.417 s away in the median and 1.583 s at worst, so it overlaps the clip it
describes by at least 3.2 s of its 4.75 s and covers the same stretch of road. The T5 embedding is
symlinked, so no text encoder runs and no disk is duplicated.

**⚠ ``lidar_grid_stub`` is NOT LiDAR data.** ``generate_val_dual.py`` opens one LiDAR latent per shard
purely to read the token grid ``(num_frames, height, width)``, even under ``--no_lidar_output`` where
the LiDAR values are never used (they are read as *input* only in ``rgb_from_lidar`` mode). That grid is
uniform (8, 8, 32) over every val clip, so each stem is symlinked to one real val latent. It is valid
**only** for RGB-only evaluation. Building real LiDAR latents for this tree means running
``precompute_lidar_range_images.py`` (~50 GB) then ``precompute_lidar_range_latents.py``; the lidar JSON
this script emits is complete and correct, so that path stays open.

Runs in the **v3dpa venv** (nuScenes devkit + cv2). CPU only, no VAE.

Usage:
    python scripts/build_vista_segments.py --phase json          # JSONs + caption/stub symlinks
    python scripts/build_vista_segments.py --phase mp4 \
        --num_shards 8 --shard_idx 0                             # the 57-frame mp4s, shardable
    python scripts/build_vista_segments.py --phase all --limit 4 --dry_run
    python scripts/build_vista_segments.py --self_test            # CPU gates, writes nothing
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

SEG_LEN = 57              # frames per clip -- the length the model was trained at (4.75 s @ 12 fps)
VISTA_LEN = 25            # frames of a VISTA clip; the scoring cut is this prefix
EXISTING_STRIDE = 21      # val sliding-window step, int((4.75 - 3.0) * 12) -- for the caption NN
# Worst-case distance between a clip and the val window whose caption it borrows. Interior clips are
# within half a stride (0.875 s), but a scene's last val window starts earlier than its last VISTA
# window (a val clip needs 57 more frames, a VISTA clip only 25), so the late clips have a one-sided
# tail. Measured over the 4519: median 0.417 s, max 1.583 s, above 1 s for only 4 clips (0.1 %).
MAX_CAPTION_OFFSET_S = 1.75
DEFAULT_VISTA_ROOT = Path("data/nuscenes_clips_vista")
DEFAULT_VAL_ROOT = Path("data/nuscenes_clips")
DEFAULT_INDEX = REPO_ROOT / "data/vista_val_clip_index.json"


def _nn_val_clip_idx(start: int, available: list[int]) -> int:
    """Existing val clip whose window start (21*idx) is closest to this clip's start frame."""
    return min(available, key=lambda i: abs(EXISTING_STRIDE * i - start))


def plan(index_path: Path, val_traj_json: Path, keep_all: bool = False):
    """The clip set to build: one entry per VISTA clip that admits a 57-frame window.

    ``clip_idx`` is the clip's rank among ALL of the scene's VISTA clips -- the rank counter advances
    on the dropped ones too. The dropped clips are always the latest starts of a scene, so the kept
    ranks stay contiguous from 0 (asserted), and ``keep_all=True`` yields the SAME stem for every clip
    the 57-frame set already has. That is what lets the 25-frame reference tree hold all 5369 clips
    while still pairing stem-for-stem with the 4519 we generate.
    """
    index = json.load(open(index_path))
    val = json.load(open(val_traj_json))
    val_clips_by_scene: dict[str, list[int]] = defaultdict(list)
    for e in val:
        val_clips_by_scene[e["scene_name"]].append(int(e["clip_idx"]))

    rank = defaultdict(int)
    rows = []
    for entry in index:
        scene = entry["scene_name"]
        k = rank[scene]
        rank[scene] += 1
        if not entry["fits_57"] and not keep_all:
            continue
        nn = _nn_val_clip_idx(entry["start_idx"], sorted(val_clips_by_scene[scene]))
        rows.append({
            "stem": f"{scene}_clip{k:03d}",
            "scene_name": scene,
            "clip_idx": k,
            "start_idx": entry["start_idx"],
            "vista_index": entry["vista_index"],
            "offset_s": entry["offset_s"],
            "caption_from": f"{scene}_clip{nn:03d}",
            "our_val_stem": entry["our_val_stem"],
            "fits_57": entry["fits_57"],
        })

    per_scene = defaultdict(list)
    for r in rows:
        per_scene[r["scene_name"]].append(r["clip_idx"])
    for scene, idxs in per_scene.items():
        assert idxs == list(range(len(idxs))), f"{scene}: kept clip ranks are not contiguous: {idxs}"
    return rows


def build_jsons(rows, dataroot: Path, out_root: Path, val_root: Path, dry_run=False,
                extrapolate=False):
    """cam / traj / lidar / dataset JSONs + the caption and grid-stub symlinks."""
    from nuscenes.nuscenes import NuScenes

    from extract_nuscenes_cameras import (  # noqa: E402
        get_scene_cam_frames, build_clip_entry_cam, ego_pose_matrix, calib_to_T_ego_cam,
    )
    from extract_nuscenes_traj import build_clip_entry as build_clip_entry_traj  # noqa: E402
    from extract_nuscenes_lidar import get_scene_lidar_frames, nearest_index  # noqa: E402

    print(f"Loading NuScenes from {dataroot} ...", flush=True)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(dataroot), verbose=False)
    scene_by_name = {s["name"]: s for s in nusc.scene}

    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene_name"]].append(r)

    cam_entries, traj_entries, lidar_entries = [], [], []
    n_ext = {False: 0, True: 0}
    scene_frame_files: dict[str, list[str]] = {}
    for scene_name in tqdm(sorted(by_scene), desc="Scenes"):
        scene = scene_by_name[scene_name]
        cam_frames = get_scene_cam_frames(nusc, scene, camera="CAM_FRONT")
        scene_frame_files[scene_name] = [f["filename"] for f in cam_frames]
        lidar_frames = get_scene_lidar_frames(nusc, scene)
        lidar_ts = np.asarray([f["timestamp"] for f in lidar_frames], dtype=np.int64)

        for r in by_scene[scene_name]:
            s = r["start_idx"]
            window = cam_frames[s:s + SEG_LEN]
            n_extra = SEG_LEN - len(window)
            if n_extra and not extrapolate:
                raise SystemExit(f"{r['stem']}: only {len(window)} frames available "
                                 "(pass --extrapolate to continue the tail)")
            mp4_rel = f"val/{r['stem']}.mp4"
            cam = build_clip_entry_cam(nusc, window, scene_name, r["clip_idx"], mp4_rel)
            traj = build_clip_entry_traj(nusc, window, scene_name, r["clip_idx"], mp4_rel)
            lidar = _lidar_entry(nusc, window, scene_name, r["clip_idx"], lidar_frames, lidar_ts,
                                 ego_pose_matrix, calib_to_T_ego_cam, nearest_index)
            _extend_entries(cam, traj, lidar, n_extra)
            n_ext[n_extra > 0] += 1
            cam_entries.append(cam)
            traj_entries.append(traj)
            lidar_entries.append(lidar)

    print(f"[jsons] {n_ext[False]} clips with a full real 57-frame window, "
          f"{n_ext[True]} continued by CTRV extrapolation")
    if dry_run:
        print(f"[dry-run] would write {len(cam_entries)} cam / {len(traj_entries)} traj / "
              f"{len(lidar_entries)} lidar entries under {out_root}")
        return cam_entries, traj_entries, lidar_entries

    out_root.mkdir(parents=True, exist_ok=True)
    for name, payload in (("cam", cam_entries), ("traj", traj_entries), ("lidar", lidar_entries)):
        _write_json_atomic(out_root / f"nuscenes_clips_val_{name}.json", payload)
        print(f"[write] {out_root / f'nuscenes_clips_val_{name}.json'}  ({len(payload)} entries)")

    _write_json_atomic(out_root / "scene_cam_frames.json", scene_frame_files)
    print(f"[write] {out_root / 'scene_cam_frames.json'}  ({len(scene_frame_files)} scenes) "
          "-- lets the mp4 phase run without the devkit")

    _link_conditions_and_captions(rows, out_root, val_root)
    _link_lidar_grid_stub(rows, out_root, val_root)
    _write_json_atomic(out_root / "vista_clip_map.json", rows)
    print(f"[write] {out_root / 'vista_clip_map.json'}  ({len(rows)} clips)")
    return cam_entries, traj_entries, lidar_entries


def _lidar_entry(nusc, window, scene_name, clip_idx, lidar_frames, lidar_ts,
                 ego_pose_matrix, calib_to_T_ego_cam, nearest_index):
    """LiDAR sweeps synced to the window's CAM frames, anchored to the window's CAM frame-0 ego
    pose -- byte-compatible with extract_nuscenes_lidar.py / build_rollout_segments.py."""
    first_cam_sd = nusc.get("sample_data", window[0]["sd_token"])
    T_ego0_global = np.linalg.inv(
        ego_pose_matrix(nusc.get("ego_pose", first_cam_sd["ego_pose_token"])))
    files, ts, dts, sd_tokens = [], [], [], []
    for fr in window:
        lf = lidar_frames[nearest_index(lidar_ts, int(fr["timestamp"]))]
        files.append(lf["filename"])
        ts.append(int(lf["timestamp"]))
        dts.append(int(fr["timestamp"]) - int(lf["timestamp"]))
        sd_tokens.append(lf["sd_token"])
    first_lidar_sd = nusc.get("sample_data", sd_tokens[0])
    T_ego_lidar = calib_to_T_ego_cam(
        nusc.get("calibrated_sensor", first_lidar_sd["calibrated_sensor_token"]))
    T_ego0_ego = []
    for sd_tok in sd_tokens:
        sd = nusc.get("sample_data", sd_tok)
        T_ego0_ego.append(
            (T_ego0_global @ ego_pose_matrix(nusc.get("ego_pose", sd["ego_pose_token"]))).tolist())
    return {
        "scene_name": scene_name, "clip_idx": clip_idx, "num_frames": SEG_LEN,
        "lidar_filenames": files, "lidar_timestamps": ts, "dt_us": dts,
        "T_ego_lidar": T_ego_lidar.tolist(), "T_ego0_ego": T_ego0_ego,
    }


def _write_json_atomic(path: Path, payload):
    """Write via a temp file + rename. A generation job may be reading these while we extend them;
    a plain truncate-then-write would hand a restarting shard a half-file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f)
    tmp.replace(path)


def _symlink(src: Path, dst: Path):
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _link_conditions_and_captions(rows, out_root: Path, val_root: Path):
    """Borrow the nearest val clip's caption: symlink its T5 embedding, copy its text."""
    src_dir = val_root / "val/.precomputed/conditions"
    dst_dir = out_root / ".precomputed/conditions"
    dst_dir.mkdir(parents=True, exist_ok=True)
    captions = {e["media_path"].removesuffix(".mp4"): e["caption"]
                for e in json.load(open(val_root / "val/dataset.json"))}
    dataset = []
    for r in rows:
        src = src_dir / f"{r['caption_from']}.pt"
        if not src.exists():
            raise SystemExit(f"[FATAL] missing borrowed caption embedding {src}")
        _symlink(src, dst_dir / f"{r['stem']}.pt")
        dataset.append({"caption": captions[r["caption_from"]], "media_path": f"{r['stem']}.mp4"})
    _write_json_atomic(out_root / "dataset.json", dataset)
    print(f"[write] {out_root / 'dataset.json'}  ({len(dataset)} clips) | "
          f"{len(rows)} caption symlinks -> {src_dir}")


def _link_lidar_grid_stub(rows, out_root: Path, val_root: Path):
    """See the module docstring: a grid-shape placeholder, NOT LiDAR data."""
    src_dir = val_root / "val/.precomputed/lidar_range_latents_vae_v2"
    donors = sorted(p.name for p in src_dir.glob("*.pt"))
    if not donors:
        raise SystemExit(f"[FATAL] no donor LiDAR latent under {src_dir}")
    donor = src_dir / donors[0]
    dst_dir = out_root / ".precomputed/lidar_grid_stub"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        _symlink(donor, dst_dir / f"{r['stem']}.pt")
    (dst_dir / "README.txt").write_text(
        "NOT LiDAR data. Every file is a symlink to " + str(donor) + ".\n"
        "generate_val_dual.py reads one LiDAR latent per shard only to learn the token grid\n"
        "(8, 8, 32), which is uniform over every val clip; under --no_lidar_output the values are\n"
        "never used. Valid for RGB-only evaluation ONLY. Real latents: run\n"
        "precompute_lidar_range_images.py then precompute_lidar_range_latents.py on this tree's\n"
        "nuscenes_clips_val_lidar.json, which is complete and correct.\n")
    print(f"[write] {dst_dir}  ({len(rows)} grid-stub symlinks -> {donor.name})")


def build_mp4s(rows, dataroot: Path, out_root: Path, num_shards=1, shard_idx=0,
               overwrite=False, dry_run=False, n_frames=SEG_LEN):
    from extract_nuscenes_clips import write_clip_to_mp4       # noqa: E402

    mine = [r for i, r in enumerate(rows) if i % num_shards == shard_idx]
    print(f"[mp4] shard {shard_idx}/{num_shards}: {len(mine)} of {len(rows)} clips "
          f"({n_frames} frames each)", flush=True)
    if not overwrite:
        mine = [r for r in mine if not (out_root / f"{r['stem']}.mp4").exists()]
        print(f"[mp4] {len(mine)} still to write (--overwrite to redo)", flush=True)
    if dry_run:
        for r in mine[:5]:
            print(f"[dry-run] {r['stem']}  scene {r['scene_name']} start {r['start_idx']}")
        return 0, 0

    out_root.mkdir(parents=True, exist_ok=True)
    # The scene frame lists come from the json phase's cache, NOT from the devkit: a NuScenes()
    # instance costs ~12 GB, so eight parallel shards loading one each is an out-of-memory kill
    # (observed). Reading a 3 MB json costs nothing and makes the phase trivially parallel.
    cache = out_root / "scene_cam_frames.json"
    if not cache.exists():
        # The 25-frame tree has no cache of its own; it borrows the 57-frame tree's (same scenes,
        # same frame lists — only the window length differs).
        cache = out_root.parent.parent / "nuscenes_clips_vista/val/scene_cam_frames.json"
    if not cache.exists():
        raise SystemExit(f"[FATAL] {cache} missing -- run `--phase json` first.")
    scene_frames = json.load(open(cache))

    by_scene = defaultdict(list)
    for r in mine:
        by_scene[r["scene_name"]].append(r)

    ok = fail = 0
    for scene_name in tqdm(sorted(by_scene), desc=f"shard {shard_idx}"):
        # write_clip_to_mp4 reads "filename" as an absolute path (extract_nuscenes_clips.py joins
        # the dataroot up front); the cache holds dataroot-relative paths.
        abs_frames = [{"filename": str(dataroot / f)} for f in scene_frames[scene_name]]
        for r in by_scene[scene_name]:
            window = abs_frames[r["start_idx"]:r["start_idx"] + n_frames]
            if len(window) < n_frames:
                # No image exists past the scene end. Only latent frame 0 is read as the i2v anchor
                # (joint mode noises the rest), so freezing the last real frame is inert for
                # generation — but it makes the in-pipeline PSNR/SSIM meaningless on these clips.
                window = window + [window[-1]] * (n_frames - len(window))
            # The temp name must KEEP the .mp4 suffix (cv2.VideoWriter picks its container from the
            # extension and silently writes nothing otherwise), and must live in a SUBDIR: a
            # leading dot hides a partial from the shell but NOT from pathlib's `Path.glob("*.mp4")`,
            # which every consumer uses.
            tmpdir = out_root / ".tmp"
            tmpdir.mkdir(parents=True, exist_ok=True)
            tmp = tmpdir / f"{r['stem']}.mp4"
            written = write_clip_to_mp4(window, tmp, fps=12) and tmp.is_file() and tmp.stat().st_size > 0
            if written:
                os.replace(tmp, out_root / f"{r['stem']}.mp4")
                ok += 1
            else:
                tmp.unlink(missing_ok=True)
                fail += 1
                print(f"[mp4][FAIL] {r['stem']}")
    print(f"[mp4] shard {shard_idx}: wrote {ok}, failed {fail}")
    return ok, fail


def build_h25(rows_all, dataroot: Path, h25_root: Path, dry_run=False):
    """The 25-frame reference view — **all 5369 VISTA clips**, not only the 4519 we generate.

    A VISTA clip is 25 frames, and those 25 frames exist for every one of the 5369: only the 57-frame
    window is missing for 850 of them. So the distributional reference can use their whole evaluation
    set even though we generate on 84.2 % of it. Stems are the same as the 57-frame tree's (the rank
    counter advances on dropped clips too), so the 4519 generated clips pair stem-for-stem with their
    reference and the extra 850 simply enlarge the real pool.

    Writes ``<h25_root>/val/nuscenes_clips_val_traj.json`` (5369 entries of 25 frames) so
    ``classify_clips.py`` can label the manoeuvre subgroups on the window that is actually scored.
    The mp4s come from ``--phase h25mp4``.

    ⚠ 25 frames of our 12 fps grid span **2.0 s** of real time. VISTA writes the same 25 frames at
    10 fps, so its paper and its outputs call that window 2.5 s. The frames are the same; only the
    playback rate differs. Hence the `h25` tag rather than the project's older `h2.5s`, which means
    25 frames of a genuine 10 fps grid (GEM / VISTA baselines).
    """
    from nuscenes.nuscenes import NuScenes

    from extract_nuscenes_cameras import get_scene_cam_frames  # noqa: E402
    from extract_nuscenes_traj import build_clip_entry as build_clip_entry_traj  # noqa: E402

    print(f"Loading NuScenes from {dataroot} ...", flush=True)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(dataroot), verbose=False)
    scene_by_name = {s["name"]: s for s in nusc.scene}

    by_scene = defaultdict(list)
    for r in rows_all:
        by_scene[r["scene_name"]].append(r)

    entries = []
    for scene_name in tqdm(sorted(by_scene), desc="Scenes"):
        frames = get_scene_cam_frames(nusc, scene_by_name[scene_name], camera="CAM_FRONT")
        for r in by_scene[scene_name]:
            w = frames[r["start_idx"]:r["start_idx"] + VISTA_LEN]
            assert len(w) == VISTA_LEN, f"{r['stem']}: only {len(w)} frames"
            entries.append(build_clip_entry_traj(
                nusc, w, scene_name, r["clip_idx"], f"val/{r['stem']}.mp4"))

    spans = [(e["timestamps_us"][-1] - e["timestamps_us"][0]) / 1e6 for e in entries]
    spans.sort()
    print(f"[h25] {len(entries)} clips; the {VISTA_LEN}-frame window spans {spans[0]:.3f}-"
          f"{spans[-1]:.3f} s of real time (median {spans[len(spans) // 2]:.3f} s) — VISTA plays it "
          "at 10 fps and calls it 2.5 s")
    if dry_run:
        print(f"[dry-run] would write {len(entries)} traj entries under {h25_root}/val")
        return entries

    dst = h25_root / "val"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "nuscenes_clips_val_traj.json", "w") as f:
        json.dump(entries, f)
    print(f"[write] {dst / 'nuscenes_clips_val_traj.json'}  ({len(entries)} clips)")
    with open(dst / "vista_clip_map.json", "w") as f:
        json.dump(rows_all, f, indent=1)
    print(f"[write] {dst / 'vista_clip_map.json'}  ({len(rows_all)} clips)")
    return entries


def extrapolate_poses(T_ego0_ego, dt_s, n_extra, fit_frames=12):
    """Continue a pose sequence with a constant-turn-rate, constant-velocity (CTRV) arc.

    For the 850 VISTA clips whose scene ends before our 57-frame window does, the missing ego poses
    are FABRICATED here (user decision, 2026-09-02) so the clip can be generated and then cut to
    VISTA's 25 frames. CTRV is the standard planar motion model: speed and yaw rate are read off the
    last `fit_frames` real poses and held, giving a circular arc — no acceleration, no yaw-rate decay.

    ⚠ The invented tail is NOT ground truth. It reaches the scored frames, because LTX's DiT attends
    across the whole clip, and it must never be used as a trajectory target: score ADE/FDE on these
    clips only within the real horizon (`--max-dt 2.0`, the 25-frame window, which is entirely real).

    Args:
        T_ego0_ego: list of 4x4 (ego_t -> ego_0), length L >= 2.
        dt_s:       matching per-frame times in seconds from frame 0, length L.
        n_extra:    how many poses to append.
        fit_frames: window of real frames the speed / yaw rate are fitted on.
    Returns:
        (extra_T, extra_dt) — n_extra new poses and their times.
    """
    T = [np.asarray(m, dtype=np.float64) for m in T_ego0_ego]
    t = np.asarray(dt_s, dtype=np.float64)
    L = len(T)
    assert L >= 2 and len(t) == L, (L, len(t))
    if n_extra <= 0:
        return [], []

    k = min(fit_frames, L - 1)
    p_last, p_ref = T[-1][:3, 3], T[-1 - k][:3, 3]
    span = float(t[-1] - t[-1 - k])
    assert span > 0, f"non-increasing timestamps over the fit window ({span} s)"

    v = float(np.linalg.norm(p_last[:2] - p_ref[:2]) / span)          # planar speed, m/s
    yaws = np.unwrap([float(np.arctan2(m[1, 0], m[0, 0])) for m in T])
    omega = float((yaws[-1] - yaws[-1 - k]) / span)                    # yaw rate, rad/s
    psi0 = float(yaws[-1])
    step = float(np.mean(np.diff(t)))                                  # the clip's own mean cadence

    extra_T, extra_dt = [], []
    for j in range(1, n_extra + 1):
        d = j * step
        dpsi = omega * d
        if abs(omega) > 1e-6:
            dx = (v / omega) * (np.sin(psi0 + dpsi) - np.sin(psi0))
            dy = (v / omega) * (-np.cos(psi0 + dpsi) + np.cos(psi0))
        else:
            dx, dy = v * d * np.cos(psi0), v * d * np.sin(psi0)
        c, sn = np.cos(dpsi), np.sin(dpsi)
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        M = np.eye(4)
        M[:3, :3] = Rz @ T[-1][:3, :3]
        M[:3, 3] = T[-1][:3, 3] + np.array([dx, dy, 0.0])               # flat road over <= 2.7 s
        extra_T.append(M.tolist())
        extra_dt.append(float(t[-1] + d))
    return extra_T, extra_dt


def _extend_entries(cam, traj, lidar, n_extra):
    """Append `n_extra` CTRV-continued frames to the three per-clip entries, in place."""
    if n_extra <= 0:
        return
    extra_T, extra_dt = extrapolate_poses(cam["T_ego0_ego"], traj["dt_from_start_s"], n_extra)
    _append_extrapolated(cam, traj, lidar, extra_T, extra_dt)


def _append_extrapolated(cam, traj, lidar, extra_T, extra_dt):
    """Append already-extrapolated poses (ego_t -> ego_0) and times (s from frame 0), in place."""
    n_extra = len(extra_T)
    assert n_extra == len(extra_dt) > 0, (n_extra, len(extra_dt))
    t_last_us = int(traj["timestamps_us"][-1])
    t0_s = float(traj["dt_from_start_s"][-1])

    cam["T_ego0_ego"].extend(extra_T)
    cam["num_frames"] = len(cam["T_ego0_ego"])

    for M, d in zip(extra_T, extra_dt):
        M = np.asarray(M, dtype=np.float64)
        x, y, z = M[:3, 3].tolist()
        traj["traj_xyz_ego"].append([x, y, z])
        traj["yaw_ego"].append(float(np.arctan2(M[1, 0], M[0, 0])))
        traj["traj"].extend([-y, x])                       # ego (x=fwd, y=left) -> Vista (x=right, y=fwd)
        traj["dt_from_start_s"].append(d)
        traj["timestamps_us"].append(t_last_us + int(round((d - t0_s) * 1e6)))
        traj["frames"].append(traj["frames"][-1])          # no image exists; the mp4 freezes here too
    traj["num_frames"] = len(traj["frames"])

    # The LiDAR branch only needs geometry (precompute_ray_geom.py never opens a sweep), so the poses
    # are continued the same way and the filenames simply repeat the last real sweep.
    lidar["T_ego0_ego"].extend(extra_T)
    for _ in range(n_extra):
        lidar["lidar_filenames"].append(lidar["lidar_filenames"][-1])
        lidar["lidar_timestamps"].append(lidar["lidar_timestamps"][-1])
        lidar["dt_us"].append(lidar["dt_us"][-1])
    lidar["num_frames"] = len(lidar["T_ego0_ego"])

    for e in (cam, traj, lidar):
        e["n_real_frames"] = e["num_frames"] - n_extra
        e["extrapolated_tail"] = n_extra


def build_h25_encoded(src_dir: Path, out_dir: Path, pre_hw=(448, 768), interp="bicubic",
                      num_shards=1, shard_idx=0, overwrite=False, dry_run=False,
                      max_frames=None, stems_file=None, fps=12):
    """Re-encode the 25-frame reference through the GENERATOR's exact output path.

    The last asymmetry between the two sides of the metric was the codec. The reference came out of
    ``cv2.VideoWriter`` as **mpeg4** at 1600x900 (10.4 Mb/s); the generation comes out of
    ``export_to_video`` as **h264** at 768x448 (1.2 Mb/s). Two codec generations, two resolutions.
    Measured on identical content, the two encoding paths differ by 38.5 dB PSNR and the h264 path is
    ~6 % less sharp — small next to the model's own error (~21 dB at frame 24), but SYSTEMATIC and on
    one side only, which is precisely what a Frechet distance accumulates.

    This writes the reference at the generator's resolution with the generator's encoder, so the two
    sides carry the same compression signature and the metric's ``--pre-crop`` becomes a no-op on both.
    """
    from src.viz_dual import write_mp4  # noqa: E402

    sys.path.insert(0, str(SCRIPTS_DIR))
    from _eval_utils import resize_crop_cover  # noqa: E402
    from _video_io import count_frames, read_frames_at  # noqa: E402
    import torch  # noqa: E402

    src = sorted(src_dir.glob("*.mp4"))
    if stems_file is not None:
        keep = {ln.strip() for ln in Path(stems_file).read_text().splitlines()
                if ln.strip() and not ln.startswith("#")}
        src = [p for p in src if p.stem in keep]
        print(f"[h25enc] restricted to {len(src)} of the stems listed in {stems_file}")
    mine = [p for i, p in enumerate(src) if i % num_shards == shard_idx]
    out_val = out_dir
    if not overwrite:
        mine = [p for p in mine if not (out_val / p.name).exists()]
    print(f"[h25enc] shard {shard_idx}/{num_shards}: {len(mine)} of {len(src)} clips to encode "
          f"at {pre_hw[0]}x{pre_hw[1]} ({interp}, h264, {fps} fps)", flush=True)
    if dry_run or not mine:
        return 0
    out_val.mkdir(parents=True, exist_ok=True)
    n = 0
    for q in tqdm(mine, desc=f"shard {shard_idx}"):
        n_av = count_frames(q)
        idx = list(range(n_av if max_frames is None else min(n_av, max_frames)))
        v = torch.from_numpy(read_frames_at(q, idx)).permute(0, 3, 1, 2).float()
        v = resize_crop_cover(v, pre_hw, interp).clamp(0, 255)
        frames = v.permute(0, 2, 3, 1).to(torch.uint8).numpy()
        # In a .tmp/ SUBDIR, not a dotfile in place: pathlib's `Path.glob("*.mp4")` DOES match
        # leading-dot names (unlike the shell and glob.glob), so a partial written next to the
        # finished clips is picked up by every consumer — a reader hits "moov atom not found" and,
        # worse, a half-built tree scores as if it were complete.
        tmpdir = out_val / ".tmp"
        tmpdir.mkdir(exist_ok=True)
        tmp = tmpdir / q.name
        write_mp4(list(frames), tmp, fps=fps)
        tmp.replace(out_val / q.name)
        n += 1
    print(f"[h25enc] shard {shard_idx}: wrote {n}")
    return n


def self_test(rows, index_path: Path, val_traj_json: Path):
    """CPU gates: no GPU, no devkit, no writes."""
    index = json.load(open(index_path))
    val = json.load(open(val_traj_json))
    ok = True

    n_fit = sum(1 for e in index if e["fits_57"])
    print(f"[self-test] VISTA clips {len(index)}, admitting a 57-frame window {n_fit}, "
          f"planned {len(rows)}")
    ok &= (len(rows) == n_fit)

    dup = len(rows) - len({r["stem"] for r in rows})
    print(f"[self-test] duplicate stems: {dup}")
    ok &= (dup == 0)

    # Every planned clip must borrow a caption from a val clip that exists.
    val_stems = {f"{e['scene_name']}_clip{e['clip_idx']:03d}" for e in val}
    missing = [r["stem"] for r in rows if r["caption_from"] not in val_stems]
    print(f"[self-test] borrowed captions pointing at a missing val clip: {len(missing)}")
    ok &= not missing

    # How far the borrowed caption's window is from the clip it describes.
    val_start = {f"{e['scene_name']}_clip{e['clip_idx']:03d}": EXISTING_STRIDE * int(e["clip_idx"])
                 for e in val}
    d = np.asarray([abs(val_start[r["caption_from"]] - r["start_idx"]) / 12.0 for r in rows])
    print(f"[self-test] borrowed-caption window offset [s]: median {np.median(d):.3f} "
          f"max {d.max():.3f}  (> 1 s for {int((d > 1.0).sum())} clips, "
          f"{100 * (d > 1.0).mean():.1f} %)")
    ok &= (d.max() <= MAX_CAPTION_OFFSET_S + 1e-6)

    # The 344 clips we already have in the val tree must map to themselves.
    shared = [r for r in rows if r["our_val_stem"] is not None]
    same = sum(1 for r in shared if r["caption_from"] == r["our_val_stem"])
    print(f"[self-test] clips shared with our val set: {len(shared)}; borrowing their own caption: "
          f"{same}")
    ok &= (same == len(shared))

    print("[self-test]", "PASS" if ok else "FAIL")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=["json", "mp4", "h25", "h25mp4", "h25enc", "all"],
                   default="all")
    p.add_argument("--vista_index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes"))
    p.add_argument("--vista_root", type=Path, default=DEFAULT_VISTA_ROOT)
    p.add_argument("--h25_root", type=Path, default=None,
                   help="Where the 25-frame scoring view goes; default <vista_root>_h25.")
    p.add_argument("--val_root", type=Path, default=DEFAULT_VAL_ROOT,
                   help="Existing nuscenes_clips tree, for the borrowed captions and the grid stub.")
    p.add_argument("--limit", type=int, default=None, help="Keep only the first N clips (smoke).")
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="mp4 phase: rewrite existing clips.")
    p.add_argument("--extrapolate", action="store_true",
                   help="Keep the 850 VISTA clips whose scene ends before a 57-frame window does, "
                        "continuing their ego poses with a CTRV arc and freezing the last real image "
                        "over the tail. The invented tail is NOT ground truth — see "
                        "extrapolate_poses().")
    p.add_argument("--enc_src", type=Path, default=None,
                   help="h25enc: source mp4 dir (default: the 25-frame reference).")
    p.add_argument("--enc_out", type=Path, default=None,
                   help="h25enc: destination (default: <vista_root>_h25_enc/val).")
    p.add_argument("--enc_max_frames", type=int, default=None,
                   help="h25enc: keep only the first N frames — 25 when re-encoding 57-frame clips "
                        "such as the train split for a floor.")
    p.add_argument("--enc_hw", type=int, nargs=2, default=None, metavar=("H", "W"),
                   help="h25enc: target grid, i.e. the generator's own output size. Default 448x768 "
                        "(our joint runs). A baseline scored on its own grid needs its own value: "
                        "GEM/VISTA 576 1024, MAD 704 1056, Epona 512 1024.")
    p.add_argument("--enc_fps", type=int, default=12,
                   help="h25enc: fps written into the mp4. Only the frame ORDER matters to the "
                        "metrics, but a reference re-cut to 10 or 16 fps should say so.")
    p.add_argument("--enc_stems_file", type=Path, default=None,
                   help="h25enc: restrict to the stems listed in this file, so only the clips a run "
                        "will actually use get encoded.")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()
    h25_root = args.h25_root or Path(str(args.vista_root) + "_h25")

    # h25enc is dispatched FIRST, before plan(). It only needs a source dir and a destination — it
    # globs the clips it re-encodes — so making it wait on plan() gave it a needless dependency on
    # the VISTA index and on nuscenes_clips/val/*_traj.json. That bit on the containerised CPU pool,
    # which does not expose the same trees as a full Valeo box: the phase died on a FileNotFoundError
    # for a file it never reads.
    if args.phase == "h25enc":
        build_h25_encoded(args.enc_src or (h25_root / "val"),
                          args.enc_out or Path(str(h25_root) + "_enc") / "val",
                          num_shards=args.num_shards, shard_idx=args.shard_idx,
                          overwrite=args.overwrite, dry_run=args.dry_run,
                          max_frames=args.enc_max_frames, stems_file=args.enc_stems_file,
                          pre_hw=tuple(args.enc_hw) if args.enc_hw else (448, 768),
                          fps=args.enc_fps)
        return

    val_traj_json = args.val_root / "val/nuscenes_clips_val_traj.json"
    # The 25-frame phases cover EVERY VISTA clip; the 57-frame ones only those that admit the window.
    keep_all = args.phase in ("h25", "h25mp4") or args.extrapolate
    rows = plan(args.vista_index, val_traj_json, keep_all=keep_all)
    print(f"[plan] {len(rows)} clips over {len({r['scene_name'] for r in rows})} scenes"
          + ("  (every VISTA clip — 25-frame view)" if keep_all else "  (57-frame window available)"))

    if args.self_test:
        sys.exit(0 if self_test(rows, args.vista_index, val_traj_json) else 1)

    if args.limit:
        rows = rows[:args.limit]
        print(f"[plan] --limit {args.limit} -> {len(rows)} clips")

    out_root = args.vista_root / "val"
    if args.phase in ("json", "all"):
        build_jsons(rows, args.dataroot, out_root, args.val_root, dry_run=args.dry_run,
                    extrapolate=args.extrapolate)
    if args.phase in ("mp4", "all"):
        build_mp4s(rows, args.dataroot, out_root, num_shards=args.num_shards,
                   shard_idx=args.shard_idx, overwrite=args.overwrite, dry_run=args.dry_run)
    if args.phase == "h25":
        build_h25(rows, args.dataroot, h25_root, dry_run=args.dry_run)
    if args.phase == "h25mp4":
        build_mp4s(rows, args.dataroot, h25_root / "val", num_shards=args.num_shards,
                   shard_idx=args.shard_idx, overwrite=args.overwrite, dry_run=args.dry_run,
                   n_frames=VISTA_LEN)


if __name__ == "__main__":
    main()
