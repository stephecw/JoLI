"""Locate VISTA's nuScenes val evaluation clips inside our own scene frame lists.

VISTA (OpenDriveLab, arXiv:2405.17398) evaluates on a fixed list of nuScenes val clips shipped as
``annos/nuScenes_val.json`` (the Google-Drive bundle referenced by its ``docs/INSTALL.md``; our copy
lives at ``OccAny/vista_nuscenes_val_traj.json``). That file is a list of dicts, one per clip, whose
``frames`` key holds the **25 CAM_FRONT image paths, relative to the nuScenes dataroot**, that
``sample.py`` loads as the reference video. The clip is therefore fully defined by that list.

A nuScenes filename carries both the log identifier and the acquisition timestamp in microseconds, so
each image is dated unambiguously. This script resolves every path against the ``sample_data`` table,
walks ``sample_data -> sample -> scene``, and subtracts the timestamp of the scene's first CAM_FRONT
keyframe to get the clip's position, in seconds, inside the original ~20 s scene. The timestamps of the
25 frames, differentiated, give the measured cadence and the effective duration -- both better measured
than deduced from the paper.

What the script establishes (all verified by ``--self-test``):

* VISTA's 5369 clips cover all **150** val scenes, ~36 clips each, and every clip is a **contiguous
  25-frame window of exactly the same native CAM_FRONT sequence our own dataset is cut from** (same
  ``samples/`` + ``sweeps/`` interleaving). Clip starts are the 2 Hz keyframes, so consecutive clips are
  0.5 s apart; offsets run from 0 s to ~17.9 s.
* Measured cadence: 24 intervals spanning **2.000 s** (median), i.e. **12 fps** native -- two thirds of
  the intervals are 100 ms and one third 50 ms. VISTA nevertheless writes both its reference and its
  generated video at **10 fps** (``sample_utils.perform_save_locally``), i.e. it plays the same 25
  frames as if they were 2.5 s.
* Our own val clips are 57 frames (4.75 s) on a 1.75 s stride, so 344 of our 1348 start on a VISTA clip
  start -- and for those 344 our first 25 frames are **identical** to VISTA's list.
* Only **4519 of 5369** VISTA clips leave room for a full 57-frame window inside their scene; the other
  850 start too late (the CAM_FRONT chain stops at the scene's last keyframe -- verified: no scene
  continues past it).

The emitted index is the input for building a VISTA-clip-matched benchmark set (reference mp4s +
conditioning) so our model can be generated and scored on VISTA's own clips.

Usage:
    python scripts/build_vista_clip_index.py \
        --vista-anno data/OccAny/vista_nuscenes_val_traj.json \
        --dataroot data/nuscenes \
        --our-val-json data/nuscenes_clips/val/nuscenes_clips_val_traj.json \
        --out joli_pipeline/data/vista_val_clip_index.json
    python scripts/build_vista_clip_index.py --self-test [same args, writes nothing]
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

# Our own val clips: 57 frames on a 21-frame stride (extract_nuscenes_cameras.frames_to_clips with
# clip_duration_s=4.75, overlap_s=3.0, fps=12.0). Kept here so --self-test can rebuild them.
OUR_CLIP_FRAMES = 57
OUR_STEP_FRAMES = 21
VISTA_CLIP_FRAMES = 25


def load_tables(dataroot: Path):
    """Raw nuScenes tables, without the devkit (which needs the full dataset laid out locally)."""
    version = dataroot / "v1.0-trainval"
    sd = json.load(open(version / "sample_data.json"))
    sample = {r["token"]: r for r in json.load(open(version / "sample.json"))}
    scenes = json.load(open(version / "scene.json"))
    return sd, sample, scenes


def build_scene_frames(sd, sample, scenes, scene_names):
    """Per scene, the ordered CAM_FRONT frame list -- byte-identical to
    ``extract_nuscenes_cameras.get_scene_cam_frames``: start at the first keyframe, then for each
    keyframe append the non-key sweeps that follow it, and stop at the last keyframe."""
    sd_by_tok = {r["token"]: r for r in sd}
    # The devkit's sample["data"]["CAM_FRONT"] reverse index, rebuilt from the raw tables.
    cam_front_key = {
        r["sample_token"]: r["token"]
        for r in sd
        if r["is_key_frame"] and r["filename"].startswith("samples/CAM_FRONT/")
    }
    by_name = {s["name"]: s for s in scenes}

    out = {}
    for name in scene_names:
        sc = by_name[name]
        frames, smp, last = [], sample[sc["first_sample_token"]], sc["last_sample_token"]
        while True:
            cur = sd_by_tok[cam_front_key[smp["token"]]]
            frames.append(cur)
            nxt = cur["next"]
            while nxt:
                n = sd_by_tok[nxt]
                if n["is_key_frame"]:
                    break
                frames.append(n)
                nxt = n["next"]
            if smp["token"] == last:
                break
            smp = sample[smp["next"]]
        frames.sort(key=lambda f: f["timestamp"])
        out[name] = frames
    return out


def frames_to_clips(frames, clip_frames=OUR_CLIP_FRAMES, step=OUR_STEP_FRAMES):
    clips, start = [], 0
    while start + clip_frames <= len(frames):
        clips.append(frames[start:start + clip_frames])
        start += step
    return clips


def build_index(vista, scene_frames, our_val):
    """One entry per VISTA clip, located in its scene's frame list."""
    pos = {}          # filename -> (scene_name, index in that scene's frame list)
    for name, frames in scene_frames.items():
        for i, f in enumerate(frames):
            pos[f["filename"]] = (name, i)
    our_by_start = {o["frames"][0]: o for o in our_val} if our_val else {}

    rows, per_scene = [], collections.Counter()
    for vidx, clip in enumerate(vista):
        f0 = clip["frames"][0]
        if f0 not in pos:
            raise SystemExit(f"[FATAL] VISTA clip {vidx} starts on a frame absent from the val "
                             f"scene lists: {f0}")
        name, i = pos[f0]
        frames = scene_frames[name][i:i + VISTA_CLIP_FRAMES]
        got = [f["filename"] for f in frames]
        if got != clip["frames"]:
            raise SystemExit(f"[FATAL] VISTA clip {vidx} ({name} @ {i}) is not a contiguous window "
                             f"of the scene sequence.")
        ts = np.asarray([f["timestamp"] for f in frames], dtype=np.int64)
        scene_t0 = scene_frames[name][0]["timestamp"]
        k = per_scene[name]
        per_scene[name] += 1
        ours = our_by_start.get(f0)
        rows.append({
            "stem": f"{name}_vclip{k:03d}",
            "vista_index": vidx,
            "scene_name": name,
            "start_idx": i,
            "scene_num_frames": len(scene_frames[name]),
            "offset_s": round(float(ts[0] - scene_t0) / 1e6, 6),
            "frames": got,
            "timestamps_us": [int(t) for t in ts],
            "duration_s": round(float(ts[-1] - ts[0]) / 1e6, 6),
            "fps_measured": round(float(VISTA_CLIP_FRAMES - 1) / (float(ts[-1] - ts[0]) / 1e6), 4),
            "num_frames_available": len(scene_frames[name]) - i,
            "fits_57": (i + OUR_CLIP_FRAMES) <= len(scene_frames[name]),
            "our_val_stem": (f"{ours['scene_name']}_clip{ours['clip_idx']:03d}" if ours else None),
        })
    return rows


def report(rows):
    n = len(rows)
    scenes = {r["scene_name"] for r in rows}
    per = collections.Counter(r["scene_name"] for r in rows)
    off = np.asarray([r["offset_s"] for r in rows])
    dur = np.asarray([r["duration_s"] for r in rows])
    fits = sum(r["fits_57"] for r in rows)
    shared = sum(r["our_val_stem"] is not None for r in rows)
    dts = np.concatenate([np.diff(np.asarray(r["timestamps_us"], dtype=np.int64)) / 1e6 for r in rows])
    print(f"VISTA val clips              : {n}")
    print(f"  scenes covered             : {len(scenes)}  "
          f"(clips/scene min {min(per.values())} median {int(np.median(list(per.values())))} "
          f"max {max(per.values())})")
    print(f"  offset in scene [s]        : min {off.min():.3f}  median {np.median(off):.3f}  "
          f"max {off.max():.3f}")
    print(f"  clip duration  [s]         : min {dur.min():.3f}  median {np.median(dur):.3f}  "
          f"max {dur.max():.3f}   -> {24 / np.median(dur):.2f} fps over 24 intervals")
    print(f"  frame interval [s]         : "
          + "  ".join(f"{v:.3f}x{c}" for v, c in collections.Counter(np.round(dts, 3)).most_common(4)))
    print(f"  admit a full 57-frame window: {fits} / {n} ({100 * fits / n:.1f} %)")
    print(f"  start on one of our 1348 val clips: {shared}")


def self_test(scene_frames, our_val, rows):
    ok = True
    rebuilt = {}
    for name, frames in scene_frames.items():
        for i, clip in enumerate(frames_to_clips(frames)):
            rebuilt[(name, i)] = [f["filename"] for f in clip]
    bad = sum(1 for o in our_val
              if rebuilt.get((o["scene_name"], o["clip_idx"])) != o["frames"])
    print(f"[self-test] our val clips rebuilt from the scene lists: {len(rebuilt)} "
          f"(expected {len(our_val)}), frame-list mismatches: {bad}")
    ok &= (bad == 0 and len(rebuilt) == len(our_val))

    exact = 0
    our_by_start = {o["frames"][0]: o for o in our_val}
    for r in rows:
        o = our_by_start.get(r["frames"][0])
        if o is not None and o["frames"][:VISTA_CLIP_FRAMES] == r["frames"]:
            exact += 1
    shared = sum(r["our_val_stem"] is not None for r in rows)
    print(f"[self-test] shared clip starts: {shared}; of those, our first 25 frames identical "
          f"to VISTA's list: {exact}")
    ok &= (exact == shared)

    dup = [s for s, c in collections.Counter(r["stem"] for r in rows).items() if c > 1]
    print(f"[self-test] duplicate stems: {len(dup)}")
    ok &= not dup

    print("[self-test]", "PASS" if ok else "FAIL")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vista-anno", type=Path,
                   default=Path("data/OccAny/vista_nuscenes_val_traj.json"),
                   help="VISTA's own nuScenes val annotation (its annos/nuScenes_val.json).")
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes"),
                   help="nuScenes dataroot holding v1.0-trainval/*.json.")
    p.add_argument("--our-val-json", type=Path,
                   default=Path(".") / "data/nuscenes_clips/val/"
                                         "nuscenes_clips_val_traj.json",
                   help="Our own val clip json; fixes the 150 val scenes and enables the rebuild gate.")
    p.add_argument("--out", type=Path, default=None, help="Where to write the index json.")
    p.add_argument("--self-test", action="store_true", help="Run the gates, write nothing.")
    args = p.parse_args()

    vista = json.load(open(args.vista_anno))
    our_val = json.load(open(args.our_val_json))
    val_scenes = sorted({o["scene_name"] for o in our_val})
    print(f"[load] VISTA anno {len(vista)} clips | our val {len(our_val)} clips over "
          f"{len(val_scenes)} scenes", flush=True)

    sd, sample, scenes = load_tables(args.dataroot)
    print(f"[load] nuScenes tables: sample_data {len(sd)}, sample {len(sample)}, scene {len(scenes)}",
          flush=True)
    scene_frames = build_scene_frames(sd, sample, scenes, val_scenes)
    lens = [len(v) for v in scene_frames.values()]
    print(f"[scenes] CAM_FRONT frames per val scene: min {min(lens)} median {int(np.median(lens))} "
          f"max {max(lens)}")

    rows = build_index(vista, scene_frames, our_val)
    report(rows)

    if args.self_test:
        sys.exit(0 if self_test(scene_frames, our_val, rows) else 1)

    if args.out is None:
        p.error("--out is required unless --self-test is given")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(args.out, "w"))
    print(f"[write] {args.out}  ({len(rows)} clips)")


if __name__ == "__main__":
    main()
