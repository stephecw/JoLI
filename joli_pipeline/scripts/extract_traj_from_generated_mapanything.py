"""Extract ego trajectories from videos with MapAnything (``facebook/map-anything``).

Sibling of ``extract_traj_from_generated.py`` (OccAny+) and ``extract_traj_from_generated_vggt.py``.
MapAnything is the estimator MAD uses for its control evaluation
(``MAD/evaluation/trajectory_extraction.py``, ``--model-id facebook/map-anything``).

Metric by construction: the model regresses normalised geometry plus a metric scale factor, and the
camera translations it returns are multiplied by that factor
(``map-anything/mapanything/models/mapanything/model.py``: ``cam_trans * scale_final_output``).
Images only, no intrinsics given (as in MAD). Every frame of a clip goes through ONE forward pass
(MapAnything has no ~100 m reach like OccAny+, so no windows). Preprocessing is MapAnything's own
(``load_images``: closest aspect ratio of the 518 set, LANCZOS resize, centre crop, DINOv2
normalisation), applied to decoded frames instead of image files.

Output: one JSON with the schema of ``extract_traj_from_generated.py`` (``build_entry``), plus
``traj_source``, ``metric_scaling_factor``, and with the flags ``intrinsics_work``/``work_hw``
(``--write-intrinsics``) and ``c2w_mapanything`` (``--save-c2w``, camera -> first camera, OpenCV axes).

Runs in ``the MapAnything environment``.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from extract_traj_from_generated import (  # noqa: E402
    DEFAULT_SCENE_NAME_RE,
    _MiniNusc,
    _get_cam_front_to_ego,
    build_entry,
    build_video_name_re,
    load_cam_extrinsics,
    load_gt_index,
    parse_video_name,
    prefetch,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEFAULT_MODEL_ID = "facebook/map-anything"
DEFAULT_GT_JSON = "data/nuscenes_clips/val/nuscenes_clips_val_traj.json"
NORM_TYPE = "dinov2"


def decode_uint8(mp4_path: Path, max_frames: int | None) -> np.ndarray:
    """(T, H, W, 3) uint8; the cap is applied at decode time, as in the OccAny+ extractor."""
    vr = VideoReader(str(mp4_path), ctx=cpu(0))
    n = len(vr) if max_frames is None else min(len(vr), max_frames)
    return vr.get_batch(list(range(n))).asnumpy()


def preprocess(frames: np.ndarray, resolution_set: int = 518) -> torch.Tensor:
    """MapAnything's ``load_images`` on decoded frames -> (T, 3, h, w) normalised float tensor."""
    import torchvision.transforms as tvf
    from mapanything.utils.cropping import crop_resize_if_necessary
    from mapanything.utils.image import find_closest_aspect_ratio
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

    H, W = frames.shape[1:3]
    target_wh = find_closest_aspect_ratio(W / H, resolution_set)
    norm = IMAGE_NORMALIZATION_DICT[NORM_TYPE]
    to_t = tvf.Compose([tvf.ToTensor(), tvf.Normalize(mean=norm.mean, std=norm.std)])
    return torch.stack([to_t(crop_resize_if_necessary(f, resolution=target_wh)[0]) for f in frames])


def recover_intrinsics_on_cpu(ray_directions, use_geometric_calculation=False):
    """Same upstream pinhole fit on CPU; avoids creating a CUDA solver handle.

    This only changes derived K, never the network, camera poses, or metric scale.
    Keep the patch local to this extractor's pre-Ampere inference call.
    """
    from mapanything.utils.geometry import recover_pinhole_intrinsics_from_ray_directions
    with torch.autocast(device_type='cpu', enabled=False):
        intrinsics = recover_pinhole_intrinsics_from_ray_directions(
            ray_directions.detach().to(device='cpu', dtype=torch.float32),
            use_geometric_calculation=use_geometric_calculation)
    if not torch.isfinite(intrinsics).all():
        raise FloatingPointError('Non-finite MapAnything CPU intrinsics')
    return intrinsics.to(ray_directions.device)


def infer_clips(model, batch: torch.Tensor, args) -> dict:
    """batch (B, T, 3, h, w) -> c2w (B, T, 4, 4), scale (B,), K (B, T, 3, 3), all numpy float64.

    One view per frame, the B clips riding along the batch dimension of every view."""
    B, T = batch.shape[:2]
    views = [{"img": batch[:, t].to(args.device), "data_norm_type": [NORM_TYPE] * B} for t in range(T)]
    from contextlib import nullcontext
    from unittest.mock import patch
    cpu_intrinsics = args.device.type == 'cuda' and torch.cuda.get_device_capability(args.device)[0] < 8
    context = (patch('mapanything.utils.inference.recover_pinhole_intrinsics_from_ray_directions',
                     recover_intrinsics_on_cpu) if cpu_intrinsics else nullcontext())
    with context:
        preds = model.infer(views, memory_efficient_inference=True, minibatch_size=args.minibatch_size,
                            use_amp=args.amp_dtype != "fp32", amp_dtype=args.amp_dtype,
                            apply_mask=False, mask_edges=False)
    c2w = torch.stack([p["camera_poses"] for p in preds], dim=1).double().cpu().numpy()
    K = torch.stack([p["intrinsics"] for p in preds], dim=1).double().cpu().numpy()
    scale = preds[0]["metric_scaling_factor"].reshape(B).double().cpu().numpy()
    return {"c2w": c2w, "K": K, "scale": scale}


def relative_to_first(c2w: np.ndarray) -> np.ndarray:
    return np.linalg.inv(c2w[0]) @ c2w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video-dir", type=str, required=False)
    p.add_argument("--output-json", type=str, required=False)
    p.add_argument("--gt-json", type=str, default=DEFAULT_GT_JSON)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                   help="HF id (weights read from $HF_HOME; the CC-BY-NC model is MAD's)")
    p.add_argument("--resolution-set", type=int, default=518)
    p.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--minibatch-size", type=int, default=None,
                   help="MapAnything memory-efficient dense-head minibatch (None = sized on free memory)")
    p.add_argument("--batch-size", type=int, default=1,
                   help="clips per forward pass (identical T required, true for a fixed-length clip set)")
    p.add_argument("--prefetch-workers", type=int, default=2)
    p.add_argument("--prefetch-lookahead", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-videos", type=int, default=-1)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--dataroot", type=str, default="data/nuscenes",
                   help="nuScenes dataroot for CAM_FRONT->ego; ignored with --cam-json")
    p.add_argument("--nuscenes-version", type=str, default="v1.0-trainval")
    p.add_argument("--cam-json", type=str, default=None,
                   help="per-clip T_ego_cam (e.g. the identity one of jobs/fix_opendv_traj.sh for OpenDV)")
    p.add_argument("--scene-name-re", type=str, default=DEFAULT_SCENE_NAME_RE)
    p.add_argument("--filename-suffix", type=str, default="_generated")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--gen-fps", type=float, default=None)
    p.add_argument("--stems-file", type=str, default=None)
    p.add_argument("--write-intrinsics", action="store_true",
                   help="store the per-clip mean of MapAnything's recovered pinhole K (intrinsics_work, "
                        "at work_hw)")
    p.add_argument("--save-c2w", action="store_true",
                   help="store c2w_mapanything (camera -> first camera, OpenCV axes, metric)")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.video_dir or not args.output_json:
        p.error("--video-dir and --output-json are required")

    video_dir = Path(args.video_dir).expanduser()
    output_json = Path(args.output_json).expanduser()
    gt_index = load_gt_index(Path(args.gt_json).expanduser())
    print(f"GT entries: {len(gt_index)}")

    video_name_re = build_video_name_re(args.filename_suffix, args.scene_name_re)
    videos = sorted(video_dir.glob(f"*{args.filename_suffix}.mp4"))
    if args.stems_file:
        keep = {ln.strip() for ln in open(Path(args.stems_file).expanduser())
                if ln.strip() and not ln.startswith("#")}
        videos = [v for v in videos if (k := parse_video_name(v, video_name_re)) is not None
                  and f"{k[0]}_clip{k[1]:03d}" in keep]
        print(f"--stems-file: {len(videos)} videos of the {len(keep)} listed stems")
    if args.num_shards > 1:
        videos = [v for i, v in enumerate(videos) if i % args.num_shards == args.shard_id]
        print(f"[shard {args.shard_id}/{args.num_shards}] {len(videos)} videos on this shard")
    jobs, n_bad, n_nogt = [], 0, 0
    for vp in videos:
        key = parse_video_name(vp, video_name_re)
        if key is None:
            n_bad += 1
            continue
        if key not in gt_index:
            n_nogt += 1
            continue
        jobs.append((vp, gt_index[key]))
    if args.max_videos > 0:
        jobs = jobs[:args.max_videos]
    print(f"Videos to process: {len(jobs)} (skipped: {n_nogt} no-GT, {n_bad} bad-name)")

    if args.cam_json:
        cam_ext = load_cam_extrinsics(Path(args.cam_json).expanduser())
        missing = [k for _, gt in jobs if (k := (gt["scene_name"], int(gt["clip_idx"]))) not in cam_ext]
        if missing:
            p.error(f"--cam-json has no T_ego_cam for {len(missing)} clip(s), e.g. {missing[:3]}")
        ego_cam = lambda gt: cam_ext[(gt["scene_name"], int(gt["clip_idx"]))]  # noqa: E731
    else:
        nusc, cache = _MiniNusc(dataroot=args.dataroot, version=args.nuscenes_version), {}
        ego_cam = lambda gt: _get_cam_front_to_ego(nusc, gt["scene_name"], cache)  # noqa: E731

    args.device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    # Volta (viper's V100S, sm70): torch.cuda.is_bf16_supported() says yes (emulation), so MapAnything keeps
    # bf16, and SDPA then has no memory-efficient kernel and falls back to the math one, which materialises
    # the whole 57-view attention (176 GiB asked, errors.md 2026-09-11). fp16 is MapAnything's own fallback.
    if (args.device.type == "cuda" and args.amp_dtype == "bf16"
            and torch.cuda.get_device_capability(args.device)[0] < 8):
        print(f"[amp] {torch.cuda.get_device_name(args.device)} has no native bf16 -> fp16", flush=True)
        args.amp_dtype = "fp16"
    if args.device.type == "cuda" and torch.cuda.get_device_capability(args.device)[0] < 8 and args.minibatch_size is None:
        args.minibatch_size = 1  # dense heads only; keep the full 57-view transformer context
    if args.device.type == "cuda" and torch.cuda.get_device_capability(args.device)[0] < 8:
        print('[postprocess] recover pinhole intrinsics on CPU (pre-Ampere)', flush=True)
    from mapanything.models import MapAnything
    print(f"[mapanything] loading {args.model_id} on {args.device}", flush=True)
    model = MapAnything.from_pretrained(args.model_id).to(args.device).eval()

    bsz = max(1, args.batch_size)
    chunks = [jobs[i:i + bsz] for i in range(0, len(jobs), bsz)]

    def load_chunk(chunk):
        return [(vp, gt, preprocess(decode_uint8(vp, args.max_frames), args.resolution_set))
                for vp, gt in chunk]

    results = []
    with torch.inference_mode():
        for _, fut in tqdm(prefetch(chunks, load_chunk, lookahead=args.prefetch_lookahead,
                                    workers=args.prefetch_workers),
                           total=len(chunks), dynamic_ncols=True, desc="MapAnything"):
            decoded = fut.result()
            groups = ([decoded] if len({d[2].shape for d in decoded}) == 1
                      else [[d] for d in decoded])          # unequal lengths: one clip per pass
            for grp in groups:
                out = infer_clips(model, torch.stack([d[2] for d in grp]), args)
                if not (np.isfinite(out["c2w"]).all() and np.isfinite(out["scale"]).all()):
                    # fp16 overflow (the Volta path above): redo this pass in fp32
                    print(f"[amp] non-finite poses in {[d[0].name for d in grp]} -> redone in fp32", flush=True)
                    amp, args.amp_dtype = args.amp_dtype, "fp32"
                    out = infer_clips(model, torch.stack([d[2] for d in grp]), args)
                    out["amp"] = "fp32"
                    args.amp_dtype = amp
                for b, (vp, gt, frames) in enumerate(grp):
                    T = frames.shape[0]
                    entry = build_entry(gt, out["c2w"][b], T, ego_cam(gt), args.gen_fps)
                    entry["traj_source"] = f"mapanything:{args.model_id}"
                    entry["metric_scaling_factor"] = float(out["scale"][b])
                    entry["amp_dtype"] = out.get("amp", args.amp_dtype)
                    if args.write_intrinsics:
                        entry["intrinsics_work"] = out["K"][b].mean(axis=0).tolist()
                        entry["intrinsics_work_std"] = out["K"][b].std(axis=0)[[0, 1], [0, 1]].tolist()
                        entry["work_hw"] = [int(frames.shape[-2]), int(frames.shape[-1])]
                    if args.save_c2w:
                        entry["c2w_mapanything"] = np.round(relative_to_first(out["c2w"][b]), 6).tolist()
                    results.append(entry)
            if args.device.type == "cuda":
                if len(results) <= bsz or len(results) % 100 == 0:
                    print(f"[memory] peak allocated {torch.cuda.max_memory_allocated(args.device)/2**30:.2f} GiB; "
                          f"reserved {torch.cuda.max_memory_reserved(args.device)/2**30:.2f} GiB", flush=True)
                torch.cuda.empty_cache()

    output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_json.with_name(output_json.name + ".tmp")
    json.dump(results, open(tmp, "w"))
    tmp.replace(output_json)
    print(f"\nWrote {len(results)} trajectories to {output_json}")


def _self_test():
    """CPU gate without the model: preprocessing sizes and the pose bookkeeping."""
    rng = np.random.default_rng(0)
    for H, W, want in [(704, 1280, (294, 518)), (900, 1600, (294, 518)), (448, 768, (294, 518))]:
        x = preprocess(rng.integers(0, 255, (3, H, W, 3), dtype=np.uint8))
        assert tuple(x.shape) == (3, 3) + want, (H, W, x.shape)
        assert abs(float(x.mean())) < 1.0          # normalised, not 0..255
    # straight drive along the camera z axis at 10 m/s, 12 fps, identity extrinsic
    T = 13
    c2w = np.tile(np.eye(4), (T, 1, 1))
    c2w[:, 2, 3] = np.arange(T) * 10.0 / 12.0
    world = np.eye(4)
    world[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)   # arbitrary world frame
    world[:3, 3] = [5.0, -2.0, 1.0]
    rel = relative_to_first(world @ c2w)
    assert np.allclose(rel, c2w, atol=1e-9)
    gt = {"frames": list(range(T)), "timestamps_us": list(range(T)), "dt_from_start_s": [k / 12 for k in range(T)],
          "scene_name": "scene-9999", "clip_idx": 0, "mp4": "x.mp4", "traj_convention": "test"}
    e = build_entry(gt, world @ c2w, T, np.eye(4))
    xyz = np.asarray(e["traj_xyz_ego"])
    assert np.allclose(xyz[:, 2], np.arange(T) * 10.0 / 12.0) and np.allclose(xyz[:, :2], 0)
    print("[self-test] OK")


if __name__ == "__main__":
    main()
