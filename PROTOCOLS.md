# Evaluation protocols

Use a separate generation directory for each checkpoint, dataset, conditioning mode and seed. All clip IDs below refer to the manifests in `joli_pipeline/data`. Use the JoLI backbone, text encoder and sensor geometry for the selected run.

Generate the videos and scans with the [paper generation recipes](PAPER_GENERATION.md).

## RGB and trajectory

| Dataset and split | Generation and scoring |
| --- | --- |
| nuScenes front, 1,348 clips | Generate 57 frames at 12 Hz. Score all 57 against the paired, matched-encoded real clips. Measure the estimated ego trajectory against nuScenes poses. |
| nuScenes VISTA starts, 5,369 clips | Generate 57 frames. Score the first 25 frames against real references at the same starts. Use the short-horizon references in `build_vista_segments.py` for starts close to the scene end. |
| Waymo validation, 400 clips | Use the 400 explicit indices in the 406-candidate Orbis manifest, native camera calibration and interpolated poses. Score 25 and 57 frames. For ADE, extract the 57-frame trajectory with OccAny and compare directly with Waymo poses in metres. |
| OpenDV validation, 5,000 clips | Use the frozen MAD5k clip index, original video times and native MapAnything SE(3) camera trajectories for conditioning JoLI-PAI. Use the optical-camera-consistent geometry and FP16 raxel encoding. Score 25 and 57 frames on the same population. |
| nuScenes Ring150 | Generate all six views for each selected scene, using JoLI-MV step 10,000, guidance 1.5, cross-attention and first-frame CFG. Evaluate 900 view clips. FID uses the first 8, 16, 36 and 57 frames. I3D FVD uses 9, 16, 36 and 57. |

### Published guidance and clip IDs

The joint video-quality, Ring150 and LiDAR generation recipes use 50 Euler steps at scale 1.5, with the caption, first RGB frame and LiDAR-to-RGB attention guided together. The comparison pass uses the negative prompt, re-noises the first RGB latent and disables LiDAR-to-RGB attention. Trajectory conditioning stays active. LiDAR-off inference on the jointly trained checkpoint uses text and first-frame guidance. Use seed 42 and shared clip noise for the published single-seed comparisons. The seed-sensitivity experiment repeats the full nuScenes validation population at seeds 42, 43 and 44.

| Experiment | Exact population |
| --- | --- |
| nuScenes front, depth consistency and seed sensitivity | All 1,348 stems in [the nuScenes validation caption manifest](joli_pipeline/data/nuscenes_val_captions.json). The turns/other split uses the validation labels in [clip_classes.json](joli_pipeline/data/clip_classes.json). |
| nuScenes short horizon | All 5,369 indexed [VISTA starts](joli_pipeline/data/vista_val_clip_index.json), first 25 frames. |
| Waymo video quality | 400 locally supplied indices into the Orbis candidate manifest. Both horizons use the same clips. |
| OpenDV video quality | [5,000 stems](joli_pipeline/data/opendv_val_mad5k_stems.txt) and their [video windows](joli_pipeline/data/opendv_val_mad5k_clip_index.json). |
| Six-camera video quality | [Ring150](joli_pipeline/data/ring150.txt), one synchronized start per scene, six views per start. Pass `--stems_file joli_pipeline/data/ring150.txt` to the MV generator. |
| Counterfactual ADE | The [nuScenes](joli_pipeline/data/turning100/nuscenes/selection.json) and locally supplied Waymo lists each contain 100 specific departures. Each departure contributes five commands. |
| Curvature figure | [Membership of each bin](joli_pipeline/data/curvature_groups.json) over the 1,348 nuScenes clips. The four plotted radius bins contain 685, 261, 102 and 65 clips. The remaining 235 travelled less than 5 m. |
| LiDAR scan and temporal scores | The separate [1,000 scan starts](joli_pipeline/data/lidar1000/mmd_selection.json), [1,000 temporal starts](joli_pipeline/data/lidar1000/temporal_selection.json), and 5,000 forecast starts at [0.5 s](joli_pipeline/data/lidar5000/selection_h05.json) and [2.5 s](joli_pipeline/data/lidar5000/selection_h25.json) identify the raw sweeps. For the 1,000-start horizon curves, frame zero uses the scan manifest. Each subsequent half-second has an exact [stem, decoded frame and target sweep token](joli_pipeline/data/lidar1000/horizon_targets.json.gz). |

The normalized FD denominator uses the [1,348 real training reference clips](joli_pipeline/data/nuscenes_fd_train1348.txt). Encode exactly those stems with `build_vista_segments.py --phase h25enc --enc_src "$CLIPS/train" --enc_stems_file joli_pipeline/data/nuscenes_fd_train1348.txt --enc_out "$CLIPS/matched-train"`. The pooled LiDAR comparison uses the 1,000 MMD starts, with ten distinct sweeps per start. `score_lidar_pooled10.py --prepare-only` records the selected sweep indices and timestamps for the requested interval.

### Reproduce counterfactual ADE

Generate the [five commands per turning start](PAPER_GENERATION.md#counterfactual-trajectories).
Use the same `WORK`, `DATASET` and `MODEL` for scoring. Activate the OccAny environment.

```bash
args=(--dataset "$DATASET" --model "$MODEL" --work "$WORK")
python recipes/turning100.py extract "${args[@]}"
python recipes/turning100.py score "${args[@]}"
```

For MapAnything, add `--extractor mapanything` to both commands.
Each column averages planar error over 57 timestamps and 100 starts. Units are metres.
The final column averages the five commands.

### Build the evaluation populations

Run from the root of JoLI. Use the official Waymo Open Dataset perception v1.4.3 validation TFRecords and install its `waymo_open_dataset.dataset_pb2` Python bindings in the preprocessing environment. The Waymo script reads the TFRecord framing directly. The 400-clip commands require local copies of the JoLI selection, candidate timestamps, captions and clip classes in joli_pipeline/data/. The public source omits those manifests. The [Orbis validation list](https://huggingface.co/lmb-freiburg/Orbis/blob/f92b5da/validation_sets/waymo_val.json) is the upstream source for the candidates. Generation uses JoLI.

```bash
S=joli_pipeline/scripts
D=joli_pipeline/data
python "$S/build_waymo_orbis.py" --selection "$D/waymo_orbis_first400.json" \
    --tfrecord_dir "$WAYMO_RECORDS" --out_root "$WAYMO_CLIPS"
cp "$D/waymo400_captions.json" "$WAYMO_CLIPS/val/dataset.json"

for phase in mp4 json; do
    python "$S/build_opendv_segments.py" --index "$D/opendv_val_mad5k_clip_index.json" \
        --videos-root "$OPENDV_VIDEOS" --out-root "$OPENDV_CLIPS" --which full --phase "$phase"
done
python LTX-Video-Trainer/scripts/caption_videos.py "$OPENDV_CLIPS/val" \
    --output "$OPENDV_CLIPS/val/dataset.json" --captioner-type qwen_25_vl \
    --first-frame-only --extensions mp4 --override \
    --instruction "$(cat "$D/nuscenes_frame0_caption_instruction.txt")"

python "$S/build_vista_segments.py" --phase all --extrapolate \
    --vista_index "$D/vista_val_clip_index.json" --vista_root "$VISTA_CLIPS" \
    --val_root "$CLIPS" --dataroot "$RAW"
cp "$D/vista5369_captions.json" "$VISTA_CLIPS/val/dataset.json"
```

OpenDV has no measured ego poses. `extract_traj_from_generated_mapanything.py` also accepts real source clips with `--filename-suffix ''` and can save the recovered optical poses. `prepare_mad5k_mapanything.py --consistent-camera native` reconstructs the paper's camera and LiDAR geometry from the two pose shards and base manifests. `JOLI_DATA_ROOT` selects the local parent directory for these input trees. Encoders should consume the resulting cam/lidar JSONs. Use `precompute_raxel_latents.py --raxel_scale 50 --save_dtype float16` for the published OpenDV geometry.

For Waymo and OpenDV, use JoLI-PAI step 156,000, guidance 1.5, 50 denoising steps and seed 42. For the joint-model RGB evaluation, keep joint denoising active and pass `--no_lidar_output` to skip LiDAR decoding. For the LiDAR-off comparison, pass `--rgb_only`. Supply the target domain's ray geometry and raxels. A LiDAR grid stub provides the latent dimensions for joint runs which only export RGB.

Generate the [VISTA videos](PAPER_GENERATION.md#nuscenes-vista). Set `GENERATED` to their output directory. Prepare real 25-frame references at the same starts.

```bash
for phase in h25 h25mp4 h25enc; do
    python "$S/build_vista_segments.py" --phase "$phase" --vista_root "$VISTA_CLIPS" \
        --vista_index "$D/vista_val_clip_index.json" --val_root "$CLIPS" --dataroot "$RAW"
done
bash recipes/score_rgb.sh "$GENERATED" "${VISTA_CLIPS}_h25_enc/val" "$METRIC_WEIGHTS" "$RESULTS" vista5369 25
```

### Score RGB

The single-view comparisons report FID and FVD. The nuScenes ablations also use cd-FVD, FDD and the normalized FD score. Trajectory comparisons report average displacement error (ADE) in metres.

Encode the matched real clips with the [reference encoder command](REPRODUCTION.md#run-the-evaluation). Pass the population name and horizon to the scoring script. Each pair gets a separate real-feature cache. The cd-FVD window defaults to 16 frames inside the selected prefix.

```bash
bash recipes/score_rgb.sh "$GENERATED" "$MATCHED_REAL" "$METRIC_WEIGHTS" "$RESULTS" waymo400 25
bash recipes/score_rgb.sh "$GENERATED" "$MATCHED_REAL" "$METRIC_WEIGHTS" "$RESULTS" waymo400 57
```

Use `opendv5000` for OpenDV and `vista5369 25` for the nuScenes short-horizon comparison. The normalized FD used for ablations is the mean of FID, FVD, cd-FVD and FDD after dividing **each distance by its own real train-versus-validation distance**. Both evaluations must use the same cropping, encoding, horizon and feature extractor. For trajectory ablations, use the same clip subset for the requested extractor (OccAny or MapAnything) and for the paired reference.

```bash
python "$S/extract_traj_from_generated.py" --occany-ckpt "$OCCANY_CKPT" \
    --video-dir "$GENERATED" --gt-json "$WAYMO_CLIPS/val/waymo_clips_val_traj.json" \
    --cam-json "$WAYMO_CLIPS/val/waymo_clips_val_cam.json" --scene-name-re 'waymo-\S+' \
    --max-frames 57 --output-json "$RESULTS/poses.json"
python "$S/compute_traj_metrics.py" --gen-json "$RESULTS/poses.json" \
    --gt-json "$WAYMO_CLIPS/val/waymo_clips_val_traj.json" --dim 2 \
    --clip-classes-json "$D/waymo_orbis400_clip_classes.json" --output-txt "$RESULTS/trajectory.txt"
```

For Ring150, `eval_ring6_horizons.py` takes the six-view validation manifests. Run `--phase prepare`, then `match`, then `score` with the same `--root`, `--val`, `--dataroot`, `--generated`, `--weights`, `--cfg-no-first-frame`, `--fid-horizons 8 16 36 57` and `--fvd-horizons 9 16 36 57`.

## LiDAR and RGB–LiDAR consistency

LiDAR starts are anchored to actual nuScenes LiDAR keyframes and have their own manifests. A stem from the ordinary 1,348-window RGB validation set can refer to a different instant. Prepare the keyframe-aligned dataset for the selected manifest before caching its geometry or generating.

| Evaluation | Frozen inputs and implementation |
| --- | --- |
| Distribution at frame 0, 1,000 clips | `data/lidar1000/mmd_selection.json`; `eval_lagen_mmd_jsd.py` exports generated scans and pairs them with raw nuScenes scans. The official LaGen routines return MMD and JSD. |
| Future scans, 5,000 starts | `data/lidar5000/selection_h25.json` for JoLI-LTX and Wan at 2.5 s. `selection_h05.json` for MV at 0.5 s. Generate native durations of 33, 37 and 9 frames, respectively. Each row specifies the exact decoded frame and target sweep. |
| Temporal consistency | `data/lidar1000/temporal_selection.json` and the matching LiDAR metadata drive `compute_lagen_temporal.py`. LiDARCrafter computes CTC (squared metres) and TTCE (metres). This evaluator also needs Open3D and LiDARCrafter's CUDA Chamfer module. |
| Joint depth consistency | `eval_rgb_lidar_depth.py` estimates whole-clip RGB depth with OccAny+, projects the paired generated LiDAR into the camera and reports AbsRel, δ₁ (%), L1 (m) and RMSE (m) over all 57 frames, including frame zero, then equally across clips (the `all_frames` field in `summary.json`). Use `eval_real_rgb_lidar_depth.py` for the real-data reference. |

`build_lagen_eval_set.py`, `build_lagen_temporal_1000.py` and `prepare_ring_lagen_allval.py` build keyframe and six-camera datasets. Generate the same RGB, text, ray and raxel caches as for the model's training set. Set `VAL` to the prepared single-camera or MV validation directory. Use the same LiDAR VAE for encoding and decoding. Initial-LiDAR MV uses `prepare_lagen_forecast.encode_seeds` to encode the first real scan alone, then `--lidar0` to supply those latents to the generator.

```bash
python "$S/eval_lagen_mmd_jsd.py" --manifest "$D/lidar5000/selection_h25.json" \
    --count 5000 --generated_dir "$GENERATED" --dataroot "$RAW"
```

The supplementary horizon curves report MMD and JSD on 1,000 scans per horizon. The paper scales MMD by 10⁴ and JSD by 10².

For temporal scores, use `generate_lidar_benchmark.py` on the **temporal selection** with full 57-frame outputs. Pass its manifest, generation directory and corresponding LiDAR JSON to `compute_lagen_temporal.py` with `--count 1000`. The selection hash and LiDAR metadata digest are checked before scoring.

For comparison with the depth table, multiply the `delta1` fraction in `all_frames` by 100. For depth consistency, run the following phases with identical inputs. One shard suffices for the sequential command.

```bash
for phase in preflight depth score merge; do
    python "$S/eval_rgb_lidar_depth.py" --phase "$phase" --shards 1 --val "$CLIPS/val" \
        --rgb-dir "$GENERATED" --lidar-dir "$GENERATED" --output "$RESULTS/depth" \
        --occany-ckpt "$OCCANY_CKPT" --require-lidar
done
```

## Generation cost

`benchmark_timing.py` measures inference with the real JoLI weights. The generation suite includes JoLI-LTX, its LiDAR-off mode, JoLI-MV and JoLI-Wan. Use the named output directories from the configs beneath `--weights-root`. Report generation time, peak GPU memory (GiB) and total generation TFLOPs. Use an A100 40 GB for the paper timing comparison. For full pipeline FLOPs, set `PIPELINE_FLOPS_DIR` and run the complete generation suite at 50 steps.

```bash
python "$S/benchmark_timing.py" --suite generation --data-root "$DATA" --nuscenes-root "$RAW" \
    --weights-root "$RUNS" --steps 50 --guidance 1.5 --out "$RESULTS/timing"
```

## External evaluators

Choose your metric in the [external repository setup guide](REPRODUCTION.md#which-external-repositories-do-i-need) for the corresponding clone and setup commands.

- OccAny+ reconstruction uses `occany_plus_recon_1B.pth`. The inference, trajectory and checkpoint-loading modules match the upstream files at revision `13d79e51dd42111171c10fd8d9bc4b9de296d06b`. [OccAny](https://github.com/valeoai/OccAny)
- The alternative trajectory estimator uses the MapAnything package and the `facebook/map-anything` model. The project checkout used revision `3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9`. [MapAnything](https://github.com/facebookresearch/map-anything)
- LaGen and LiDARCrafter setup commands are in the [evaluator setup guide](REPRODUCTION.md#which-external-repositories-do-i-need). Detector weights, the Waymo data bindings and camera datasets are distributed by their respective projects.
