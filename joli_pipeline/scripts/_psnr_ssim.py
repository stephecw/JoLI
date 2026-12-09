"""PSNR / SSIM accumulator used inside the generate_val_*.py scripts.

Computes metrics directly on the pipeline output (before MP4 encoding) against
a GT video decoded and resized with the same LANCZOS per-frame transform the
datasets apply to the first frame — so gen and gt are byte-aligned on the
same pixel grid, and we skip the lossy libx264 round-trip.

Two scopes are reported per clip:
  - *_all       : metrics over all T frames.
  - *_gen_only  : metrics over frames 1..T-1 only (frame 0 is the conditioned
                  input frame, trivially well-reconstructed).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure


_STEM_RE = re.compile(r"^(scene-\d+)_clip(\d+)$")


def _gen_frames_to_tensor(frames: Sequence[Image.Image],
                          device: torch.device,
                          target_size: tuple[int, int]) -> torch.Tensor:
    """List[PIL] -> (T, 3, H, W) float32 in [0, 1] on device.

    Asserts that gen frames already match (W, H) — the pipeline produces at
    exactly args.width / args.height, no resize required on the gen side.
    Forces float32 regardless of upstream dtype.
    """
    W, H = target_size
    arrs = []
    for f in frames:
        if f.size != (W, H):
            raise ValueError(
                f"gen frame size {f.size} != target {(W, H)} — pipeline "
                "should already produce at args.width/args.height."
            )
        arrs.append(np.asarray(f.convert("RGB"), dtype=np.uint8))
    t = torch.from_numpy(np.stack(arrs)).to(device, non_blocking=True)
    return t.permute(0, 3, 1, 2).contiguous().float().div_(255.0)


def _gt_video_to_tensor(gt_path: Path,
                        target_size: tuple[int, int],
                        device: torch.device) -> torch.Tensor:
    """Decode gt_path -> per-frame LANCZOS resize to target -> (T,3,H,W) f32.

    The per-frame PIL.Image.resize((W, H), LANCZOS) is identical to the
    dataset's first-frame transform, so gen and gt land on the same grid.
    """
    from decord import VideoReader, cpu

    W, H = target_size
    vr = VideoReader(str(gt_path), ctx=cpu(0))
    frames_u8 = vr.get_batch(list(range(len(vr)))).asnumpy()  # (T, H0, W0, 3)
    out = np.empty((frames_u8.shape[0], H, W, 3), dtype=np.uint8)
    for i in range(frames_u8.shape[0]):
        img = Image.fromarray(frames_u8[i]).resize((W, H), Image.LANCZOS)
        out[i] = np.asarray(img, dtype=np.uint8)
    t = torch.from_numpy(out).to(device, non_blocking=True)
    return t.permute(0, 3, 1, 2).contiguous().float().div_(255.0)


@torch.no_grad()
def _per_frame_psnr_ssim(gen: torch.Tensor, gt: torch.Tensor,
                         ssim: StructuralSimilarityIndexMeasure
                         ) -> tuple[np.ndarray, np.ndarray]:
    """gen, gt: (T, 3, H, W) float32 in [0, 1] on the same device -> two (T,).

    Both metrics score each frame independently — PSNR reduces within a frame,
    and SSIM is a 2D convolution with a fixed data_range — so a frame subset
    can be scored by slicing these arrays instead of re-running the metric.
    """
    mse = ((gen - gt) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-12)
    psnr = 10.0 * torch.log10(1.0 / mse)  # (T,)
    ssim.reset()
    ssim_per_frame = ssim(gen, gt)  # (T,)
    return (psnr.detach().cpu().numpy(),
            ssim_per_frame.detach().cpu().numpy())


def _summarize(psnr_np: np.ndarray, ssim_np: np.ndarray) -> dict:
    return {
        "psnr_mean": float(psnr_np.mean()),
        "psnr_median": float(np.median(psnr_np)),
        "ssim_mean": float(ssim_np.mean()),
        "ssim_median": float(np.median(ssim_np)),
    }


class PSNRSSIMAccumulator:
    """Accumulates per-clip PSNR/SSIM over the generation loop, then writes a
    summary block to results_path on finalize()."""

    def __init__(self,
                 target_width: int,
                 target_height: int,
                 device: torch.device,
                 run_name: str,
                 gen_dir: Path,
                 results_path: Path,
                 clip_classes_json: Optional[Path],
                 split: str):
        self.W = int(target_width)
        self.H = int(target_height)
        self.device = device
        self.run_name = run_name
        self.gen_dir = Path(gen_dir)
        self.results_path = Path(results_path)
        self.clip_classes_json = (Path(clip_classes_json)
                                  if clip_classes_json else None)
        self.split = split

        self._ssim = StructuralSimilarityIndexMeasure(
            data_range=1.0, reduction="none"
        ).to(device)
        self._records: list[dict] = []
        self._failed: list[tuple[str, str]] = []

    @torch.no_grad()
    def update(self,
               stems: Sequence[str],
               gen_frames_list: Sequence[Sequence[Image.Image]],
               gt_paths: Sequence[Path]) -> None:
        assert len(stems) == len(gen_frames_list) == len(gt_paths), \
            f"length mismatch: {len(stems)}, {len(gen_frames_list)}, {len(gt_paths)}"
        for stem, frames, gt_path in zip(stems, gen_frames_list, gt_paths):
            try:
                self._update_one(stem, frames, Path(gt_path))
            except Exception as e:
                self._failed.append((str(stem), repr(e)))

    def _update_one(self, stem: str, frames: Sequence[Image.Image],
                    gt_path: Path) -> None:
        if not gt_path.is_file():
            self._failed.append((stem, f"missing GT: {gt_path}"))
            return

        gen = _gen_frames_to_tensor(frames, self.device, (self.W, self.H))
        gt = _gt_video_to_tensor(gt_path, (self.W, self.H), self.device)

        T = min(gen.shape[0], gt.shape[0])
        gen = gen[:T]
        gt = gt[:T]

        rec = {"stem": stem, "T": int(T)}
        psnr_np, ssim_np = _per_frame_psnr_ssim(gen, gt, self._ssim)
        all_scores = _summarize(psnr_np, ssim_np)
        rec.update({f"{k}_all": v for k, v in all_scores.items()})

        if T > 1:
            go = _summarize(psnr_np[1:], ssim_np[1:])
            rec.update({f"{k}_gen_only": v for k, v in go.items()})
        else:
            for k in ("psnr_mean", "psnr_median", "ssim_mean", "ssim_median"):
                rec[f"{k}_gen_only"] = float("nan")

        self._records.append(rec)

    # ------------------------------------------------------------------
    # finalize / summary writing
    # ------------------------------------------------------------------

    def _load_subgroups(self) -> Optional[dict[str, str]]:
        if self.clip_classes_json is None or not self.clip_classes_json.is_file():
            return None
        with open(self.clip_classes_json) as f:
            data = json.load(f)
        mapping = data.get("by_split", {}).get(self.split, {})
        return mapping or None

    @staticmethod
    def _stem_key(rec: dict) -> str:
        # Records use the dataset's stem as-is. clip_classes.json keys are of
        # the form "scene-XXXX_clipNNN" (zero-padded clip idx). Normalize.
        stem = rec["stem"]
        m = _STEM_RE.match(stem)
        if m:
            return f"{m.group(1)}_clip{int(m.group(2)):03d}"
        return stem

    @staticmethod
    def _agg(records: list[dict], key: str) -> tuple[float, float, int]:
        """Returns (mean, median, n) over non-NaN entries for records[key]."""
        vals = np.asarray([r[key] for r in records], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if valid.size == 0:
            return float("nan"), float("nan"), 0
        return float(valid.mean()), float(np.median(valid)), int(valid.size)

    def _format_subgroup(self, label: str, records: list[dict]) -> str:
        if not records:
            return f"\nPSNR/SSIM [{label}]  n=0 (skipped)\n"
        n = len(records)
        psnr_all_m, psnr_all_med, _ = self._agg(records, "psnr_mean_all")
        psnr_go_m, psnr_go_med, n_go = self._agg(records, "psnr_mean_gen_only")
        ssim_all_m, ssim_all_med, _ = self._agg(records, "ssim_mean_all")
        ssim_go_m, ssim_go_med, _ = self._agg(records, "ssim_mean_gen_only")
        return (
            f"\nPSNR/SSIM [{label}]  n={n}\n"
            f"  PSNR (all)        mean = {psnr_all_m:.4f} dB   "
            f"median = {psnr_all_med:.4f} dB\n"
            f"  PSNR (gen-only)   mean = {psnr_go_m:.4f} dB   "
            f"median = {psnr_go_med:.4f} dB   (n={n_go})\n"
            f"  SSIM (all)        mean = {ssim_all_m:.4f}      "
            f"median = {ssim_all_med:.4f}\n"
            f"  SSIM (gen-only)   mean = {ssim_go_m:.4f}      "
            f"median = {ssim_go_med:.4f}\n"
        )

    def finalize(self) -> None:
        if not self._records:
            print(f"[PSNR/SSIM] no records to write (failed={len(self._failed)})")
            return

        Ts = np.asarray([r["T"] for r in self._records])
        T_used = (f"{int(Ts.min())}..{int(Ts.max())}"
                  if Ts.min() != Ts.max() else str(int(Ts[0])))

        header = (
            "==============================================\n"
            f" Video metrics (in-pipeline) for: {self.run_name}\n"
            f" Gen dir: {self.gen_dir}\n"
            f" Clips:   processed={len(self._records)} "
            f"failed={len(self._failed)}\n"
            f" T used:  {T_used}\n"
            f" Date:    {datetime.now().isoformat(timespec='seconds')}\n"
            "==============================================\n"
        )

        subgroups: list[tuple[str, list[dict]]] = [("global", self._records)]
        mapping = self._load_subgroups()
        if mapping is not None:
            turn_set = {k for k, v in mapping.items()
                        if v in ("turn_left", "turn_right")}
            turns, other = [], []
            unclassified = []
            for r in self._records:
                key = self._stem_key(r)
                if key not in mapping:
                    unclassified.append(key)
                elif key in turn_set:
                    turns.append(r)
                else:
                    other.append(r)
            if unclassified:
                print(f"[PSNR/SSIM] {len(unclassified)} clip(s) absent from "
                      f"clip-classes-json[{self.split}] (e.g. "
                      f"{unclassified[:3]}); counted in 'global' only.")
            subgroups += [("turns", turns), ("other", other)]
        elif self.clip_classes_json is not None:
            print(f"[PSNR/SSIM] clip-classes-json not found at "
                  f"{self.clip_classes_json}; skipping subgroup breakdown.")

        body = "".join(self._format_subgroup(lbl, recs)
                       for lbl, recs in subgroups)
        summary = header + body
        if self._failed:
            summary += "\nFailed clips:\n"
            for stem, err in self._failed:
                summary += f"  {stem}: {err}\n"

        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        if self.results_path.is_file():
            # Strip any prior in-pipeline PSNR/SSIM block so re-runs don't
            # accumulate stale copies. Anything else (FID/FVD section from
            # compute_fvd.sh) is preserved.
            prior = self.results_path.read_text()
            kept = self._strip_in_pipeline_block(prior).rstrip("\n")
            new_content = (kept + "\n\n" + summary) if kept else summary
            self.results_path.write_text(new_content)
            verb = ("Replaced prior PSNR/SSIM block in"
                    if kept != prior.rstrip("\n") else "Appended PSNR/SSIM summary to")
        else:
            self.results_path.write_text(summary)
            verb = "Wrote PSNR/SSIM summary to"
        print(summary)
        print(f"{verb} {self.results_path}")

    @staticmethod
    def _strip_in_pipeline_block(text: str) -> str:
        """Remove any `==... / Video metrics (in-pipeline) for: .../ ==...` block
        (and its body, until EOF or the next top-level header bar that starts a
        different section)."""
        BAR = "=" * 46
        MARKER = "Video metrics (in-pipeline) for:"
        lines = text.splitlines(keepends=True)
        out: list[str] = []
        i, n = 0, len(lines)
        while i < n:
            if (lines[i].rstrip() == BAR
                    and i + 1 < n
                    and lines[i + 1].lstrip().startswith(MARKER)):
                # Skip header (BAR + title-lines + closing BAR)
                i += 1
                while i < n and lines[i].rstrip() != BAR:
                    i += 1
                if i < n:
                    i += 1  # skip closing BAR
                # Skip body until EOF or next non-in-pipeline section bar.
                while i < n:
                    if (lines[i].rstrip() == BAR
                            and i + 1 < n
                            and not lines[i + 1].lstrip().startswith(MARKER)):
                        break
                    i += 1
            else:
                out.append(lines[i])
                i += 1
        return "".join(out)
