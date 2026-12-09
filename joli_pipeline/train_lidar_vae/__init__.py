"""Dedicated LiDAR range-image VAE fine-tune (full enc+dec of LTX 0.9.5).

See ``train.py`` for the Accelerate loop, ``losses.py`` for the validity-aware
loss (masked L1 + BCEWithLogits + tiny KL), ``dataset.py`` for the on-the-fly
range-image dataset, and ``eval_utils.py`` for the validation metrics
(mask P/R/F1, chamfer, logit histogram, temporal + seam coherence).
"""
