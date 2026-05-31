"""Modern, modular ML core for the volcanic-ash classifier.

This package replaces the procedural style of ``backend_pipeline.py`` with
small, focused modules:

  * ``config``        - typed dataclasses describing a training run
  * ``losses``        - soft-CE / focal / label smoothing
  * ``metrics``       - confusion matrix, macro/weighted F1, ECE, Brier
  * ``calibration``   - temperature scaling + per-class threshold tuning
  * ``splits``        - sample-grouped train/val/holdout + group K-fold
  * ``models``        - ``TabularMLP`` / ``HybridResNet18`` (clean nn.Modules)
  * ``data``          - tabular & image datasets + transforms
  * ``trainer``       - one ``Trainer`` for both tabular and image
  * ``predictor``     - ``TabularPredictor`` / ``HybridPredictor`` (TTA + ensemble)

The legacy ``backend_pipeline`` functions still exist as backward-compatible
thin wrappers around this core, so the Qt UI and existing scripts keep
working unchanged.
"""

from __future__ import annotations
