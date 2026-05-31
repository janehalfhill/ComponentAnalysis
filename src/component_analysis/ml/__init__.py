"""ML backend.

Public API surface for the rest of the app:

* High-level training / inference (``train_classifier_from_csv`` etc.) lives
  in :mod:`backend_pipeline` for backward compatibility, but is now a thin
  layer over :mod:`component_analysis.ml.core` (see that package for the
  new modular building blocks: ``Trainer``, ``TabularPredictor``,
  ``HybridPredictor``, ``fit_temperature``, ``fit_per_class_thresholds``,
  ``grouped_split``, ``grouped_kfold``, ``build_tabular_mlp``,
  ``build_hybrid_resnet18``, etc.).
* Artifact I/O lives in :mod:`artifact`.
* Ensemble training / inference lives in :mod:`ensemble`.
"""

from .artifact import (
    LoadedArtifact,
    load_hybrid_resnet,
    load_tabular_mlp,
    save_hybrid_resnet,
    save_tabular_mlp,
)
from .backend_pipeline import (
    build_csv_dataset_from_volcash,
    build_ml_dataset_from_classifications,
    build_ml_dataset_from_labeled_images,
    build_ml_dataset_from_volcash_metadata,
    predict_classes_from_checkpoint,
    predict_from_csv_features,
    train_classifier_from_csv,
    train_classifier_from_dataset,
)
from .core.calibration import (
    apply_temperature,
    fit_per_class_thresholds,
    fit_temperature,
)
from .core.metrics import (
    brier_score,
    build_confusion,
    expected_calibration_error,
    report_from_confusion,
)
from .core.predictor import HybridPredictor, TabularPredictor
from .core.splits import grouped_kfold, grouped_split
from .ensemble import (
    LoadedEnsemble,
    load_ensemble,
    predict_ensemble_csv,
    train_ensemble_csv,
)
from .interpretability import (
    compute_gradcam,
    compute_saliency_map,
    explain_grain_from_mask,
    save_interpretability_figure,
)
from .model_fetch import ensure_default_model
from .training_utils import (
    ModelEMA,
    cosine_schedule_with_warmup,
    mixup_batch,
    soft_cross_entropy,
)

__all__ = [
    # ---- artifact ----
    "LoadedArtifact",
    "LoadedEnsemble",
    "ModelEMA",
    "load_ensemble",
    "load_hybrid_resnet",
    "load_tabular_mlp",
    "save_hybrid_resnet",
    "save_tabular_mlp",
    # ---- core building blocks ----
    "HybridPredictor",
    "TabularPredictor",
    "apply_temperature",
    "brier_score",
    "build_confusion",
    "expected_calibration_error",
    "fit_per_class_thresholds",
    "fit_temperature",
    "grouped_kfold",
    "grouped_split",
    "report_from_confusion",
    # ---- training-time helpers ----
    "cosine_schedule_with_warmup",
    "mixup_batch",
    "soft_cross_entropy",
    # ---- high-level entry points ----
    "build_csv_dataset_from_volcash",
    "build_ml_dataset_from_classifications",
    "build_ml_dataset_from_labeled_images",
    "build_ml_dataset_from_volcash_metadata",
    "compute_gradcam",
    "compute_saliency_map",
    "ensure_default_model",
    "explain_grain_from_mask",
    "predict_classes_from_checkpoint",
    "predict_ensemble_csv",
    "predict_from_csv_features",
    "save_interpretability_figure",
    "train_classifier_from_csv",
    "train_classifier_from_dataset",
    "train_ensemble_csv",
]
