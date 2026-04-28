"""ML backend modules."""

from .backend_pipeline import (
    build_ml_dataset_from_classifications,
    build_ml_dataset_from_labeled_images,
    build_ml_dataset_from_volcash_metadata,
    predict_classes_from_checkpoint,
    train_classifier_from_dataset,
)
from .interpretability import (
    compute_gradcam,
    compute_saliency_map,
    explain_grain_from_mask,
    save_interpretability_figure,
)
from .model_fetch import ensure_default_model

__all__ = [
    "build_ml_dataset_from_classifications",
    "build_ml_dataset_from_labeled_images",
    "build_ml_dataset_from_volcash_metadata",
    "compute_gradcam",
    "compute_saliency_map",
    "ensure_default_model",
    "explain_grain_from_mask",
    "predict_classes_from_checkpoint",
    "save_interpretability_figure",
    "train_classifier_from_dataset",
]
