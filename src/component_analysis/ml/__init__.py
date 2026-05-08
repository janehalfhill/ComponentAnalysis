"""ML backend modules."""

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
    "LoadedArtifact",
    "LoadedEnsemble",
    "ModelEMA",
    "build_csv_dataset_from_volcash",
    "build_ml_dataset_from_classifications",
    "build_ml_dataset_from_labeled_images",
    "build_ml_dataset_from_volcash_metadata",
    "compute_gradcam",
    "compute_saliency_map",
    "cosine_schedule_with_warmup",
    "ensure_default_model",
    "explain_grain_from_mask",
    "load_ensemble",
    "load_hybrid_resnet",
    "load_tabular_mlp",
    "mixup_batch",
    "predict_classes_from_checkpoint",
    "predict_ensemble_csv",
    "predict_from_csv_features",
    "save_hybrid_resnet",
    "save_interpretability_figure",
    "save_tabular_mlp",
    "soft_cross_entropy",
    "train_classifier_from_csv",
    "train_classifier_from_dataset",
    "train_ensemble_csv",
]
