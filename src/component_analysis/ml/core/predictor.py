"""Inference façade: load any artifact, get predictions.

This replaces several copy-pasted inference paths in ``backend_pipeline.py``
with two small classes:

* :class:`TabularPredictor` — load a tabular artifact (or ensemble), apply
  feature standardisation + temperature + per-class thresholds, return
  classes/probabilities.
* :class:`HybridPredictor` — same, for the hybrid ResNet18 image+morph
  model. Also supports test-time augmentation.

Both classes expose ``.classes`` and ``.predict(...)`` so the calling code
in the Qt UI doesn't need to know whether it has a single model or an
ensemble loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

from ..artifact import LoadedArtifact, load_hybrid_resnet, load_tabular_mlp
from ..ensemble import LoadedEnsemble, load_ensemble
from .calibration import apply_temperature

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch


# ---------------------------------------------------------------------------
# Tabular
# ---------------------------------------------------------------------------


@dataclass
class TabularPredictionBatch:
    """What ``TabularPredictor.predict`` returns."""

    classes: list[str]
    indices: list[int]
    probs: np.ndarray  # shape (N, C)
    confidence: list[float]
    threshold_passed: list[bool]


class TabularPredictor:
    """Single point of entry for tabular MLP inference (single + ensemble)."""

    def __init__(
        self,
        *,
        artifact: LoadedArtifact | None = None,
        ensemble: LoadedEnsemble | None = None,
    ) -> None:
        if artifact is None and ensemble is None:
            raise ValueError("TabularPredictor needs either an artifact or an ensemble.")
        self._artifact = artifact
        self._ensemble = ensemble

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_path(cls, path: str | Path, *, map_location: str | None = None) -> "TabularPredictor":
        p = Path(path)
        # Ensemble dirs contain a top-level manifest.
        if p.is_dir() and (p / "ensemble.json").exists():
            return cls(ensemble=load_ensemble(p, map_location=map_location))
        return cls(artifact=load_tabular_mlp(p, map_location=map_location))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def classes(self) -> list[str]:
        return list(
            (self._artifact.classes if self._artifact else self._ensemble.classes)  # type: ignore[union-attr]
        )

    @property
    def feature_columns(self) -> list[str]:
        prep = (
            self._artifact.preprocessor
            if self._artifact
            else self._ensemble.members[0].preprocessor  # type: ignore[union-attr]
        )
        return [str(c) for c in prep.get("feature_columns", [])]

    @property
    def per_class_thresholds(self) -> dict[str, float]:
        cal = (
            self._artifact.calibration
            if self._artifact
            else self._ensemble.members[0].calibration  # type: ignore[union-attr]
        )
        out = cal.get("per_class_thresholds", {}) if isinstance(cal, dict) else {}
        return {str(k): float(v) for k, v in out.items()} if isinstance(out, dict) else {}

    @property
    def confidence_threshold(self) -> float:
        cal = (
            self._artifact.calibration
            if self._artifact
            else self._ensemble.members[0].calibration  # type: ignore[union-attr]
        )
        return float(cal.get("confidence_threshold", 0.65) if isinstance(cal, dict) else 0.65)

    @property
    def temperature_main(self) -> float:
        cal = (
            self._artifact.calibration
            if self._artifact
            else self._ensemble.members[0].calibration  # type: ignore[union-attr]
        )
        return float(cal.get("temperature_main", 1.0) if isinstance(cal, dict) else 1.0)

    @property
    def artifact_dir(self) -> str:
        if self._artifact is not None:
            return str(self._artifact.artifact_dir)
        return "<ensemble>"

    @property
    def artifact_source(self) -> str:
        if self._artifact is not None:
            return str(self._artifact.source)
        return "ensemble"

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, x: np.ndarray) -> TabularPredictionBatch:
        import torch

        x_arr = np.asarray(x, dtype=np.float32)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        if self._artifact is not None:
            probs = self._predict_single(self._artifact, x_arr, torch=torch)
        else:
            probs = self._predict_ensemble(self._ensemble, x_arr, torch=torch)  # type: ignore[arg-type]

        classes = self.classes
        per_cls = self.per_class_thresholds
        default_thr = self.confidence_threshold
        thresholds = np.array(
            [per_cls.get(c, default_thr) for c in classes], dtype=np.float64
        )

        idx = np.argmax(probs, axis=1).astype(int)
        conf = np.max(probs, axis=1).astype(float)
        accepted = conf >= thresholds[idx]

        return TabularPredictionBatch(
            classes=[classes[i] for i in idx.tolist()],
            indices=idx.tolist(),
            probs=probs.astype(np.float32),
            confidence=[float(c) for c in conf.tolist()],
            threshold_passed=[bool(a) for a in accepted.tolist()],
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _standardize(art: LoadedArtifact, x: np.ndarray) -> np.ndarray:
        prep = art.preprocessor or {}
        mean = np.asarray(prep.get("feature_mean", []), dtype=np.float32)
        std = np.asarray(prep.get("feature_std", []), dtype=np.float32)
        if mean.shape == (x.shape[1],) and std.shape == (x.shape[1],):
            std_safe = np.where(std <= 1e-8, 1.0, std)
            return (x - mean) / std_safe
        return x

    @staticmethod
    def _logits(art: LoadedArtifact, x: np.ndarray, *, torch: object) -> np.ndarray:
        x_std = TabularPredictor._standardize(art, x)
        with torch.no_grad():  # type: ignore[attr-defined]
            t = torch.as_tensor(x_std, dtype=torch.float32)  # type: ignore[attr-defined]
            return art.model(t).cpu().numpy().astype(np.float32)

    @staticmethod
    def _predict_single(art: LoadedArtifact, x: np.ndarray, *, torch: object) -> np.ndarray:
        logits = TabularPredictor._logits(art, x, torch=torch)
        temp = float(art.calibration.get("temperature_main", 1.0))
        return apply_temperature(logits, temp)

    @staticmethod
    def _predict_ensemble(
        ens: LoadedEnsemble, x: np.ndarray, *, torch: object
    ) -> np.ndarray:
        prob_sum: np.ndarray | None = None
        for member in ens.members:
            logits = TabularPredictor._logits(member, x, torch=torch)
            temp = float(member.calibration.get("temperature_main", 1.0))
            p = apply_temperature(logits, temp)
            prob_sum = p if prob_sum is None else prob_sum + p
        if prob_sum is None:
            raise RuntimeError("Empty ensemble.")
        return (prob_sum / float(len(ens.members))).astype(np.float32)


# ---------------------------------------------------------------------------
# Hybrid (image + morph)
# ---------------------------------------------------------------------------


@dataclass
class HybridPredictionBatch:
    """What ``HybridPredictor.predict`` returns."""

    classes: list[str]
    indices: list[int]
    probs: np.ndarray  # shape (N, C)
    confidence: list[float]
    threshold_passed: list[bool]
    crystal_logits: np.ndarray | None  # shape (N, 2) or None


class HybridPredictor:
    """Single point of entry for hybrid ResNet18 inference (TTA-aware)."""

    def __init__(self, artifact: LoadedArtifact, *, device: str = "auto") -> None:
        self._art = artifact
        self._device = self._resolve_device(device)
        artifact.model.to(self._device).eval()

    @classmethod
    def from_path(
        cls, path: str | Path, *, map_location: str | None = None, device: str = "auto"
    ) -> "HybridPredictor":
        return cls(load_hybrid_resnet(path, map_location=map_location), device=device)

    @staticmethod
    def _resolve_device(spec: str):
        import torch

        s = (spec or "auto").lower()
        if s == "cpu":
            return torch.device("cpu")
        if s == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def classes(self) -> list[str]:
        return list(self._art.classes)

    @property
    def per_class_thresholds(self) -> dict[str, float]:
        out = self._art.calibration.get("per_class_thresholds", {}) if isinstance(self._art.calibration, dict) else {}
        return {str(k): float(v) for k, v in out.items()} if isinstance(out, dict) else {}

    @property
    def confidence_threshold(self) -> float:
        return float(self._art.calibration.get("confidence_threshold", 0.65))

    @property
    def temperature_main(self) -> float:
        return float(self._art.calibration.get("temperature_main", 1.0))

    @property
    def temperature_crystal(self) -> float:
        return float(self._art.calibration.get("temperature_crystal", 1.0))

    @property
    def hybrid_enabled(self) -> bool:
        return bool(self._art.config.get("hybrid_enabled", False))

    @property
    def morph_feature_dim(self) -> int:
        return int(self._art.config.get("morph_dim", 0))

    @property
    def feat_mean(self) -> np.ndarray:
        return np.asarray(self._art.preprocessor.get("feat_mean", []), dtype=np.float32)

    @property
    def feat_std(self) -> np.ndarray:
        std = np.asarray(self._art.preprocessor.get("feat_std", []), dtype=np.float32)
        return np.where(std <= 1e-8, 1.0, std).astype(np.float32) if std.size else std

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self,
        images: Sequence,
        *,
        morph_features: Sequence[Sequence[float]] | None = None,
        tta_n: int = 0,
    ) -> HybridPredictionBatch:
        """Predict for a batch of PIL images.

        ``images``       length-N list of PIL.Image RGB
        ``morph_features`` optional list of length-N morph vectors (raw, will be standardised)
        ``tta_n``        number of test-time augmentations to average (0 = single deterministic eval)
        """
        import torch

        from .data import build_image_transforms

        eval_tf = build_image_transforms(train=False)
        tta_tf = (
            build_image_transforms(train=True, use_randaugment=False)
            if tta_n > 0
            else None
        )

        x_eval = torch.stack([eval_tf(im) for im in images]).to(self._device)
        feat_eval = self._build_feat_tensor(morph_features)
        if feat_eval is not None:
            feat_eval = feat_eval.to(self._device)

        prob_acc, crystal_acc = self._forward_to_probs(x_eval, feat_eval)
        n_passes = 1
        if tta_n > 0 and tta_tf is not None:
            for _ in range(int(tta_n)):
                x_tta = torch.stack([tta_tf(im) for im in images]).to(self._device)
                p, c = self._forward_to_probs(x_tta, feat_eval)
                prob_acc = prob_acc + p
                crystal_acc = (
                    crystal_acc + c if (crystal_acc is not None and c is not None) else crystal_acc
                )
                n_passes += 1

        probs = (prob_acc / float(n_passes)).astype(np.float32)
        crystal_logits = (
            (crystal_acc / float(n_passes)).astype(np.float32) if crystal_acc is not None else None
        )

        classes = self.classes
        per_cls = self.per_class_thresholds
        default_thr = self.confidence_threshold
        thresholds = np.array(
            [per_cls.get(c, default_thr) for c in classes], dtype=np.float64
        )
        idx = np.argmax(probs, axis=1).astype(int)
        conf = np.max(probs, axis=1).astype(float)
        accepted = conf >= thresholds[idx]

        return HybridPredictionBatch(
            classes=[classes[i] for i in idx.tolist()],
            indices=idx.tolist(),
            probs=probs,
            confidence=[float(c) for c in conf.tolist()],
            threshold_passed=[bool(a) for a in accepted.tolist()],
            crystal_logits=crystal_logits,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_feat_tensor(
        self, morph_features: Sequence[Sequence[float]] | None
    ):
        import torch

        if not self.hybrid_enabled or self.morph_feature_dim <= 0:
            return None
        if morph_features is None:
            return None
        m = self.feat_mean
        s = self.feat_std
        rows = []
        for vec in morph_features:
            v = np.asarray(list(vec), dtype=np.float32)
            if v.shape[0] != self.morph_feature_dim:
                rows.append(np.zeros((self.morph_feature_dim,), dtype=np.float32))
            elif m.shape == v.shape and s.shape == v.shape:
                rows.append(((v - m) / s).astype(np.float32))
            else:
                rows.append(v)
        return torch.as_tensor(np.stack(rows, axis=0), dtype=torch.float32)

    def _forward_to_probs(self, x_img, x_feat):
        import torch

        with torch.no_grad():
            try:
                main_logits, crystal_logits = self._art.model(x_img, x_feat)
            except TypeError:
                main_logits = self._art.model(x_img)
                crystal_logits = None
        main_arr = main_logits.detach().cpu().numpy().astype(np.float32)
        probs = apply_temperature(main_arr, self.temperature_main)
        crystal_arr = (
            crystal_logits.detach().cpu().numpy().astype(np.float32)
            if crystal_logits is not None
            else None
        )
        if crystal_arr is not None:
            crystal_arr = apply_temperature(crystal_arr, self.temperature_crystal)
        return probs, crystal_arr


__all__ = [
    "HybridPredictionBatch",
    "HybridPredictor",
    "TabularPredictionBatch",
    "TabularPredictor",
]
