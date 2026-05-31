"""Model artifact I/O — modern, safe, framework-friendly.

This module is the single source of truth for *how the trained models are
written to disk and read back*. It replaces the pre-existing
``torch.save({...}, "best_model.pt")`` pattern (a Python pickle that mixes
weights with metadata) with a directory layout that mirrors what
Hugging Face / Mistral / Llama / modern HF Transformers ship:

::

    model_dir/
      model.safetensors        weights only, safe-by-default, mmap, zero-copy
      config.json              architecture hyper-parameters
      preprocessor.json        feature columns, scaler stats, normalize stats
      classes.json             class index <-> label name
      calibration.json         temperature, confidence thresholds
      training_config.json     reproducibility (seed, lr, batch_size, etc.)
      metrics.json             val macro_f1, confusion matrix, calibration metrics
      model_card.md            human-readable description (data, intended use)
      model.onnx               (optional) cross-framework deployment artifact
      best_model.pt            (optional, deprecated) legacy pickle for back-compat

Why this matters
----------------
The previous ``best_model.pt`` was a pickle. ``torch.load`` on a pickle file
runs arbitrary Python from the file (CVE-class issue — that is why
``weights_only=True`` is now the PyTorch default). It is also opaque (you
cannot diff or inspect it without executing it), framework-locked (only
PyTorch can read it), and brittle across torch versions because it pickles
class paths.

``safetensors`` is a tensor-only container with a small JSON header. It has
**no executable content**, supports memory-mapped zero-copy loads, and is
the de-facto standard format on the HF Hub today.

We ship metadata in **separate JSON sidecars** rather than inside the
safetensors metadata header so it is trivially readable / diffable from any
language.

Backwards compatibility
-----------------------
Every save function also writes ``best_model.pt`` (the legacy format) so
existing inference code that has not been updated keeps working. Loaders
auto-detect: a path that is a directory (or that contains a ``model.safetensors``)
is treated as a modern artifact; a path ending in ``.pt`` falls back to the
legacy loader.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type hints only
    import torch


SCHEMA_VERSION = 2
ARTIFACT_FILENAMES = {
    "weights": "model.safetensors",
    "config": "config.json",
    "preprocessor": "preprocessor.json",
    "classes": "classes.json",
    "calibration": "calibration.json",
    "training_config": "training_config.json",
    "metrics": "metrics.json",
    "model_card": "model_card.md",
    "onnx": "model.onnx",
    "legacy_pt": "best_model.pt",
}

SUPPORTED_ARCHES = ("tabular_mlp_v1", "hybrid_resnet18_multitask")


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_model_directory(path: Path) -> bool:
    """Return True if ``path`` looks like a modern artifact directory."""
    p = Path(path)
    if not p.is_dir():
        return False
    return (p / ARTIFACT_FILENAMES["weights"]).exists() and (p / ARTIFACT_FILENAMES["config"]).exists()


def resolve_artifact_dir(path: Path) -> Path | None:
    """Given a path to either a model dir, a ``model.safetensors`` file, or a
    ``best_model.pt`` next to a model dir, return the model directory or None.
    """
    p = Path(path)
    if p.is_dir() and is_model_directory(p):
        return p
    if p.is_file():
        if p.name == ARTIFACT_FILENAMES["weights"] and is_model_directory(p.parent):
            return p.parent
        # If a legacy .pt sits inside a modern directory, prefer the directory.
        if p.suffix.lower() == ".pt" and is_model_directory(p.parent):
            return p.parent
    return None


# ---------------------------------------------------------------------------
# Public dataclass: a fully-loaded model artifact, ready for inference
# ---------------------------------------------------------------------------


@dataclass
class LoadedArtifact:
    """A loaded model artifact, weights instantiated into a torch.nn.Module."""

    model: "torch.nn.Module"
    arch: str
    config: dict
    preprocessor: dict
    classes: list[str]
    calibration: dict
    artifact_dir: Path
    source: str  # "safetensors" | "legacy_pt"


# ---------------------------------------------------------------------------
# Save: tabular MLP
# ---------------------------------------------------------------------------


def save_tabular_mlp(
    *,
    run_dir: Path,
    model: "torch.nn.Module",
    classes: list[str],
    feature_columns: list[str],
    feature_mean: list[float],
    feature_std: list[float],
    in_dim: int,
    hidden_sizes: list[int],
    dropout: float,
    temperature_main: float,
    confidence_threshold: float,
    per_class_thresholds: dict[str, float] | None = None,
    metrics: dict | None = None,
    training_config: dict | None = None,
    model_card_extra: str = "",
    write_legacy_pt: bool = True,
    write_onnx: bool = False,
) -> dict:
    """Persist a trained tabular MLP using the modern artifact layout."""
    try:
        import torch
        from safetensors.torch import save_file as safetensors_save_file
    except ImportError as exc:  # pragma: no cover - dep missing
        raise RuntimeError(
            "Saving tabular models requires `torch` and `safetensors` "
            "(`pip install safetensors>=0.4`)."
        ) from exc

    run_dir = Path(run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1) weights -> safetensors (no pickle, no arbitrary code)
    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(
        state_dict,
        str(run_dir / ARTIFACT_FILENAMES["weights"]),
        metadata={"arch": "tabular_mlp_v1", "schema_version": str(SCHEMA_VERSION)},
    )

    # 2) sidecar configs (JSON, language-agnostic)
    _write_json(
        run_dir / ARTIFACT_FILENAMES["config"],
        {
            "arch": "tabular_mlp_v1",
            "schema_version": SCHEMA_VERSION,
            "in_dim": int(in_dim),
            "hidden_sizes": [int(h) for h in hidden_sizes],
            "dropout": float(dropout),
            "num_classes": int(len(classes)),
            "framework": {"name": "pytorch", "version": str(torch.__version__)},
        },
    )
    _write_json(
        run_dir / ARTIFACT_FILENAMES["preprocessor"],
        {
            "feature_columns": list(feature_columns),
            "feature_mean": [float(x) for x in feature_mean],
            "feature_std": [float(x) for x in feature_std],
            "input_kind": "tabular",
        },
    )
    _write_json(
        run_dir / ARTIFACT_FILENAMES["classes"],
        {"classes": list(classes)},
    )
    cal_payload_tab: dict[str, Any] = {
        "temperature_main": float(temperature_main),
        "confidence_threshold": float(confidence_threshold),
    }
    if per_class_thresholds:
        cal_payload_tab["per_class_thresholds"] = {
            str(k): float(v) for k, v in dict(per_class_thresholds).items()
        }
    _write_json(run_dir / ARTIFACT_FILENAMES["calibration"], cal_payload_tab)
    if training_config is not None:
        _write_json(run_dir / ARTIFACT_FILENAMES["training_config"], dict(training_config))
    if metrics is not None:
        _write_json(run_dir / ARTIFACT_FILENAMES["metrics"], dict(metrics))

    # 3) model card (the "README" of the model — what HF prints on every model page)
    classes_md = "\n".join(f"- `{c}`" for c in classes)
    card = (
        "# Volcanic-ash particle classifier (tabular MLP)\n\n"
        "Tabular MLP trained on the 33 morphological / textural / color descriptors "
        "in `Particle_features.csv` (VolcAshDB).\n\n"
        f"- Architecture: `tabular_mlp_v1` (in_dim={int(in_dim)}, "
        f"hidden_sizes={list(hidden_sizes)}, dropout={float(dropout)})\n"
        f"- Number of classes: {len(classes)}\n"
        f"- Calibration temperature: {float(temperature_main):.4f}\n"
        f"- Default confidence threshold: {float(confidence_threshold):.2f}\n\n"
        "## Classes\n\n"
        f"{classes_md}\n\n"
        "## File layout\n\n"
        "| File | Purpose |\n|---|---|\n"
        "| `model.safetensors` | weights (safe, mmap, no pickle) |\n"
        "| `config.json` | architecture hyper-parameters |\n"
        "| `preprocessor.json` | feature columns + per-feature mean/std for standardization |\n"
        "| `classes.json` | label index → name |\n"
        "| `calibration.json` | temperature scaling + default confidence threshold |\n"
        "| `metrics.json` | per-epoch history, confusion matrix, ECE/Brier |\n"
        "| `training_config.json` | reproducibility metadata |\n"
        "| `best_model.pt` | (deprecated) legacy PyTorch pickle for back-compat |\n"
        "| `model.onnx` | (optional) cross-framework export |\n\n"
        "## Loading\n\n"
        "```python\n"
        "from component_analysis.ml.artifact import load_tabular_mlp\n"
        "art = load_tabular_mlp('path/to/model_dir')\n"
        "art.model.eval()\n"
        "```\n"
    )
    if model_card_extra:
        card += "\n## Notes\n\n" + str(model_card_extra) + "\n"
    (run_dir / ARTIFACT_FILENAMES["model_card"]).write_text(card, encoding="utf-8")

    # 4) optional ONNX export — trivial for an MLP and gives portable inference.
    if write_onnx:
        try:
            _export_tabular_to_onnx(
                model=model,
                in_dim=int(in_dim),
                onnx_path=run_dir / ARTIFACT_FILENAMES["onnx"],
            )
        except (RuntimeError, ImportError, ValueError) as exc:
            print(f"[artifact] ONNX export failed (non-fatal): {exc}")

    # 5) legacy .pt for back-compat
    if write_legacy_pt:
        legacy_payload: dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "arch": "tabular_mlp_v1",
            "classes": list(classes),
            "feature_columns": list(feature_columns),
            "feature_mean": [float(x) for x in feature_mean],
            "feature_std": [float(x) for x in feature_std],
            "in_dim": int(in_dim),
            "hidden_sizes": [int(h) for h in hidden_sizes],
            "dropout": float(dropout),
            "temperature_main": float(temperature_main),
            "confidence_threshold": float(confidence_threshold),
            "schema_version": SCHEMA_VERSION,
            "_deprecated": (
                "Prefer the model.safetensors + JSON sidecars in the same "
                "directory. This file is kept only for backward compatibility "
                "with old loaders and will be removed in a future release."
            ),
        }
        torch.save(legacy_payload, run_dir / ARTIFACT_FILENAMES["legacy_pt"])

    return _build_file_index(run_dir)


# ---------------------------------------------------------------------------
# Save: hybrid ResNet18 multi-task
# ---------------------------------------------------------------------------


def save_hybrid_resnet(
    *,
    run_dir: Path,
    model: "torch.nn.Module",
    classes: list[str],
    crystal_subtype_classes: list[str],
    image_size: int,
    normalize_mean: list[float],
    normalize_std: list[float],
    morph_feature_dim: int,
    crop_feature_dim: int,
    csv_feature_dim: int,
    aux_feature_dim: int,
    feature_mean: list[float],
    feature_std: list[float],
    hybrid_model: bool,
    temperature_main: float,
    confidence_threshold: float,
    temperature_crystal: float = 1.0,
    per_class_thresholds: dict[str, float] | None = None,
    metrics: dict | None = None,
    training_config: dict | None = None,
    extra_state: dict | None = None,
    model_card_extra: str = "",
    write_legacy_pt: bool = True,
) -> dict:
    """Persist the trained hybrid ResNet18+morphology model."""
    try:
        import torch
        from safetensors.torch import save_file as safetensors_save_file
    except ImportError as exc:  # pragma: no cover - dep missing
        raise RuntimeError(
            "Saving hybrid models requires `torch` and `safetensors`."
        ) from exc

    run_dir = Path(run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(
        state_dict,
        str(run_dir / ARTIFACT_FILENAMES["weights"]),
        metadata={
            "arch": "hybrid_resnet18_multitask",
            "schema_version": str(SCHEMA_VERSION),
        },
    )

    _write_json(
        run_dir / ARTIFACT_FILENAMES["config"],
        {
            "arch": "hybrid_resnet18_multitask",
            "schema_version": SCHEMA_VERSION,
            "image_size": int(image_size),
            "morph_feature_dim": int(morph_feature_dim),
            "crop_feature_dim": int(crop_feature_dim),
            "csv_feature_dim": int(csv_feature_dim),
            "aux_feature_dim": int(aux_feature_dim),
            "hybrid_model": bool(hybrid_model),
            "num_classes": int(len(classes)),
            "framework": {"name": "pytorch", "version": str(torch.__version__)},
        },
    )
    _write_json(
        run_dir / ARTIFACT_FILENAMES["preprocessor"],
        {
            "input_kind": "image_plus_morph",
            "image_size": int(image_size),
            "normalize_mean": [float(x) for x in normalize_mean],
            "normalize_std": [float(x) for x in normalize_std],
            "feature_mean": [float(x) for x in feature_mean],
            "feature_std": [float(x) for x in feature_std],
        },
    )
    _write_json(
        run_dir / ARTIFACT_FILENAMES["classes"],
        {
            "classes": list(classes),
            "crystal_subtype_classes": list(crystal_subtype_classes),
        },
    )
    cal_payload_hyb: dict[str, Any] = {
        "temperature_main": float(temperature_main),
        "temperature_crystal": float(temperature_crystal),
        "confidence_threshold": float(confidence_threshold),
    }
    if per_class_thresholds:
        cal_payload_hyb["per_class_thresholds"] = {
            str(k): float(v) for k, v in dict(per_class_thresholds).items()
        }
    _write_json(run_dir / ARTIFACT_FILENAMES["calibration"], cal_payload_hyb)
    if training_config is not None:
        _write_json(run_dir / ARTIFACT_FILENAMES["training_config"], dict(training_config))
    if metrics is not None:
        _write_json(run_dir / ARTIFACT_FILENAMES["metrics"], dict(metrics))

    classes_md = "\n".join(f"- `{c}`" for c in classes)
    card = (
        "# Volcanic-ash particle classifier (hybrid ResNet18 + morphology)\n\n"
        "Multi-task hybrid model: ResNet18 backbone fused with a small MLP "
        "branch over hand-crafted morphological + color features. Heads:\n\n"
        "- `main_head`: 4-way main type (altered material / free crystal / juvenile / lithic)\n"
        "- `crystal_head`: 2-way crystal sub-type (free_crystal_dark / free_crystal_clear)\n\n"
        f"- Image input: 3 x {int(image_size)} x {int(image_size)}\n"
        f"- Morphology branch: {'enabled' if hybrid_model else 'disabled'} "
        f"(in_dim={int(morph_feature_dim)})\n"
        f"- Calibration temperature: {float(temperature_main):.4f}\n"
        f"- Default confidence threshold: {float(confidence_threshold):.2f}\n\n"
        "## Main classes\n\n"
        f"{classes_md}\n\n"
        "## File layout\n\n"
        "Same as the tabular model (see that model card). The weights live in "
        "`model.safetensors`; everything else is plain JSON / Markdown.\n"
    )
    if model_card_extra:
        card += "\n## Notes\n\n" + str(model_card_extra) + "\n"
    (run_dir / ARTIFACT_FILENAMES["model_card"]).write_text(card, encoding="utf-8")

    if write_legacy_pt:
        legacy_payload = {
            "model_state_dict": model.state_dict(),
            "arch": "hybrid_resnet18_multitask",
            "classes": list(classes),
            "image_size": int(image_size),
            "normalize_mean": list(normalize_mean),
            "normalize_std": list(normalize_std),
            "hybrid_model": bool(hybrid_model),
            "morph_feature_dim": int(morph_feature_dim),
            "crop_feature_dim": int(crop_feature_dim),
            "csv_feature_dim": int(csv_feature_dim),
            "aux_feature_dim": int(aux_feature_dim),
            "feature_mean": list(feature_mean),
            "feature_std": list(feature_std),
            "crystal_subtype_classes": list(crystal_subtype_classes),
            "temperature_main": float(temperature_main),
            "confidence_threshold": float(confidence_threshold),
            "schema_version": SCHEMA_VERSION,
            "_deprecated": (
                "Prefer the model.safetensors + JSON sidecars in the same "
                "directory. This file is kept only for backward compatibility."
            ),
        }
        if extra_state:
            legacy_payload.update({k: v for k, v in extra_state.items() if k not in legacy_payload})
        import torch as _torch

        _torch.save(legacy_payload, run_dir / ARTIFACT_FILENAMES["legacy_pt"])

    return _build_file_index(run_dir)


# ---------------------------------------------------------------------------
# Load: tabular MLP
# ---------------------------------------------------------------------------


def load_tabular_mlp(
    path: Path,
    *,
    map_location: str | None = None,
) -> LoadedArtifact:
    """Load a tabular MLP from either a model directory or a legacy `.pt`."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required to load models.") from exc

    artifact_dir = resolve_artifact_dir(Path(path))
    if artifact_dir is not None:
        return _load_tabular_from_dir(artifact_dir, torch=torch, nn=nn, map_location=map_location)

    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".pt":
        return _load_tabular_from_legacy_pt(p, torch=torch, nn=nn, map_location=map_location)

    raise FileNotFoundError(
        f"Could not locate a tabular model at {path!s}. Expected either a "
        "directory containing model.safetensors + config.json, or a legacy "
        "best_model.pt file."
    )


def _build_tabular_module(
    *, in_dim: int, hidden_sizes: list[int], dropout: float, num_classes: int, nn: Any
):
    layers: list[Any] = []
    prev = int(in_dim)
    for h in hidden_sizes:
        layers.extend(
            [
                nn.Linear(prev, int(h)),
                nn.BatchNorm1d(int(h)),
                nn.ReLU(inplace=True),
                nn.Dropout(float(dropout)),
            ]
        )
        prev = int(h)

    class _TabularMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(prev, int(num_classes))

        def forward(self, x):
            return self.head(self.body(x))

    return _TabularMLP()


def _load_tabular_from_dir(
    artifact_dir: Path, *, torch: Any, nn: Any, map_location: str | None
):
    from safetensors.torch import load_file as safetensors_load_file

    config = _read_json(artifact_dir / ARTIFACT_FILENAMES["config"])
    if str(config.get("arch")) != "tabular_mlp_v1":
        raise RuntimeError(
            f"Artifact at {artifact_dir} has arch={config.get('arch')!r}; "
            "expected tabular_mlp_v1."
        )
    preprocessor = _read_json(artifact_dir / ARTIFACT_FILENAMES["preprocessor"])
    classes_payload = _read_json(artifact_dir / ARTIFACT_FILENAMES["classes"])
    calibration = _read_json(artifact_dir / ARTIFACT_FILENAMES["calibration"])

    model = _build_tabular_module(
        in_dim=int(config["in_dim"]),
        hidden_sizes=list(config["hidden_sizes"]),
        dropout=float(config["dropout"]),
        num_classes=int(config["num_classes"]),
        nn=nn,
    )
    state = safetensors_load_file(
        str(artifact_dir / ARTIFACT_FILENAMES["weights"]),
        device=str(map_location) if map_location else "cpu",
    )
    model.load_state_dict(state, strict=True)
    model.eval()

    return LoadedArtifact(
        model=model,
        arch="tabular_mlp_v1",
        config=config,
        preprocessor=preprocessor,
        classes=list(classes_payload.get("classes", [])),
        calibration=calibration,
        artifact_dir=artifact_dir,
        source="safetensors",
    )


def _load_tabular_from_legacy_pt(
    p: Path, *, torch: Any, nn: Any, map_location: str | None
):
    ckpt = torch.load(str(p), map_location=map_location or "cpu", weights_only=False)
    arch = str(ckpt.get("arch", ""))
    if arch != "tabular_mlp_v1":
        raise RuntimeError(
            f"Legacy checkpoint {p} has arch={arch!r}; expected tabular_mlp_v1."
        )
    in_dim = int(ckpt.get("in_dim", 0))
    hidden_sizes = list(ckpt.get("hidden_sizes", [128, 64]))
    dropout = float(ckpt.get("dropout", 0.2))
    classes = [str(c) for c in ckpt.get("classes", [])]
    model = _build_tabular_module(
        in_dim=in_dim,
        hidden_sizes=hidden_sizes,
        dropout=dropout,
        num_classes=len(classes),
        nn=nn,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return LoadedArtifact(
        model=model,
        arch="tabular_mlp_v1",
        config={
            "arch": "tabular_mlp_v1",
            "in_dim": in_dim,
            "hidden_sizes": hidden_sizes,
            "dropout": dropout,
            "num_classes": len(classes),
        },
        preprocessor={
            "input_kind": "tabular",
            "feature_columns": list(ckpt.get("feature_columns", [])),
            "feature_mean": list(ckpt.get("feature_mean", [])),
            "feature_std": list(ckpt.get("feature_std", [])),
        },
        classes=classes,
        calibration={
            "temperature_main": float(ckpt.get("temperature_main", 1.0)),
            "confidence_threshold": float(ckpt.get("confidence_threshold", 0.65)),
        },
        artifact_dir=p.parent,
        source="legacy_pt",
    )


# ---------------------------------------------------------------------------
# Load: hybrid ResNet18
# ---------------------------------------------------------------------------


def load_hybrid_resnet(
    path: Path,
    *,
    map_location: str | None = None,
    weights_init: str = "pretrained_off",
) -> LoadedArtifact:
    """Load the hybrid ResNet18+morph model from a model dir or legacy .pt.

    ``weights_init`` controls whether torchvision downloads the pre-trained
    ResNet18 weights when constructing the empty model (we will overwrite
    them anyway). Defaults to ``"pretrained_off"`` so loading does not hit
    the network.
    """
    try:
        import torch
        import torch.nn as nn
        from torchvision import models
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch + torchvision are required to load hybrid models.") from exc

    artifact_dir = resolve_artifact_dir(Path(path))
    use_pretrained = bool(weights_init == "pretrained_on")

    def _build(num_classes: int, morph_dim: int, hybrid_enabled: bool):
        weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
        base = models.resnet18(weights=weights)
        feat_dim = int(base.fc.in_features)
        base.fc = nn.Identity()

        class _HybridResNet18(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = base
                self.hybrid_enabled = bool(hybrid_enabled and morph_dim > 0)
                self.morph_feature_dim = int(morph_dim if self.hybrid_enabled else 0)
                if self.hybrid_enabled:
                    self.morph_branch = nn.Sequential(
                        nn.Linear(self.morph_feature_dim, 128),
                        nn.ReLU(inplace=True),
                        nn.Dropout(0.25),
                        nn.Linear(128, 64),
                        nn.ReLU(inplace=True),
                    )
                    head_in = feat_dim + 64
                else:
                    self.morph_branch = None
                    head_in = feat_dim
                self.fusion = nn.Sequential(
                    nn.Linear(head_in, 256),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.25),
                )
                self.main_head = nn.Linear(256, int(num_classes))
                self.crystal_head = nn.Linear(256, 2)

            def forward(self, x_img, x_feat=None):  # noqa: D401, ANN001 - signature matches training
                img_feat = self.backbone(x_img)
                if self.hybrid_enabled:
                    if x_feat is None:
                        x_feat = torch.zeros(
                            (x_img.shape[0], self.morph_feature_dim),
                            dtype=img_feat.dtype,
                            device=img_feat.device,
                        )
                    morph = self.morph_branch(x_feat)
                    z = torch.cat([img_feat, morph], dim=1)
                else:
                    z = img_feat
                fused = self.fusion(z)
                return self.main_head(fused), self.crystal_head(fused)

        return _HybridResNet18()

    if artifact_dir is not None:
        from safetensors.torch import load_file as safetensors_load_file

        config = _read_json(artifact_dir / ARTIFACT_FILENAMES["config"])
        if str(config.get("arch")) != "hybrid_resnet18_multitask":
            raise RuntimeError(
                f"Artifact at {artifact_dir} has arch={config.get('arch')!r}; "
                "expected hybrid_resnet18_multitask."
            )
        preprocessor = _read_json(artifact_dir / ARTIFACT_FILENAMES["preprocessor"])
        classes_payload = _read_json(artifact_dir / ARTIFACT_FILENAMES["classes"])
        calibration = _read_json(artifact_dir / ARTIFACT_FILENAMES["calibration"])

        model = _build(
            num_classes=int(config["num_classes"]),
            morph_dim=int(config["morph_feature_dim"]),
            hybrid_enabled=bool(config["hybrid_model"]),
        )
        state = safetensors_load_file(
            str(artifact_dir / ARTIFACT_FILENAMES["weights"]),
            device=str(map_location) if map_location else "cpu",
        )
        model.load_state_dict(state, strict=False)
        model.eval()
        return LoadedArtifact(
            model=model,
            arch="hybrid_resnet18_multitask",
            config=config,
            preprocessor=preprocessor,
            classes=list(classes_payload.get("classes", [])),
            calibration=calibration,
            artifact_dir=artifact_dir,
            source="safetensors",
        )

    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".pt":
        ckpt = torch.load(str(p), map_location=map_location or "cpu", weights_only=False)
        arch = str(ckpt.get("arch", ""))
        if arch != "hybrid_resnet18_multitask":
            raise RuntimeError(
                f"Legacy checkpoint {p} has arch={arch!r}; expected hybrid_resnet18_multitask."
            )
        classes = [str(c) for c in ckpt.get("classes", [])]
        morph_dim = int(ckpt.get("morph_feature_dim", 0))
        hybrid_enabled = bool(ckpt.get("hybrid_model", False))
        model = _build(
            num_classes=len(classes), morph_dim=morph_dim, hybrid_enabled=hybrid_enabled
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
        return LoadedArtifact(
            model=model,
            arch="hybrid_resnet18_multitask",
            config={
                "arch": "hybrid_resnet18_multitask",
                "image_size": int(ckpt.get("image_size", 128)),
                "morph_feature_dim": morph_dim,
                "crop_feature_dim": int(ckpt.get("crop_feature_dim", 20)),
                "csv_feature_dim": int(ckpt.get("csv_feature_dim", 0)),
                "aux_feature_dim": int(ckpt.get("aux_feature_dim", 0)),
                "hybrid_model": hybrid_enabled,
                "num_classes": len(classes),
            },
            preprocessor={
                "input_kind": "image_plus_morph",
                "image_size": int(ckpt.get("image_size", 128)),
                "normalize_mean": list(ckpt.get("normalize_mean", [0.485, 0.456, 0.406])),
                "normalize_std": list(ckpt.get("normalize_std", [0.229, 0.224, 0.225])),
                "feature_mean": list(ckpt.get("feature_mean", [])),
                "feature_std": list(ckpt.get("feature_std", [])),
            },
            classes=classes,
            calibration={
                "temperature_main": float(ckpt.get("temperature_main", 1.0)),
                "confidence_threshold": float(ckpt.get("confidence_threshold", 0.65)),
            },
            artifact_dir=p.parent,
            source="legacy_pt",
        )

    raise FileNotFoundError(
        f"Could not locate a hybrid model at {path!s}. Expected either a "
        "model directory or a legacy best_model.pt file."
    )


# ---------------------------------------------------------------------------
# ONNX export (tabular only — image+morph hybrid stays in PyTorch for now)
# ---------------------------------------------------------------------------


def _export_tabular_to_onnx(*, model: "torch.nn.Module", in_dim: int, onnx_path: Path) -> None:
    """Export a tabular MLP to ONNX. The MLP must be in eval mode (BatchNorm)."""
    import torch

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_eval = model.eval()
    dummy = torch.zeros(1, int(in_dim), dtype=torch.float32)
    torch.onnx.export(
        model_eval,
        dummy,
        str(onnx_path),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )


# ---------------------------------------------------------------------------
# File index (for release manifests, deduplication, etc.)
# ---------------------------------------------------------------------------


def _build_file_index(run_dir: Path) -> dict:
    files: list[dict] = []
    for fname in (
        ARTIFACT_FILENAMES["weights"],
        ARTIFACT_FILENAMES["config"],
        ARTIFACT_FILENAMES["preprocessor"],
        ARTIFACT_FILENAMES["classes"],
        ARTIFACT_FILENAMES["calibration"],
        ARTIFACT_FILENAMES["training_config"],
        ARTIFACT_FILENAMES["metrics"],
        ARTIFACT_FILENAMES["model_card"],
        ARTIFACT_FILENAMES["onnx"],
    ):
        fp = run_dir / fname
        if fp.exists() and fp.is_file():
            files.append(
                {
                    "name": fname,
                    "size_bytes": int(os.path.getsize(fp)),
                    "sha256": _sha256_of_file(fp),
                }
            )
    return {"artifact_dir": str(run_dir), "schema_version": SCHEMA_VERSION, "files": files}


__all__ = [
    "ARTIFACT_FILENAMES",
    "LoadedArtifact",
    "SCHEMA_VERSION",
    "SUPPORTED_ARCHES",
    "is_model_directory",
    "load_hybrid_resnet",
    "load_tabular_mlp",
    "resolve_artifact_dir",
    "save_hybrid_resnet",
    "save_tabular_mlp",
]
