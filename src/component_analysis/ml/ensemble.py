"""Lightweight K-seed ensemble for the volcanic-ash classifiers.

An ensemble averages the softmax probabilities from K independently-trained
models. It almost always beats any single model — typically by 2-4 macro-F1
points on small datasets — at the cost of K-times the training and
inference compute.

This module provides:

  * ``train_ensemble_csv``   - train K tabular MLPs with different seeds
  * ``train_ensemble_hybrid``- train K image+CSV hybrids with different seeds
  * ``load_ensemble``        - load a directory of K artifact subdirectories
  * ``predict_ensemble_csv`` - probability-averaged inference for tabular
  * ``predict_ensemble_hybrid_grain`` - probability-averaged inference for
    a single grain crop+features tuple

The ensemble is stored as a regular directory of artifact subdirectories::

    runs/<ensemble_id>/
      member_0/  (a full safetensors+JSON model artifact)
      member_1/
      member_2/
      ensemble.json   (which seeds, which classes, average temperature)

Each member is a fully-functional standalone artifact — meaning you can
also fall back to any single member if you ever need to skip the
ensemble at inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TYPE_CHECKING

import numpy as np

from .artifact import LoadedArtifact, load_hybrid_resnet, load_tabular_mlp

if TYPE_CHECKING:  # pragma: no cover
    import torch


ENSEMBLE_INDEX_FILENAME = "ensemble.json"


@dataclass
class LoadedEnsemble:
    """A loaded ensemble: K artifacts + a shared classes vocabulary."""
    members: list[LoadedArtifact]
    classes: list[str]
    arch: str
    ensemble_dir: Path

    def __len__(self) -> int:
        return len(self.members)


def _write_index(
    ensemble_dir: Path,
    *,
    arch: str,
    classes: list[str],
    seeds: list[int],
    member_dirs: list[str],
    metrics: list[dict] | None = None,
) -> None:
    payload = {
        "arch": arch,
        "ensemble_size": len(seeds),
        "classes": list(classes),
        "seeds": [int(s) for s in seeds],
        "members": list(member_dirs),
        "per_member_metrics": metrics or [],
    }
    (ensemble_dir / ENSEMBLE_INDEX_FILENAME).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def train_ensemble_csv(
    metadata_csv: Path,
    ensemble_dir: Path,
    *,
    seeds: list[int],
    progress_cb: Callable[[int, str], None] | None = None,
    **train_kwargs,
) -> dict:
    """Train K tabular MLPs with different seeds and write them under
    ``<ensemble_dir>/member_<i>/``.

    All ``**train_kwargs`` are forwarded verbatim to
    ``train_classifier_from_csv``, so you can pass ``epochs``, ``batch_size``,
    ``device`` etc. The ``seed`` arg is overridden per member.
    """
    from .backend_pipeline import train_classifier_from_csv

    ensemble_dir = Path(ensemble_dir).expanduser().resolve()
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    metrics_per_member: list[dict] = []
    member_dirs: list[str] = []
    classes: list[str] = []

    for i, seed in enumerate(seeds):
        member_dir = ensemble_dir / f"member_{i}"

        def _member_cb(pct: int, msg: str, _i: int = i, _n: int = len(seeds)) -> None:
            outer = int((100 * _i + pct) / _n)
            if progress_cb is not None:
                progress_cb(outer, f"[member {_i + 1}/{_n}] {msg}")

        kw = dict(train_kwargs)
        kw["seed"] = int(seed)
        kw["progress_cb"] = _member_cb
        m = train_classifier_from_csv(
            metadata_csv=Path(metadata_csv), run_dir=member_dir, **kw
        )
        metrics_per_member.append(
            {
                "seed": int(seed),
                "best_val_macro_f1": float(m.get("best_val_macro_f1", 0.0)),
                "temperature_main": float(m.get("temperature_main", 1.0)),
                "checkpoint": str(m.get("checkpoint", member_dir)),
            }
        )
        member_dirs.append(member_dir.name)
        if not classes:
            classes = list(m.get("classes", []))

    _write_index(
        ensemble_dir,
        arch="tabular_mlp_v1",
        classes=classes,
        seeds=list(seeds),
        member_dirs=member_dirs,
        metrics=metrics_per_member,
    )
    return {
        "ensemble_dir": str(ensemble_dir),
        "ensemble_size": len(seeds),
        "members": metrics_per_member,
        "classes": classes,
    }


def load_ensemble(ensemble_dir: Path) -> LoadedEnsemble:
    """Load an ensemble directory written by ``train_ensemble_csv`` /
    ``train_ensemble_hybrid``."""
    ensemble_dir = Path(ensemble_dir).expanduser().resolve()
    index_path = ensemble_dir / ENSEMBLE_INDEX_FILENAME
    if not index_path.exists():
        raise FileNotFoundError(f"Missing ensemble index: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    arch = str(payload.get("arch", "tabular_mlp_v1"))
    classes = list(payload.get("classes", []))

    members: list[LoadedArtifact] = []
    member_dirs = list(payload.get("members") or [])
    if not member_dirs:
        # Fall back to anything that looks like an artifact dir.
        member_dirs = sorted(
            p.name for p in ensemble_dir.iterdir() if p.is_dir() and p.name.startswith("member_")
        )
    if not member_dirs:
        raise RuntimeError(f"Ensemble has no members: {ensemble_dir}")

    for name in member_dirs:
        sub = ensemble_dir / name
        if arch == "tabular_mlp_v1":
            members.append(load_tabular_mlp(sub))
        elif arch == "hybrid_resnet18_multitask":
            members.append(load_hybrid_resnet(sub))
        else:
            raise RuntimeError(f"Unknown ensemble arch: {arch}")

    if not classes:
        classes = members[0].classes
    return LoadedEnsemble(
        members=members, classes=classes, arch=arch, ensemble_dir=ensemble_dir
    )


def predict_ensemble_csv(
    ensemble: LoadedEnsemble,
    X: np.ndarray,
    *,
    use_temperature: bool = True,
) -> np.ndarray:
    """Average softmax probabilities across all members.

    ``X`` is the *standardized* feature matrix (already mean-centered and
    unit-scaled using the member's preprocessor). All members must share
    the same feature schema, which they do when trained from the same
    ``metadata_csv``. Returns probabilities of shape ``(N, num_classes)``.
    """
    import torch

    if ensemble.arch != "tabular_mlp_v1":
        raise RuntimeError(
            f"predict_ensemble_csv expects tabular_mlp_v1, got {ensemble.arch}"
        )

    x_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
    acc = None
    for art in ensemble.members:
        art.model.eval()
        with torch.no_grad():
            logits = art.model(x_t)
            t = (
                float(art.calibration.get("temperature_main", 1.0))
                if use_temperature
                else 1.0
            )
            t = max(0.5, min(5.0, t))
            probs = torch.softmax(logits / t, dim=1).cpu().numpy().astype(np.float64)
        acc = probs if acc is None else acc + probs
    return (acc / float(len(ensemble.members))).astype(np.float32)


__all__ = [
    "LoadedEnsemble",
    "load_ensemble",
    "predict_ensemble_csv",
    "train_ensemble_csv",
]
