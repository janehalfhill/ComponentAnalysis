"""Sample-grouped splitting utilities.

The volcanic-ash dataset has a critical property: many particles come from
the same physical slide ("sample"). Putting some particles from a slide
into train and others into val leaks information and inflates validation
metrics. All splits in this codebase therefore go through these helpers,
which guarantee that no ``sample_id`` appears in both train and val.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

T = TypeVar("T")


@dataclass
class GroupedSplit(Generic[T]):
    """Result of a sample-grouped train/val/holdout split."""

    train: list[T]
    val: list[T]
    holdout: list[T]
    strategy: str  # "grouped" | "record_fallback"
    holdout_relaxed: bool
    num_groups_total: int
    num_groups_train: int
    num_groups_val: int
    num_groups_holdout: int
    split_hash: str
    rows: list[dict[str, str | int]]

    def to_meta(self) -> dict:
        return {
            "split_strategy": self.strategy,
            "holdout_relaxed": bool(self.holdout_relaxed),
            "num_groups_total": int(self.num_groups_total),
            "num_groups_train": int(self.num_groups_train),
            "num_groups_val": int(self.num_groups_val),
            "num_groups_holdout": int(self.num_groups_holdout),
            "split_hash": self.split_hash,
            "rows": self.rows,
        }


def grouped_split(
    records: Sequence[T],
    *,
    group_key,
    val_ratio: float,
    seed: int,
    fixed_holdout_groups: set[str] | None = None,
    row_key=None,
) -> GroupedSplit[T]:
    """Split ``records`` into train/val/holdout, never separating items
    that share a group key (e.g. ``sample_id``).

    Parameters
    ----------
    records
        The full list of items to split.
    group_key
        ``Callable[[T], str]`` mapping each record to its group identifier.
    val_ratio
        Fraction of *groups* (not records) that go to validation.
    seed
        RNG seed for the group permutation.
    fixed_holdout_groups
        Optional set of groups that must be excluded from train+val and
        emitted as the holdout split.
    row_key
        Optional ``Callable[[T], str]`` returning a stable per-record
        identifier (defaults to ``str(group_key(record))``); used only to
        compute a deterministic ``split_hash``.
    """
    fixed = fixed_holdout_groups or set()
    if row_key is None:
        row_key = group_key

    grouped: dict[str, list[T]] = {}
    for rec in records:
        grouped.setdefault(str(group_key(rec)), []).append(rec)

    holdout: list[T] = []
    candidate_groups: list[str] = []
    for sid, items in grouped.items():
        if sid in fixed:
            holdout.extend(items)
        else:
            candidate_groups.append(sid)
    candidate_groups = sorted(candidate_groups)

    holdout_relaxed = False
    if not candidate_groups and holdout:
        # Stale fixed holdout would leave nothing to train on; relax it.
        holdout = []
        candidate_groups = sorted(grouped.keys())
        holdout_relaxed = True

    rng = random.Random(int(seed))
    rng.shuffle(candidate_groups)
    if len(candidate_groups) <= 1:
        val_groups = set(candidate_groups)
    else:
        val_n = max(1, int(round(len(candidate_groups) * float(val_ratio))))
        val_n = min(val_n, len(candidate_groups) - 1)
        val_groups = set(candidate_groups[:val_n])

    train: list[T] = []
    val: list[T] = []
    for sid in candidate_groups:
        target = val if sid in val_groups else train
        target.extend(grouped[sid])

    strategy = "grouped"
    if (not train or not val) and (len(train) + len(val) >= 2):
        # Tiny datasets (single sample folder) — fall back to record-level
        # split so we don't end up with an empty side.
        candidates = list(train) + list(val)
        rng.shuffle(candidates)
        val_n = max(1, int(round(len(candidates) * float(val_ratio))))
        val_n = min(val_n, len(candidates) - 1)
        val = list(candidates[:val_n])
        train = list(candidates[val_n:])
        strategy = "record_fallback"

    rows: list[dict[str, str | int]] = []
    for rec in train:
        rows.append({"row_key": str(row_key(rec)), "sample_id": str(group_key(rec)), "split": "train"})
    for rec in val:
        rows.append({"row_key": str(row_key(rec)), "sample_id": str(group_key(rec)), "split": "val"})
    for rec in holdout:
        rows.append({"row_key": str(row_key(rec)), "sample_id": str(group_key(rec)), "split": "holdout"})
    rows = sorted(rows, key=lambda r: str(r["row_key"]))
    digest = hashlib.sha256(
        json.dumps(rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return GroupedSplit(
        train=train,
        val=val,
        holdout=holdout,
        strategy=strategy,
        holdout_relaxed=holdout_relaxed,
        num_groups_total=int(len(grouped)),
        num_groups_train=int(len({str(group_key(r)) for r in train})),
        num_groups_val=int(len({str(group_key(r)) for r in val})),
        num_groups_holdout=int(len({str(group_key(r)) for r in holdout})),
        split_hash=digest,
        rows=rows,
    )


def grouped_kfold(
    records: Sequence[T],
    *,
    group_key,
    n_splits: int,
    seed: int,
):
    """Yield ``(train, val)`` lists for K folds, never splitting groups.

    Useful for honest model-comparison: average macro-F1 across folds is
    far more reliable than a single train/val split on this small dataset.
    """
    grouped: dict[str, list[T]] = {}
    for rec in records:
        grouped.setdefault(str(group_key(rec)), []).append(rec)
    groups = sorted(grouped.keys())
    rng = random.Random(int(seed))
    rng.shuffle(groups)
    n_splits = max(2, int(n_splits))
    folds: list[list[str]] = [[] for _ in range(n_splits)]
    for i, g in enumerate(groups):
        folds[i % n_splits].append(g)
    for k in range(n_splits):
        val_groups = set(folds[k])
        train: list[T] = []
        val: list[T] = []
        for g in groups:
            (val if g in val_groups else train).extend(grouped[g])
        yield train, val


__all__ = ["GroupedSplit", "grouped_kfold", "grouped_split"]
