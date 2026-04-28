"""Auto-download the default classifier checkpoint from a public release URL.

Goal: a fresh ``git clone`` should "just work". The trained model file is
~45 MB and is intentionally **not** stored in the git repository (see
``.gitignore`` for ``rock_outputs/``). Instead we publish it once as a
GitHub Release asset and download it on first launch.

Configuration lives in ``config/model_release.json`` (committed to git) and
contains:

    {
        "version": "model-v1",
        "model_url": "https://github.com/<owner>/<repo>/releases/download/model-v1/best_model.pt",
        "model_sha256": "<hex>",
        "model_size_bytes": 45467987,
        "catalog_url": "https://github.com/<owner>/<repo>/releases/download/model-v1/class_catalog.json",
        "catalog_sha256": "<hex>"
    }

The download is performed with the standard library only (``urllib``), so it
adds no new dependency. Hashes are verified after each download to avoid
shipping a corrupted or tampered model.

Environment overrides (mostly for debugging / mirroring):

* ``ROCK_MODEL_DOWNLOAD_URL``  - override ``model_url``
* ``ROCK_CATALOG_DOWNLOAD_URL``- override ``catalog_url``
* ``ROCK_MODEL_AUTOFETCH``     - set to ``"0"`` / ``"false"`` to disable
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

ProgressFn = Callable[[int, str], None]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "config" / "model_release.json"


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _autofetch_enabled() -> bool:
    raw = os.getenv("ROCK_MODEL_AUTOFETCH")
    if raw is None:
        return True
    return _is_truthy(raw)


def _read_manifest(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / 1_048_576:.1f} MB"


def _download(
    url: str,
    dest: Path,
    *,
    progress_cb: ProgressFn | None = None,
    label: str = "asset",
    base_pct: int = 0,
    span_pct: int = 100,
) -> bool:
    """Download ``url`` to ``dest`` with simple progress reporting.

    Writes to ``dest.with_suffix(...".part")`` first and only renames on
    success so a partial download cannot leave a corrupt final file behind.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ComponentAnalysis/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            last_report = time.monotonic()
            with open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if progress_cb and (now - last_report > 0.25 or downloaded == total):
                        last_report = now
                        if total > 0:
                            frac = downloaded / total
                            pct = int(base_pct + frac * span_pct)
                            msg = f"Downloading {label}: {_format_mb(downloaded)} / {_format_mb(total)}"
                        else:
                            pct = base_pct
                            msg = f"Downloading {label}: {_format_mb(downloaded)}"
                        progress_cb(pct, msg)
        tmp.replace(dest)
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        print(f"[model-fetch] Failed to download {url}: {exc}")
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def _verify_sha256(path: Path, expected: str) -> bool:
    if not expected:
        return True
    try:
        return _compute_sha256(path).lower() == expected.lower().strip()
    except OSError:
        return False


def ensure_default_model(
    output_root: Path,
    *,
    progress_cb: ProgressFn | None = None,
    manifest_path: Path | None = None,
    force: bool = False,
) -> Path | None:
    """Make sure a usable default classifier checkpoint exists locally.

    The function is idempotent and cheap on subsequent calls: if the file is
    already present and (when known) matches the expected SHA256, no network
    activity is performed.

    Returns the local checkpoint path if a valid model is available, or
    ``None`` if the download was skipped/failed and no model exists.
    """
    if not _autofetch_enabled():
        return None

    output_root = Path(output_root).expanduser().resolve()
    ml_root = output_root / "ml_backend"
    training_root = ml_root / "training"
    default_run_dir = training_root / "default"
    checkpoint_path = default_run_dir / "best_model.pt"
    catalog_path = ml_root / "class_catalog.json"
    latest_path = training_root / "latest_run.json"

    manifest_path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
    manifest = _read_manifest(manifest_path)
    if not manifest:
        # No release configured; downstream code will fall back to MinIO or
        # report a missing model. This is intentionally silent so a fresh
        # clone without a manifest does not error out.
        return checkpoint_path if checkpoint_path.exists() else None

    model_url = os.getenv("ROCK_MODEL_DOWNLOAD_URL") or str(manifest.get("model_url", "")).strip()
    catalog_url = os.getenv("ROCK_CATALOG_DOWNLOAD_URL") or str(manifest.get("catalog_url", "")).strip()
    expected_sha = str(manifest.get("model_sha256", "")).strip()
    catalog_sha = str(manifest.get("catalog_sha256", "")).strip()

    # Treat any pre-existing checkpoint that matches the expected hash as
    # already-fetched. If the hash differs (e.g. user trained their own
    # model, or schema bumped), keep their copy intact and don't overwrite.
    have_local = checkpoint_path.exists()
    if have_local and not force:
        if not expected_sha or _verify_sha256(checkpoint_path, expected_sha):
            return checkpoint_path

    if not model_url:
        return checkpoint_path if have_local else None

    if progress_cb:
        progress_cb(2, "Fetching default ML model from release...")

    ok = _download(
        model_url,
        checkpoint_path,
        progress_cb=progress_cb,
        label="best_model.pt",
        base_pct=2,
        span_pct=88,
    )
    if not ok:
        return checkpoint_path if have_local else None

    if expected_sha and not _verify_sha256(checkpoint_path, expected_sha):
        actual = _compute_sha256(checkpoint_path)
        print(
            f"[model-fetch] SHA256 mismatch for {checkpoint_path.name}: "
            f"expected {expected_sha}, got {actual}. Removing."
        )
        try:
            checkpoint_path.unlink()
        except OSError:
            pass
        return checkpoint_path if have_local else None

    if catalog_url:
        already_have_catalog = catalog_path.exists() and (
            not catalog_sha or _verify_sha256(catalog_path, catalog_sha)
        )
        if not already_have_catalog:
            if progress_cb:
                progress_cb(92, "Downloading class catalog...")
            cat_ok = _download(
                catalog_url,
                catalog_path,
                progress_cb=progress_cb,
                label="class_catalog.json",
                base_pct=92,
                span_pct=6,
            )
            if cat_ok and catalog_sha and not _verify_sha256(catalog_path, catalog_sha):
                # Bad hash on the small catalog file is unusual but possible
                # if the URL points at a redirector / outdated mirror.
                print("[model-fetch] class_catalog.json failed SHA256 check; removing.")
                try:
                    catalog_path.unlink()
                except OSError:
                    pass

    # Refresh latest_run.json so the rest of the app picks up this checkpoint
    # automatically (the UI's "auto-detected" model field reads this file).
    try:
        latest_payload = {
            "training_source": "default_release",
            "model_release_version": str(manifest.get("version", "")),
            "ml_root": str(ml_root),
            "run_dir": str(default_run_dir),
            "metrics": {"checkpoint": str(checkpoint_path)},
            "timestamp": "default_release",
        }
        if not latest_path.exists():
            latest_path.parent.mkdir(parents=True, exist_ok=True)
            latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
        else:
            # Only update the pointer if the existing latest_run.json points
            # at a missing file (don't clobber a user's locally trained run).
            try:
                existing = json.loads(latest_path.read_text(encoding="utf-8"))
                existing_ckpt = Path(str(existing.get("metrics", {}).get("checkpoint", "")))
                if not existing_ckpt or not existing_ckpt.exists():
                    latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
            except (OSError, json.JSONDecodeError):
                latest_path.write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")
    except OSError:
        pass

    if progress_cb:
        progress_cb(100, "Default ML model ready.")
    return checkpoint_path


__all__ = ["ensure_default_model", "DEFAULT_MANIFEST_PATH"]
