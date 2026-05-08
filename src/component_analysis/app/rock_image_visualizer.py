#!/usr/bin/env python3
"""
Segment a rock image and export two visual outputs:
1) A colored segmentation overlay.
2) A diagnostic overlay with grain outlines + major/minor axes.
"""

from __future__ import annotations

import argparse
import sys
import os
import subprocess
import shutil
import zipfile
import socket
import webbrowser
import re
import urllib.request
import urllib.error
from pathlib import Path
import importlib
import traceback
import time
import json
from typing import Callable
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
from cellpose import io, models
from skimage.measure import find_contours, label, regionprops

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR
for _p in [SCRIPT_DIR, *SCRIPT_DIR.parents]:
    if (_p / "requirements.txt").exists() and (_p / "README_DEVELOPERS.md").exists():
        REPO_ROOT = _p
        break
SRC_ROOT = REPO_ROOT / "src"
for _path in (SRC_ROOT, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _bootstrap_local_imagegrains_imports() -> None:
    """Allow running this script without pip-installing imagegrains."""
    try:
        importlib.import_module("component_analysis.imagegrains.grainsizing")
        importlib.import_module("component_analysis.imagegrains.plotting")
        return
    except ImportError:
        pass

    repo_src = REPO_ROOT / "src"
    if repo_src.exists():
        sys.path.insert(0, str(repo_src))

    if "component_analysis.imagegrains" in sys.modules:
        del sys.modules["component_analysis.imagegrains"]


_bootstrap_local_imagegrains_imports()

from component_analysis.imagegrains import __cp_version__, data_loader, grainsizing, plotting  # noqa: E402
from component_analysis.imagegrains.segmentation_helper import predict_single_image  # noqa: E402
from component_analysis.ml.backend_pipeline import (
    build_ml_dataset_from_classifications as _ml_build_dataset,
    build_ml_dataset_from_labeled_images as _ml_build_labeled_image_dataset,
    build_ml_dataset_from_volcash_metadata as _ml_build_volcash_dataset,
    predict_classes_from_checkpoint as _ml_predict_from_checkpoint,
    train_classifier_from_dataset as _ml_train_dataset,
)
from component_analysis.ml.interpretability import explain_grain_from_mask
from component_analysis.ml.model_fetch import ensure_default_model as _ml_ensure_default_model

try:
    from component_analysis.storage.minio_storage import (
        MinIOStorage,
        MinIOStorageError,
        build_metadata_record,
        load_minio_config,
    )
    _MINIO_IMPORT_ERROR = ""
except Exception as exc:
    MinIOStorage = None  # type: ignore[assignment]
    MinIOStorageError = RuntimeError  # type: ignore[assignment]
    build_metadata_record = None  # type: ignore[assignment]
    load_minio_config = None  # type: ignore[assignment]
    _MINIO_IMPORT_ERROR = str(exc)

_MINIO_CLIENT_CACHE = None
_MINIO_DISABLED_REASON = None
_MINIO_STARTUP_DONE = False
_MINIO_SHARED_SAMPLE_ID = "__ml_backend"
_MINIO_SHARED_CATEGORY = "images"
_MINIO_DISCOVERED_CONSOLE_URL = None
_DEFAULT_VOLCASH_FIGSHARE_URL = "https://figshare.com/ndownloader/files/52054592"


def _str2bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _record_artifact_metadata(payload: dict) -> None:
    """Write artifact/label metadata to PostgreSQL when available.

    Fallback behavior (default): append JSONL records locally so metadata is never lost.
    """

    dsn = os.getenv("ROCK_METADATA_POSTGRES_DSN", "").strip()
    if dsn:
        try:
            import psycopg

            with psycopg.connect(dsn) as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rock_artifacts (
                        id BIGSERIAL PRIMARY KEY,
                        sample_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        object_path TEXT NOT NULL,
                        segment_id INTEGER NULL,
                        user_label TEXT NULL,
                        model_version TEXT NULL,
                        created_at TIMESTAMPTZ NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    INSERT INTO rock_artifacts
                        (sample_id, category, object_path, segment_id, user_label, model_version, created_at)
                    VALUES
                        (%(sample_id)s, %(category)s, %(object_path)s, %(segment_id)s, %(user_label)s, %(model_version)s, %(created_at)s)
                    """,
                    payload,
                )
                conn.commit()
                return
        except Exception as exc:
            print(f"[metadata] PostgreSQL write failed, falling back to JSONL: {exc}")

    fallback_path = Path(
        os.getenv(
            "ROCK_METADATA_JSONL",
            str(REPO_ROOT / "rock_outputs" / "ml_backend" / "metadata_events.jsonl"),
        )
    ).expanduser()
    fallback_path.parent.mkdir(parents=True, exist_ok=True)
    with fallback_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _is_minio_sync_enabled() -> bool:
    if load_minio_config is None:
        explicit = os.getenv("ROCK_MINIO_ENABLED")
        return _str2bool(explicit) if explicit is not None else False
    try:
        load_minio_config()
        return True
    except Exception:
        explicit = os.getenv("ROCK_MINIO_ENABLED")
        return _str2bool(explicit) if explicit is not None else False


def _minio_integration_enabled() -> bool:
    """Master switch: local MinIO autostart, browser, uploads, and sync bootstrap.

    Default **off** so a normal install does not spawn MinIO or probe 127.0.0.1:9000.
    Team / shared-storage workflows opt in with ``ROCK_ENABLE_MINIO=1``.
    """
    return _str2bool(os.getenv("ROCK_ENABLE_MINIO", "false"))


def _get_minio_storage(*, _retries: int = 0):
    """Create and cache MinIO client; retry-tolerant for late server startup."""

    global _MINIO_CLIENT_CACHE, _MINIO_DISABLED_REASON
    if _MINIO_CLIENT_CACHE is not None:
        return _MINIO_CLIENT_CACHE
    if not _minio_integration_enabled():
        _MINIO_DISABLED_REASON = "MinIO integration disabled (set ROCK_ENABLE_MINIO=1 to enable)"
        return None
    if MinIOStorage is None or load_minio_config is None:
        detail = f": {_MINIO_IMPORT_ERROR}" if _MINIO_IMPORT_ERROR else ""
        _MINIO_DISABLED_REASON = f"minio_storage import failed{detail}"
        return None
    if not _is_minio_sync_enabled():
        _MINIO_DISABLED_REASON = "no valid MinIO config detected"
        return None

    try:
        cfg = load_minio_config()
    except Exception as exc:
        _MINIO_DISABLED_REASON = f"config load failed: {exc}"
        return None

    # Wait for the server to become reachable before creating the client.
    host, port = _parse_endpoint_host_port(cfg.endpoint)
    if not _can_connect(host, port):
        if _retries > 0:
            _MINIO_DISABLED_REASON = f"server unreachable at {host}:{port}"
            print(f"[minio] Server not reachable at {host}:{port}; uploads disabled for now.")
            return None
        # One-time wait: MinIO may still be booting (just started by the app).
        print(f"[minio] Waiting for MinIO server at {host}:{port} ...")
        for _ in range(30):
            time.sleep(0.5)
            if _can_connect(host, port):
                break
        if not _can_connect(host, port):
            _MINIO_DISABLED_REASON = f"server unreachable at {host}:{port} after waiting"
            print(f"[minio] Server still not reachable at {host}:{port}; uploads disabled.")
            return None

    try:
        _MINIO_CLIENT_CACHE = MinIOStorage(cfg)
        _MINIO_DISABLED_REASON = None  # clear any previous transient failure
        print("[minio] MinIO sync enabled.")
        return _MINIO_CLIENT_CACHE
    except Exception as exc:
        # Don't permanently disable — server may come up later.
        print(f"[minio] Failed to connect to MinIO (will retry next upload): {exc}")
        return None


def _sync_artifact(
    *,
    local_path: Path,
    sample_id: str,
    category: str,
    segment_id: int | None = None,
    user_label: str | None = None,
    model_version: str | None = None,
) -> str | None:
    """Upload one artifact to MinIO (optional) and record metadata."""

    object_path = str(local_path)
    storage = _get_minio_storage()
    if storage is not None:
        try:
            object_path = storage.upload_file(
                local_path=local_path,
                sample_id=sample_id,
                category=category,
            )
        except MinIOStorageError as exc:
            print(f"[minio] Upload failed for '{local_path}': {exc}")

    if build_metadata_record is not None:
        payload = build_metadata_record(
            sample_id=sample_id,
            category=category,
            object_path=object_path,
            segment_id=segment_id,
            user_label=user_label,
            model_version=model_version,
            created_at=datetime.now(timezone.utc),
        )
    else:
        payload = {
            "sample_id": sample_id,
            "category": category,
            "object_path": object_path,
            "segment_id": segment_id,
            "user_label": user_label,
            "model_version": model_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    _record_artifact_metadata(payload)
    return object_path


def _parse_endpoint_host_port(endpoint: str) -> tuple[str, int]:
    raw = str(endpoint).strip()
    if "://" in raw:
        raw = raw.split("://", 1)[1]
    raw = raw.split("/", 1)[0].rsplit("@", 1)[-1]
    if raw.startswith("[") and "]" in raw:
        host = raw[1 : raw.index("]")]
        tail = raw[raw.index("]") + 1 :]
        if tail.startswith(":"):
            try:
                return host, int(tail[1:])
            except ValueError:
                return host, 9000
        return host, 9000
    if ":" in raw:
        host, port_raw = raw.rsplit(":", 1)
        try:
            return host, int(port_raw)
        except ValueError:
            return host, 9000
    return raw, 9000


def _is_local_host(host: str) -> bool:
    return host.strip().lower() in {"127.0.0.1", "localhost", "0.0.0.0", "::1"}


def _can_connect(host: str, port: int, timeout: float = 0.6) -> bool:
    probe_host = "127.0.0.1" if host == "0.0.0.0" else host
    try:
        with socket.create_connection((probe_host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _ps_single_quote(value: str) -> str:
    return str(value).replace("'", "''")


def _minio_startup_log_path() -> Path:
    p = Path(
        os.getenv(
            "MINIO_STARTUP_LOG",
            str(REPO_ROOT / "rock_outputs" / "_minio" / "startup.log"),
        )
    ).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _discover_minio_console_url(wait_seconds: float = 0.0) -> str | None:
    global _MINIO_DISCOVERED_CONSOLE_URL

    explicit = os.getenv("MINIO_CONSOLE_URL", "").strip()
    if explicit:
        _MINIO_DISCOVERED_CONSOLE_URL = explicit
        return explicit

    if _MINIO_DISCOVERED_CONSOLE_URL and wait_seconds <= 0:
        return _MINIO_DISCOVERED_CONSOLE_URL

    log_path = _minio_startup_log_path()
    deadline = time.time() + max(0.0, float(wait_seconds))
    while True:
        if log_path.exists():
            try:
                text = log_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = ""
            for line in reversed(text.splitlines()):
                if "WebUI:" not in line:
                    continue
                urls = re.findall(r"https?://[^\s]+", line)
                if not urls:
                    continue
                preferred = (
                    next((u for u in urls if "127.0.0.1" in u), None)
                    or next((u for u in urls if "localhost" in u), None)
                    or urls[-1]
                )
                _MINIO_DISCOVERED_CONSOLE_URL = preferred
                os.environ["MINIO_CONSOLE_URL"] = preferred
                return preferred
        if time.time() >= deadline:
            break
        time.sleep(0.25)
    return _MINIO_DISCOVERED_CONSOLE_URL


def _http_url_responds(url: str, timeout: float = 0.8) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except urllib.error.HTTPError as exc:
        # HTTP auth/forbidden still means a live endpoint.
        return 200 <= int(getattr(exc, "code", 500)) < 500
    except Exception:
        return False


def _minio_bootstrap_settings() -> tuple[str, int, str, str]:
    cfg = None
    if load_minio_config is not None:
        try:
            cfg = load_minio_config()
        except Exception:
            cfg = None

    if cfg is not None:
        host, port = _parse_endpoint_host_port(cfg.endpoint)
        access_key = str(cfg.access_key).strip()
        secret_key = str(cfg.secret_key).strip()
        return host, port, access_key, secret_key

    endpoint = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000").strip() or "127.0.0.1:9000"
    host, port = _parse_endpoint_host_port(endpoint)
    access_key = (
        os.getenv("MINIO_ROOT_USER", "").strip()
        or os.getenv("MINIO_ACCESS_KEY", "").strip()
        or "geo_user"
    )
    secret_key = (
        os.getenv("MINIO_ROOT_PASSWORD", "").strip()
        or os.getenv("MINIO_SECRET_KEY", "").strip()
        or "Segmentation!42"
    )
    return host, port, access_key, secret_key


def _maybe_start_local_minio() -> None:
    if not _minio_integration_enabled():
        return
    if not _str2bool(os.getenv("ROCK_MINIO_AUTOSTART", "true")):
        return
    host, port, access_key, secret_key = _minio_bootstrap_settings()
    if not _is_local_host(host):
        return
    if _can_connect(host, port):
        _discover_minio_console_url(wait_seconds=0.2)
        return

    minio_exe = Path(os.getenv("MINIO_EXE_PATH", ""))
    if not minio_exe:
        if os.name == "nt":
            minio_exe = Path(r"C:\Windows\System32\minio.exe")
        else:
            minio_exe = Path(shutil.which("minio") or "/usr/local/bin/minio")
    data_dir = Path(os.getenv("MINIO_DATA_DIR", str(Path.home() / "minio-data")))

    if not minio_exe.exists():
        print(f"[minio] MinIO executable not found at {minio_exe}; cannot autostart.")
        return
    data_dir.mkdir(parents=True, exist_ok=True)

    log_path = _minio_startup_log_path()
    try:
        log_path.write_text("", encoding="utf-8")
    except Exception:
        pass

    if os.name == "nt":
        ps_command = (
            "$ErrorActionPreference = 'SilentlyContinue'; "
            f"$env:MINIO_ROOT_USER = '{_ps_single_quote(access_key)}'; "
            f"$env:MINIO_ROOT_PASSWORD = '{_ps_single_quote(secret_key)}'; "
            "Write-Host 'Starting MinIO server...' -ForegroundColor Green; "
            "Write-Host 'Look for the WebUI: line in the output below to find the console URL' -ForegroundColor Yellow; "
            "Write-Host ''; "
            f"& '{_ps_single_quote(str(minio_exe))}' server '{_ps_single_quote(str(data_dir))}' "
            f"2>&1 | Tee-Object -FilePath '{_ps_single_quote(str(log_path))}' -Append"
        )
        cmd = ["powershell", "-NoExit", "-Command", ps_command]
        flags = 0
        flags |= getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            subprocess.Popen(cmd, creationflags=flags)
        except Exception as exc:
            print(f"[minio] Failed to launch MinIO server: {exc}")
            return
    else:
        env = os.environ.copy()
        env["MINIO_ROOT_USER"] = access_key
        env["MINIO_ROOT_PASSWORD"] = secret_key
        try:
            with log_path.open("a", encoding="utf-8") as log_file:
                subprocess.Popen(
                    [str(minio_exe), "server", str(data_dir)],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
        except Exception as exc:
            print(f"[minio] Failed to launch MinIO server: {exc}")
            return

    for _ in range(30):
        if _can_connect(host, port):
            discovered = _discover_minio_console_url(wait_seconds=1.5)
            if discovered:
                print(f"[minio] Started local MinIO server on {host}:{port} (console: {discovered}).")
            else:
                print(f"[minio] Started local MinIO server on {host}:{port}.")
            return
        time.sleep(0.3)
    print("[minio] MinIO startup requested but server did not become reachable yet.")


def _minio_console_url() -> str | None:
    explicit = os.getenv("MINIO_CONSOLE_URL", "").strip()
    discovered = _discover_minio_console_url(wait_seconds=2.0)
    if explicit and _http_url_responds(explicit):
        return explicit
    if discovered and _http_url_responds(discovered):
        return discovered

    host = "127.0.0.1"
    scheme = "http"
    api_port = "9000"
    if load_minio_config is not None:
        try:
            cfg = load_minio_config()
            host, endpoint_port = _parse_endpoint_host_port(cfg.endpoint)
            api_port = str(endpoint_port)
            scheme = "https" if cfg.secure else "http"
        except Exception:
            endpoint = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000").strip() or "127.0.0.1:9000"
            host, endpoint_port = _parse_endpoint_host_port(endpoint)
            api_port = str(endpoint_port)
    else:
        endpoint = os.getenv("MINIO_ENDPOINT", "127.0.0.1:9000").strip() or "127.0.0.1:9000"
        host, endpoint_port = _parse_endpoint_host_port(endpoint)
        api_port = str(endpoint_port)
        scheme = "https" if _str2bool(os.getenv("MINIO_SECURE", "false")) else "http"

    if not host:
        host = "127.0.0.1"
    host_for_url = f"[{host}]" if ":" in host and not host.startswith("[") else host
    console_port = os.getenv("MINIO_CONSOLE_PORT", "9001").strip() or "9001"
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if discovered:
        candidates.append(discovered)
    candidates.append(f"{scheme}://{host_for_url}:{console_port}")
    candidates.append(f"{scheme}://{host_for_url}:{api_port}")

    for url in candidates:
        if _http_url_responds(url):
            return url
    return candidates[0] if candidates else None


def _open_minio_console(force: bool = False) -> bool:
    if not force and not _str2bool(os.getenv("ROCK_MINIO_OPEN_BROWSER", "false")):
        return False
    url = _minio_console_url()
    if not url:
        return False
    try:
        webbrowser.open(url, new=2)
        print(f"[minio] Opened MinIO console: {url}")
        return True
    except Exception as exc:
        print(f"[minio] Could not open browser for MinIO console ({url}): {exc}")
        return False


def _maybe_open_minio_console() -> None:
    _open_minio_console(force=False)


def _iter_classification_crops() -> list[tuple[str, str, Path]]:
    cls_root = REPO_ROOT / "rock_outputs" / "ml_backend" / "classification"
    if not cls_root.exists():
        return []
    valid_ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    rows: list[tuple[str, str, Path]] = []
    for sample_dir in cls_root.iterdir():
        if not sample_dir.is_dir():
            continue
        for fp in sample_dir.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in valid_ext:
                rows.append((sample_dir.name, "crops", fp))
    return rows


def _upload_ml_backend_shared_file(local_path: Path, object_name: str | None = None) -> None:
    global _MINIO_DISABLED_REASON
    storage = _get_minio_storage(_retries=1)
    if storage is None:
        # One more attempt: clear transient disable reason and retry with full wait.
        if _MINIO_DISABLED_REASON and "unreachable" in str(_MINIO_DISABLED_REASON):
            _MINIO_DISABLED_REASON = None
            storage = _get_minio_storage(_retries=0)
    if storage is None:
        reason = _MINIO_DISABLED_REASON or "MinIO sync is not configured."
        print(f"[minio] Shared upload skipped for '{local_path}': {reason}")
        return
    src = Path(local_path).expanduser().resolve()
    if not src.exists() or not src.is_file():
        return
    try:
        object_path = storage.upload_file(
            local_path=src,
            sample_id=_MINIO_SHARED_SAMPLE_ID,
            category=_MINIO_SHARED_CATEGORY,
            object_name=object_name or src.name,
        )
        print(f"[minio] Shared upload OK: {src.name} -> {object_path}")
    except Exception as exc:
        print(f"[minio] Shared upload failed for '{src}': {exc}")


def _minio_sync_status_message() -> str:
    storage = _get_minio_storage()
    if storage is None:
        reason = _MINIO_DISABLED_REASON or "not configured"
        return f"MinIO upload: skipped ({reason})."
    return "MinIO upload: enabled (bucket path starts with images/__ml_backend/)."


def _download_ml_backend_shared_file(
    *,
    destination_path: Path,
    object_name: str,
    overwrite: bool = False,
) -> bool:
    storage = _get_minio_storage()
    if storage is None:
        return False
    dest = Path(destination_path).expanduser().resolve()
    if dest.exists() and not overwrite:
        return True
    try:
        storage.download_file(
            sample_id=_MINIO_SHARED_SAMPLE_ID,
            category=_MINIO_SHARED_CATEGORY,
            object_name=object_name,
            destination_path=dest,
            overwrite=overwrite,
        )
        print(f"[minio] Retrieved {object_name} -> {dest}")
        return True
    except Exception:
        return False


def _prefetch_ml_backend_assets(output_root: Path | None = None, force: bool = False) -> None:
    root = (Path(output_root) if output_root is not None else (REPO_ROOT / "rock_outputs"))
    root = root.expanduser().resolve()
    ml_root = root / "ml_backend"
    training_root = ml_root / "training"

    _download_ml_backend_shared_file(
        destination_path=ml_root / "class_catalog.json",
        object_name="class_catalog.json",
        overwrite=force,
    )

    latest_path = training_root / "latest_run.json"
    _download_ml_backend_shared_file(
        destination_path=latest_path,
        object_name="latest_run.json",
        overwrite=force,
    )

    minio_checkpoint_ok = False
    if latest_path.exists():
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            latest = None
        if latest is not None:
            checkpoint_path = Path(str(latest.get("metrics", {}).get("checkpoint", ""))).expanduser()
            if not str(checkpoint_path):
                checkpoint_path = training_root / "best_model.pt"
            if not checkpoint_path.is_absolute():
                checkpoint_path = (training_root / checkpoint_path).resolve()

            got_checkpoint = _download_ml_backend_shared_file(
                destination_path=checkpoint_path,
                object_name="best_model.pt",
                overwrite=force,
            )
            if got_checkpoint:
                latest.setdefault("metrics", {})["checkpoint"] = str(checkpoint_path)
                try:
                    latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
                except Exception:
                    pass
                minio_checkpoint_ok = checkpoint_path.exists()
            elif checkpoint_path.exists():
                minio_checkpoint_ok = True

    # Fallback: if MinIO didn't supply a usable checkpoint (no MinIO running,
    # no latest_run.json, or download failed), try the public GitHub release
    # so a fresh clone can still classify out of the box. This is a no-op when
    # a model is already present locally.
    if not minio_checkpoint_ok:
        try:
            _ml_ensure_default_model(
                output_root=root,
                progress_cb=lambda pct, msg: print(f"[model-fetch] {pct:>3d}% {msg}"),
                force=force,
            )
        except Exception as exc:
            print(f"[model-fetch] Default model auto-fetch skipped: {exc}")


def _backfill_minio_from_metadata() -> None:
    storage = _get_minio_storage()
    if storage is None:
        return

    metadata_path = Path(
        os.getenv(
            "ROCK_METADATA_JSONL",
            str(REPO_ROOT / "rock_outputs" / "ml_backend" / "metadata_events.jsonl"),
        )
    ).expanduser()

    pending: set[tuple[str, str, str]] = set()
    if metadata_path.exists():
        try:
            with metadata_path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sample_id = str(row.get("sample_id", "")).strip()
                    category = str(row.get("category", "")).strip().lower()
                    obj = str(row.get("object_path", "")).strip()
                    if not sample_id or category not in {"images", "masks", "crops"} or not obj:
                        continue
                    local_path = Path(obj).expanduser()
                    if local_path.exists() and local_path.is_file():
                        pending.add((sample_id, category, str(local_path.resolve())))
        except Exception as exc:
            print(f"[minio] Could not read metadata JSONL for backfill: {exc}")

    for sample_id, category, fp in _iter_classification_crops():
        pending.add((sample_id, category, str(fp.resolve())))

    if not pending:
        return

    limit_raw = os.getenv("ROCK_MINIO_BACKFILL_MAX_FILES", "250").strip()
    try:
        limit = max(0, int(limit_raw))
    except ValueError:
        limit = 250
    if limit == 0:
        return

    uploaded = 0
    failed = 0
    for sample_id, category, local_path in sorted(pending):
        if uploaded >= limit:
            break
        try:
            storage.upload_file(local_path=local_path, sample_id=sample_id, category=category)
            uploaded += 1
        except Exception as exc:
            failed += 1
            print(f"[minio] Backfill upload failed for '{local_path}': {exc}")
    if uploaded or failed:
        print(f"[minio] Backfill complete (uploaded={uploaded}, failed={failed}, considered={len(pending)}).")


def _bootstrap_minio_runtime() -> None:
    global _MINIO_STARTUP_DONE
    if _MINIO_STARTUP_DONE:
        return
    _MINIO_STARTUP_DONE = True

    if not _minio_integration_enabled():
        # Still warm up ML assets (GitHub release fetch) without any MinIO I/O.
        try:
            _prefetch_ml_backend_assets()
        except Exception as exc:
            print(f"[model-fetch] ML asset warm-up skipped: {exc}")
        return

    # MinIO opt-in: autostart / console only when ROCK_ENABLE_MINIO=1.
    _maybe_start_local_minio()
    _maybe_open_minio_console()

    if not _is_minio_sync_enabled():
        return
    _get_minio_storage()
    _prefetch_ml_backend_assets()
    if _str2bool(os.getenv("ROCK_MINIO_BACKFILL_ON_LAUNCH", "true")):
        _backfill_minio_from_metadata()


def _resolve_model_path(model_path: str | None) -> Path:
    if model_path:
        candidate = Path(model_path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Model path does not exist: {candidate}")

    default_candidates = [
        Path.home() / "imagegrains" / "models" / "IG2_full_set_cp_SAM",
        REPO_ROOT / "imagegrains" / "models" / "IG2_full_set_cp_SAM",
        REPO_ROOT / "imagegrains" / "models" / "full_set_1.170223",
        REPO_ROOT / "imagegrains" / "models" / "fh_boosted_1.170223",
    ]
    for candidate in default_candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No model found. Pass --model-path, or download ImageGrains models first "
        "(e.g. python -m imagegrains --download_data True)."
    )


def _ensure_cp4_model_available() -> Path:
    cp4_candidates = [
        Path.home() / "imagegrains" / "models" / "IG2_full_set_cp_SAM",
        REPO_ROOT / "imagegrains" / "models" / "IG2_full_set_cp_SAM",
    ]
    for candidate in cp4_candidates:
        if candidate.exists():
            return candidate

    install_path = data_loader.download_files()
    downloaded = Path(install_path) / "models" / "IG2_full_set_cp_SAM"
    if downloaded.exists():
        return downloaded

    raise FileNotFoundError(
        "Could not download/find the CP4 model IG2_full_set_cp_SAM. "
        "Please verify internet access or set --model-path manually."
    )


def _load_model_with_fallback(model_path: Path, use_gpu: bool):
    try:
        return models.CellposeModel(gpu=use_gpu, pretrained_model=str(model_path)), model_path
    except Exception as exc:
        msg = str(exc).lower()
        cp_mismatch = "cp4 model" in msg or "not compatible with cp4" in msg
        if __cp_version__ > 3 and cp_mismatch:
            cp4_model = _ensure_cp4_model_available()
            return models.CellposeModel(gpu=use_gpu, pretrained_model=str(cp4_model)), cp4_model
        raise


def _resolve_gpu_flag(use_gpu: bool) -> bool:
    if not use_gpu:
        return False
    try:
        import torch

        if torch.cuda.is_available():
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
    except Exception:
        pass
    return False


def _major_minor_lines(prop) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    y0, x0 = prop.centroid
    major_len = prop.major_axis_length
    minor_len = prop.minor_axis_length
    orientation = prop.orientation

    # Minor-axis endpoints.
    x1 = x0 + np.cos(orientation) * 0.5 * minor_len
    x4 = x0 - np.cos(orientation) * 0.5 * minor_len
    y1 = y0 - np.sin(orientation) * 0.5 * minor_len
    y4 = y0 + np.sin(orientation) * 0.5 * minor_len

    # Major-axis endpoints.
    x2 = x0 - np.sin(orientation) * 0.5 * major_len
    x3 = x0 + np.sin(orientation) * 0.5 * major_len
    y2 = y0 - np.cos(orientation) * 0.5 * major_len
    y3 = y0 + np.cos(orientation) * 0.5 * major_len

    major_line = (x2, y2, x3, y3)
    minor_line = (x1, y1, x4, y4)
    return major_line, minor_line


def _save_axes_overlay(image_path: Path, mask: np.ndarray, output_path: Path, title: str) -> None:
    image = io.imread(str(image_path))
    mask_labeled = label(mask)
    props = regionprops(mask_labeled)

    fig = plt.figure(figsize=(10, 10))
    if image.ndim == 2:
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(image)

    for prop in props:
        # Plot mask contour in black.
        min_row, min_col, _, _ = prop.bbox
        local_mask = prop.image
        if local_mask.shape[0] < 2 or local_mask.shape[1] < 2:
            contours = []
        else:
            contours = find_contours(local_mask.astype(float), 0.5)
        for contour in contours:
            x = contour[:, 1] + min_col
            y = contour[:, 0] + min_row
            plt.plot(x, y, color="black", linewidth=1)

        # Plot major/minor axes (red/magenta).
        major_line, minor_line = _major_minor_lines(prop)
        plt.plot([major_line[0], major_line[2]], [major_line[1], major_line[3]], color="red", linewidth=1)
        plt.plot([minor_line[0], minor_line[2]], [minor_line[1], minor_line[3]], color="magenta", linewidth=1)

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _save_numbered_overlay(image_path: Path, mask: np.ndarray, output_path: Path, title: str, count: int) -> None:
    """
    Save an overlay where each detected rock is annotated with a running index.
    """
    image = io.imread(str(image_path))
    labeled = label(mask)
    props = sorted(regionprops(labeled), key=lambda p: p.label)

    fig = plt.figure(figsize=(10, 10))
    if image.ndim == 2:
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(image)

    # Draw contour and id number for each grain.
    for idx, prop in enumerate(props, start=1):
        min_row, min_col, _, _ = prop.bbox
        local_mask = prop.image
        if local_mask.shape[0] < 2 or local_mask.shape[1] < 2:
            contours = []
        else:
            contours = find_contours(local_mask.astype(float), 0.5)
        for contour in contours:
            x = contour[:, 1] + min_col
            y = contour[:, 0] + min_row
            plt.plot(x, y, color="blue", linewidth=1)

        cy, cx = prop.centroid
        plt.text(
            cx,
            cy,
            str(idx),
            color="yellow",
            fontsize=6,
            ha="center",
            va="center",
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 0.2, "edgecolor": "none"},
        )

    plt.title(f"{title} | Count={count}")
    plt.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def _apply_add_delete_corrections(
    base_labels: np.ndarray,
    add_binary: np.ndarray,
    delete_binary: np.ndarray,
    min_add_area: int = 12,
    min_delete_touch: int = 8,
    min_delete_overlap: float = 0.20,
) -> tuple[np.ndarray, list[int], int, list[dict[str, float | int]]]:
    # Resolve deletions from connected delete strokes.
    delete_cc = label(delete_binary.astype(np.uint8), connectivity=1)
    deleted_labels_set: set[int] = set()
    delete_events: list[dict[str, float | int]] = []
    for stroke in regionprops(delete_cc):
        stroke_mask = delete_cc == stroke.label
        overlapped = base_labels[stroke_mask]
        overlapped = overlapped[overlapped > 0]
        if overlapped.size == 0:
            continue

        label_ids, touch_counts = np.unique(overlapped, return_counts=True)
        best_idx = int(np.argmax(touch_counts))
        lbl = int(label_ids[best_idx])
        touched_px = int(touch_counts[best_idx])
        label_area = int(np.sum(base_labels == lbl))
        overlap_ratio = float(touched_px) / float(max(1, label_area))

        if touched_px >= min_delete_touch and overlap_ratio >= min_delete_overlap:
            deleted_labels_set.add(lbl)
            delete_events.append(
                {
                    "stroke_id": int(stroke.label),
                    "label_id": lbl,
                    "touched_px": touched_px,
                    "label_area": label_area,
                    "overlap_ratio": overlap_ratio,
                }
            )

    deleted_labels = sorted(deleted_labels_set)
    corrected = base_labels.copy()
    for lbl in deleted_labels:
        corrected[base_labels == lbl] = 0

    # Resolve additions from connected add regions.
    add_cc = label(add_binary.astype(np.uint8), connectivity=1)
    accepted_add_masks = []
    for p in regionprops(add_cc):
        if int(p.area) >= min_add_area:
            accepted_add_masks.append(add_cc == p.label)

    next_label = int(corrected.max()) + 1
    for add_mask_i in accepted_add_masks:
        corrected[add_mask_i] = next_label
        next_label += 1

    return corrected, deleted_labels, len(accepted_add_masks), delete_events


def _save_finetune_outputs(
    image_path: Path,
    input_mask_path: Path,
    output_dir: Path,
    stem: str,
    basis: str,
    base_count: int,
    corrected: np.ndarray,
    deleted_labels: list[int],
    added_count: int,
    delete_events: list[dict[str, float | int]],
    min_delete_touch: int,
    min_delete_overlap: float,
    min_add_area: int,
) -> dict:
    corrected_count = int(np.unique(corrected[corrected > 0]).size)
    corrected_mask_path = output_dir / f"{stem}_finetuned_labels.tif"
    io.imsave(str(corrected_mask_path), corrected.astype(np.uint16))

    corrected_overlay = output_dir / f"{stem}_finetuned_overlay.png"
    fig = plt.figure(figsize=(10, 10))
    plotting.plot_single_img_pred(
        str(image_path),
        str(corrected_mask_path),
        file_id=f"{stem}_finetuned",
        alpha=0.5,
        bg_color="black",
    )
    fig.savefig(corrected_overlay, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    corrected_numbered = output_dir / f"{stem}_finetuned_numbered_overlay.png"
    _save_numbered_overlay(
        image_path=image_path,
        mask=corrected,
        output_path=corrected_numbered,
        title=f"{stem}_finetuned",
        count=corrected_count,
    )

    finetuned_counts_json = output_dir / f"{stem}_finetuned_counts.json"
    payload = {
        "image": str(image_path),
        "input_mask": str(input_mask_path),
        "basis": basis,
        "base_count": base_count,
        "deleted_count": len(deleted_labels),
        "added_count": added_count,
        "corrected_mask": str(corrected_mask_path),
        "corrected_overlay": str(corrected_overlay),
        "corrected_numbered_overlay": str(corrected_numbered),
        "corrected_count": corrected_count,
        "rules": {
            "delete_min_touched_pixels": min_delete_touch,
            "delete_min_overlap_ratio": min_delete_overlap,
            "add_min_area_pixels": min_add_area,
        },
        "deleted_labels": [int(x) for x in deleted_labels],
        "delete_events": delete_events,
    }
    finetuned_counts_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["review_json"] = str(finetuned_counts_json)
    model_version = os.getenv("ROCK_MODEL_VERSION", "unknown")
    _sync_artifact(local_path=corrected_mask_path, sample_id=stem, category="masks", model_version=model_version)
    _sync_artifact(local_path=corrected_overlay, sample_id=stem, category="images", model_version=model_version)
    _sync_artifact(local_path=corrected_numbered, sample_id=stem, category="images", model_version=model_version)
    return payload


def _save_finetune_preview_outputs(
    *,
    image_path: Path,
    output_dir: Path,
    stem: str,
    corrected: np.ndarray,
) -> dict:
    """Render non-persistent fine-tune preview assets for visual QA before save."""
    corrected_count = int(np.unique(corrected[corrected > 0]).size)
    preview_dir = output_dir / "_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    corrected_mask_path = preview_dir / f"{stem}_finetuned_preview_labels.tif"
    io.imsave(str(corrected_mask_path), corrected.astype(np.uint16))

    corrected_overlay = preview_dir / f"{stem}_finetuned_preview_overlay.png"
    fig = plt.figure(figsize=(10, 10))
    plotting.plot_single_img_pred(
        str(image_path),
        str(corrected_mask_path),
        file_id=f"{stem}_finetuned_preview",
        alpha=0.5,
        bg_color="black",
    )
    fig.savefig(corrected_overlay, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    corrected_numbered = preview_dir / f"{stem}_finetuned_preview_numbered_overlay.png"
    _save_numbered_overlay(
        image_path=image_path,
        mask=corrected,
        output_path=corrected_numbered,
        title=f"{stem}_finetuned_preview",
        count=corrected_count,
    )
    return {
        "corrected_mask": str(corrected_mask_path),
        "corrected_overlay": str(corrected_overlay),
        "corrected_numbered_overlay": str(corrected_numbered),
        "corrected_count": corrected_count,
        "is_preview": True,
    }


def _save_classification_outputs(
    image_path: Path,
    input_mask_path: Path,
    output_dir: Path,
    stem: str,
    grain_classes: np.ndarray,
    class_names: list[str],
    class_colors_rgb: list[tuple[int, int, int]],
) -> dict:
    """Persist per-grain class assignments and render a class overlay preview."""
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = io.imread(str(input_mask_path))
    labels = np.squeeze(labels)
    if labels.ndim != 2:
        raise ValueError("Classification save requires a 2D label mask.")
    labels = labels.astype(np.int32, copy=False)
    max_lbl = int(labels.max())
    if max_lbl <= 0:
        raise ValueError("No labels available to classify.")
    if grain_classes.shape[0] <= max_lbl:
        raise ValueError("grain_classes table is smaller than max label id.")

    class_map = grain_classes[np.clip(labels, 0, max_lbl)].astype(np.uint8, copy=False)
    class_map_path = output_dir / f"{stem}_class_map.tif"
    io.imsave(str(class_map_path), class_map.astype(np.uint8))

    img = io.imread(str(image_path))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    elif img.ndim == 3 and img.shape[2] > 3:
        img = img[..., :3]
    if img.dtype.kind in {"f"}:
        mx = float(np.nanmax(img)) if img.size else 1.0
        if mx <= 1.0:
            img = img * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)

    palette = np.array(class_colors_rgb, dtype=np.uint8)
    if palette.shape[0] < len(class_names):
        raise ValueError("Not enough class colours for class names.")
    overlay = img.copy()
    class_fg = class_map > 0
    if np.any(class_fg):
        tint = palette[np.clip(class_map, 0, palette.shape[0] - 1)]
        overlay[class_fg] = (
            0.55 * overlay[class_fg] + 0.45 * tint[class_fg]
        ).astype(np.uint8)

    edge = cv2.Canny(((labels > 0).astype(np.uint8) * 255), 50, 150) > 0
    overlay[edge] = np.array([75, 165, 255], dtype=np.uint8)

    overlay_path = output_dir / f"{stem}_classification_overlay.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    assignments: list[dict[str, int | str]] = []
    class_counts_by_grain: dict[str, int] = {name: 0 for name in class_names}
    unique_labels = np.unique(labels[labels > 0])
    for lbl in unique_labels:
        cid = int(grain_classes[int(lbl)])
        cname = class_names[cid] if 0 <= cid < len(class_names) else class_names[0]
        class_counts_by_grain[cname] = class_counts_by_grain.get(cname, 0) + 1
        assignments.append(
            {
                "label_id": int(lbl),
                "class_id": int(cid),
                "class_name": str(cname),
            }
        )

    payload = {
        "image": str(image_path),
        "input_mask": str(input_mask_path),
        "class_map": str(class_map_path),
        "classification_overlay": str(overlay_path),
        "class_names": [str(x) for x in class_names],
        "class_colors_rgb": [[int(c[0]), int(c[1]), int(c[2])] for c in class_colors_rgb],
        "counts_by_grain": class_counts_by_grain,
        "labeled_grains": int(sum(1 for g in assignments if int(g["class_id"]) > 0)),
        "total_grains": int(len(assignments)),
        "assignments": assignments,
    }
    out_json = output_dir / f"{stem}_classifications.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["classification_json"] = str(out_json)
    model_version = os.getenv("ROCK_MODEL_VERSION", "unknown")
    _sync_artifact(local_path=class_map_path, sample_id=stem, category="masks", model_version=model_version)
    _sync_artifact(local_path=overlay_path, sample_id=stem, category="images", model_version=model_version)
    for row in assignments:
        _sync_artifact(
            local_path=out_json,
            sample_id=stem,
            category="images",
            segment_id=int(row["label_id"]),
            user_label=str(row["class_name"]),
            model_version=model_version,
        )
    return payload


def _build_ml_dataset_from_classifications(
    classification_root: Path,
    dataset_root: Path,
    image_size: int = 128,
) -> dict:
    """Build an image-folder dataset and manifest from saved per-grain classifications."""
    return _ml_build_dataset(
        classification_root=classification_root,
        dataset_root=dataset_root,
        image_size=int(image_size),
        sync_artifact_cb=_sync_artifact,
        model_version=os.getenv("ROCK_MODEL_VERSION", "unknown"),
    )


def _train_classifier_from_dataset(
    dataset_images_root: Path,
    run_dir: Path,
    epochs: int = 8,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    use_gpu: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    """Train classifier with grouped split, transfer learning, and richer metrics."""
    return _ml_train_dataset(
        dataset_images_root=dataset_images_root,
        run_dir=run_dir,
        epochs=int(epochs),
        batch_size=int(batch_size),
        learning_rate=float(learning_rate),
        use_gpu=bool(use_gpu),
        progress_cb=progress_cb,
        seed=42,
        val_ratio=0.2,
        weighted_sampler=True,
        warmup_epochs=2,
        early_stop_patience=5,
        confidence_threshold=0.65,
    )


def train_ml_backend(
    output_root: Path,
    epochs: int = 20,
    use_gpu: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    """Build dataset from saved classifications and train a model."""
    output_root = Path(output_root).expanduser().resolve()
    ml_root = output_root / "ml_backend"
    class_root = ml_root / "classification"
    training_root = ml_root / "training"
    datasets_root = training_root / "datasets"
    runs_root = training_root / "runs"
    datasets_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    dataset_dir = datasets_root / f"dataset_{stamp}"
    run_dir = runs_root / f"run_{stamp}"

    if progress_cb:
        progress_cb(2, "Building ML dataset from saved classifications...")
    ds_summary = _build_ml_dataset_from_classifications(
        classification_root=class_root,
        dataset_root=dataset_dir,
        image_size=128,
    )
    fixed_holdout_path = training_root / "fixed_holdout_samples.json"
    fixed_holdout_samples: set[str] = set()
    if fixed_holdout_path.exists():
        try:
            holdout_payload = json.loads(fixed_holdout_path.read_text(encoding="utf-8"))
            fixed_holdout_samples = set(str(x) for x in holdout_payload.get("sample_ids", []))
        except Exception:
            fixed_holdout_samples = set()

    metrics = _ml_train_dataset(
        dataset_images_root=Path(ds_summary["dataset_images_root"]),
        run_dir=run_dir,
        epochs=int(epochs),
        batch_size=32,
        learning_rate=1e-3,
        use_gpu=bool(use_gpu),
        progress_cb=progress_cb,
        seed=42,
        val_ratio=0.2,
        weighted_sampler=True,
        warmup_epochs=2,
        early_stop_patience=5,
        confidence_threshold=0.65,
        fixed_holdout_samples=fixed_holdout_samples,
        registry_path=training_root / "registry.jsonl",
    )
    try:
        split_path = run_dir / "split_manifest.json"
        if split_path.exists() and not fixed_holdout_path.exists():
            split_payload = json.loads(split_path.read_text(encoding="utf-8"))
            holdout_ids = [str(x) for x in split_payload.get("holdout_sample_ids", [])]
            fixed_holdout_path.write_text(
                json.dumps({"sample_ids": holdout_ids}, indent=2), encoding="utf-8"
            )
    except Exception:
        pass

    latest = {
        "training_source": "saved_classifications",
        "ml_root": str(ml_root),
        "classification_root": str(class_root),
        "dataset_dir": str(dataset_dir),
        "run_dir": str(run_dir),
        "dataset_summary": ds_summary,
        "metrics": metrics,
        "timestamp": stamp,
    }
    latest_path = training_root / "latest_run.json"
    latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    _upload_ml_backend_shared_file(latest_path, object_name="latest_run.json")
    checkpoint_path = Path(str(metrics.get("checkpoint", ""))).expanduser().resolve()
    _upload_ml_backend_shared_file(checkpoint_path, object_name="best_model.pt")
    return latest


def train_ml_backend_from_labeled_images(
    output_root: Path,
    images_root: Path,
    epochs: int = 20,
    use_gpu: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
    require_metadata_csv: bool = False,
) -> dict:
    """Train classifier from external data.

    Preferred behavior: if a VolcAsh metadata CSV is found, use it to map
    filenames -> main class labels.

    If require_metadata_csv=True and metadata is missing, this raises a clear
    error instead of falling back to filename-token labels.
    """
    output_root = Path(output_root).expanduser().resolve()
    images_root = Path(images_root).expanduser().resolve()
    ml_root = output_root / "ml_backend"
    training_root = ml_root / "training"
    datasets_root = training_root / "datasets"
    runs_root = training_root / "runs"
    datasets_root.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    dataset_dir = datasets_root / f"external_dataset_{stamp}"
    run_dir = runs_root / f"external_run_{stamp}"

    def _notify(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(int(max(0, min(100, pct))), str(msg))

    _notify(2, f"Building ML dataset from external images: {images_root}")

    def _dataset_cb(pct: int, msg: str) -> None:
        # Stage 1 (dataset build): map 0..100 -> 2..30
        mapped = 2 + int(round(28.0 * (max(0, min(100, int(pct))) / 100.0)))
        _notify(mapped, msg)

    metadata_candidates = [
        images_root / "Particle_features.csv",
        images_root / "particle_features.csv",
        images_root.parent / "Particle_features.csv",
        images_root.parent / "particle_features.csv",
        REPO_ROOT / "Particle_features.csv",
        REPO_ROOT / "particle_features.csv",
    ]
    try:
        metadata_candidates.extend(sorted(images_root.rglob("Particle_features.csv")))
    except Exception:
        pass
    meta_csv = next((p for p in metadata_candidates if p.exists() and p.is_file()), None)

    if meta_csv is not None:
        _notify(2, f"Found metadata CSV: {meta_csv.name}. Building labeled dataset from metadata...")
        ds_summary = _ml_build_volcash_dataset(
            image_root=images_root,
            metadata_csv=meta_csv,
            dataset_root=dataset_dir,
            image_size=128,
            progress_cb=_dataset_cb,
            exclude_mixed_samples=True,
            min_confidence_for_hard_label=0.75,
        )
        training_source = "volcash_metadata_csv"
    else:
        if require_metadata_csv:
            raise RuntimeError(
                "Particle_features.csv not found for shared dataset training. "
                "Place the CSV in the shared dataset folder (or parent), or in the project root."
            )
        ds_summary = _ml_build_labeled_image_dataset(
            image_root=images_root,
            dataset_root=dataset_dir,
            image_size=128,
            progress_cb=_dataset_cb,
        )
        training_source = "external_labeled_images"
    _notify(32, "External dataset ready. Starting model training...")

    def _train_cb(pct: int, msg: str) -> None:
        # Stage 2 (model train): map 0..100 -> 32..100
        mapped = 32 + int(round(68.0 * (max(0, min(100, int(pct))) / 100.0)))
        _notify(mapped, msg)

    metrics = _ml_train_dataset(
        dataset_images_root=Path(ds_summary["dataset_images_root"]),
        run_dir=run_dir,
        epochs=int(epochs),
        batch_size=32,
        learning_rate=1e-3,
        use_gpu=bool(use_gpu),
        progress_cb=_train_cb,
        seed=42,
        val_ratio=0.2,
        weighted_sampler=True,
        warmup_epochs=2,
        early_stop_patience=5,
        confidence_threshold=0.65,
        registry_path=training_root / "registry.jsonl",
    )

    latest = {
        "training_source": training_source,
        "external_images_root": str(images_root),
        "metadata_csv": str(meta_csv) if meta_csv is not None else "",
        "ml_root": str(ml_root),
        "dataset_dir": str(dataset_dir),
        "run_dir": str(run_dir),
        "dataset_summary": ds_summary,
        "metrics": metrics,
        "timestamp": stamp,
    }
    latest_path = training_root / "latest_run.json"
    latest_path.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    _upload_ml_backend_shared_file(latest_path, object_name="latest_run.json")
    checkpoint_path = Path(str(metrics.get("checkpoint", ""))).expanduser().resolve()
    _upload_ml_backend_shared_file(checkpoint_path, object_name="best_model.pt")
    _notify(100, "Training complete.")
    return latest


def _crop_label_patch(
    image_rgb: np.ndarray,
    labels: np.ndarray,
    label_id: int,
    out_size: int = 128,
    pad: int = 6,
) -> np.ndarray | None:
    ys, xs = np.where(labels == int(label_id))
    if ys.size == 0:
        return None
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(labels.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(labels.shape[1], int(xs.max()) + 1 + pad)
    crop = image_rgb[y0:y1, x0:x1].copy()
    local = labels[y0:y1, x0:x1] == int(label_id)
    crop[~local] = 0
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return crop


def predict_classes_from_latest_model(
    output_root: Path,
    image_path: Path,
    mask_path: Path,
    class_catalog_names: list[str],
    sample_out_dir: Path | None = None,
    use_gpu: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict | None:
    """Auto-suggest grain classes using the latest trained model (if available)."""
    def _notify(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    output_root = Path(output_root).expanduser().resolve()
    _prefetch_ml_backend_assets(output_root=output_root)
    latest_path = output_root / "ml_backend" / "training" / "latest_run.json"
    if not latest_path.exists():
        return None

    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    metrics = latest.get("metrics", {})
    ckpt_path = Path(str(metrics.get("checkpoint", "")))
    if not ckpt_path.exists():
        return None

    payload = _ml_predict_from_checkpoint(
        checkpoint_path=ckpt_path,
        image_path=image_path,
        mask_path=mask_path,
        class_catalog_names=class_catalog_names,
        use_gpu=use_gpu,
        progress_cb=_notify,
    )
    if payload is None:
        return None
    if sample_out_dir is not None:
        try:
            sample_out_dir.mkdir(parents=True, exist_ok=True)
            sug_json = sample_out_dir / f"{Path(image_path).stem}_ai_suggestions.json"
            sug_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            payload["suggestions_json"] = str(sug_json)
        except Exception:
            pass
    return payload


def _resolve_napari_python() -> list[str]:
    env_path = os.environ.get("ROCK_NAPARI_PYTHON", "").strip()
    if env_path:
        return [env_path]
    local_py311 = Path(__file__).resolve().parent / ".napari311" / "Scripts" / "python.exe"
    if local_py311.exists():
        return [str(local_py311)]
    if os.name == "nt":
        return ["py", "-3.11"]
    return [sys.executable]


def _open_napari_external_and_save(
    image_path: Path,
    mask_path: Path,
    output_dir: Path,
    stem: str,
    basis: str,
) -> dict | None:
    base_labels = io.imread(str(mask_path))
    if base_labels.ndim != 2:
        base_labels = np.squeeze(base_labels)
    if base_labels.ndim != 2:
        raise ValueError("Fine-tune editor requires a 2D labeled mask.")
    base_labels = base_labels.astype(np.int32, copy=False)
    base_count = int(np.unique(base_labels[base_labels > 0]).size)
    min_add_area = 12
    min_delete_touch = 8
    min_delete_overlap = 0.20

    add_mask_path = output_dir / f"{stem}_napari_add_mask.tif"
    del_mask_path = output_dir / f"{stem}_napari_delete_mask.tif"
    meta_path = output_dir / f"{stem}_napari_review_meta.json"
    tool_script = SCRIPT_DIR / "napari_review_tool.py"
    py_cmd = _resolve_napari_python()
    cmd = py_cmd + [
        str(tool_script),
        "--image",
        str(image_path),
        "--base-mask",
        str(mask_path),
        "--add-mask-out",
        str(add_mask_path),
        "--delete-mask-out",
        str(del_mask_path),
        "--meta-out",
        str(meta_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        err = (proc.stderr or proc.stdout or f"Napari tool failed with code {proc.returncode}").strip()
        raise RuntimeError(err)
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not bool(meta.get("saved", False)):
        return None
    add_binary = io.imread(str(add_mask_path)) > 0
    delete_binary = io.imread(str(del_mask_path)) > 0
    corrected, deleted_labels, added_count, delete_events = _apply_add_delete_corrections(
        base_labels=base_labels,
        add_binary=add_binary,
        delete_binary=delete_binary,
        min_add_area=min_add_area,
        min_delete_touch=min_delete_touch,
        min_delete_overlap=min_delete_overlap,
    )
    return _save_finetune_outputs(
        image_path=image_path,
        input_mask_path=mask_path,
        output_dir=output_dir,
        stem=stem,
        basis=basis,
        base_count=base_count,
        corrected=corrected,
        deleted_labels=deleted_labels,
        added_count=added_count,
        delete_events=delete_events,
        min_delete_touch=min_delete_touch,
        min_delete_overlap=min_delete_overlap,
        min_add_area=min_add_area,
    )


def _open_napari_finetune_editor(
    image_path: Path,
    mask_path: Path,
    output_dir: Path,
    stem: str,
    basis: str,
) -> dict | None:
    """
    Open a Napari labels editor to fine-tune segmentation directly.
    User edits labels (paint/erase/fill), then clicks Save in the dock widget.
    """
    try:
        # Windows/OpenGL drivers can crash in VisPy; allow renderer override.
        # Default to ANGLE on Windows (usually more stable than desktop GL/software).
        if os.name == "nt":
            gl_mode = os.environ.get("ROCK_NAPARI_GL", "angle").strip().lower()
            os.environ.setdefault("QT_API", "pyqt5")
            if gl_mode == "software":
                os.environ["QT_OPENGL"] = "software"
                os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
            elif gl_mode == "desktop":
                os.environ["QT_OPENGL"] = "desktop"
            else:
                os.environ["QT_OPENGL"] = "angle"

        import napari
        from qtpy.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel, QMessageBox
    except ImportError:
        raise ImportError(
            "Napari is not installed in this environment. Install with:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install napari pyqt5"
        )

    image = io.imread(str(image_path))
    mask = io.imread(str(mask_path))
    if mask.ndim != 2:
        mask = np.squeeze(mask)
    if mask.ndim != 2:
        raise ValueError("Fine-tune editor requires a 2D labeled mask.")

    base_labels = mask.astype(np.int32, copy=True)
    base_count = int(np.unique(base_labels[base_labels > 0]).size)
    min_add_area = 12
    min_delete_touch = 8
    min_delete_overlap = 0.20

    review_out: dict | None = None
    viewer = napari.Viewer(title=f"Fine-tune Segmentation | {stem} | basis={basis}")
    viewer.add_image(image, name="image")
    base_layer = viewer.add_labels(base_labels, name="base_labels", opacity=0.45)
    try:
        base_layer.editable = False
    except Exception:
        pass

    add_layer = viewer.add_labels(np.zeros_like(base_labels, dtype=np.int32), name="add_rocks", opacity=0.5)
    add_layer.selected_label = 1
    del_layer = viewer.add_labels(np.zeros_like(base_labels, dtype=np.int32), name="delete_rocks", opacity=0.5)
    del_layer.selected_label = 1

    info = (
        "Fine-tune instructions:\n"
        "- DO NOT edit 'base_labels' directly.\n"
        "- Add missed rocks: paint on 'add_rocks' layer.\n"
        "- Delete hallucinations: paint on 'delete_rocks' layer.\n"
        "- For delete, paint mostly inside the wrong rock.\n"
        "- Small marks are ignored automatically.\n"
        "- Click Save Review when done."
    )

    panel = QWidget()
    panel_layout = QVBoxLayout(panel)
    panel_layout.addWidget(QLabel(info))
    save_btn = QPushButton("Save Review")
    close_btn = QPushButton("Close Without Saving")
    panel_layout.addWidget(save_btn)
    panel_layout.addWidget(close_btn)
    viewer.window.add_dock_widget(panel, area="right", name="Fine-tune Review")

    def _save_review() -> None:
        nonlocal review_out
        corrected, deleted_labels, added_count, delete_events = _apply_add_delete_corrections(
            base_labels=base_labels,
            add_binary=(add_layer.data > 0),
            delete_binary=(del_layer.data > 0),
            min_add_area=min_add_area,
            min_delete_touch=min_delete_touch,
            min_delete_overlap=min_delete_overlap,
        )
        review_out = _save_finetune_outputs(
            image_path=image_path,
            input_mask_path=mask_path,
            output_dir=output_dir,
            stem=stem,
            basis=basis,
            base_count=base_count,
            corrected=corrected,
            deleted_labels=deleted_labels,
            added_count=added_count,
            delete_events=delete_events,
            min_delete_touch=min_delete_touch,
            min_delete_overlap=min_delete_overlap,
            min_add_area=min_add_area,
        )
        viewer.close()

    def _close_without_save() -> None:
        answer = QMessageBox.question(
            viewer.window._qt_window,
            "Close Without Saving",
            "Close fine-tune editor without saving?",
        )
        if answer == QMessageBox.Yes:
            viewer.close()

    save_btn.clicked.connect(_save_review)
    close_btn.clicked.connect(_close_without_save)
    napari.run()
    return review_out


def _open_builtin_finetune_editor(
    image_path: Path,
    mask_path: Path,
    output_dir: Path,
    stem: str,
    basis: str,
) -> dict | None:
    """
    Napari-replica editor: dark UI, tool-icon bar, layer controls, layer list.
    """
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import Image, ImageTk
    import colorsys

    # palette (Napari dark theme)
    C = {
        "bg":        "#1e1e1e",   # window / canvas background
        "panel":     "#262626",   # left sidebar background
        "panel2":    "#2e2e2e",   # slightly lighter panel rows
        "sep":       "#3a3a3a",   # separator lines
        "btn":       "#3c3c3c",   # normal button bg
        "btn_h":     "#505050",   # button hover
        "sel":       "#0f6cbd",   # selected layer / active tool highlight
        "fg":        "#d4d4d4",   # primary text
        "fg_dim":    "#888888",   # secondary text / labels
        "fg_head":   "#a0a0a0",   # section headings
        "green":     "#4caf50",   # add_rocks indicator
        "red":       "#f44336",   # delete_rocks indicator
        "blue_out":  "#3a86ff",   # label outline colour
    }

    # load data
    image = io.imread(str(image_path))
    mask  = io.imread(str(mask_path))
    if mask.ndim != 2:
        mask = np.squeeze(mask)
    if mask.ndim != 2:
        raise ValueError("Editor requires a 2D mask.")

    base_labels = mask.astype(np.int32, copy=True)
    base_count  = int(np.unique(base_labels[base_labels > 0]).size)
    min_add_area, min_delete_touch, min_delete_overlap = 12, 8, 0.20

    if image.ndim == 2:
        rgb = np.stack([image] * 3, axis=-1)
    else:
        rgb = image[..., :3]
    if rgb.dtype != np.uint8:
        a = rgb.astype(np.float32)
        lo, hi = float(a.min()), float(a.max())
        if hi > lo:
            a = (a - lo) / (hi - lo) * 255.0
        rgb = np.clip(a, 0, 255).astype(np.uint8)

    h, w    = base_labels.shape
    max_lbl = int(base_labels.max())

    # golden-ratio HSV colormap (same as Napari's label colours)
    lut = np.zeros((max(max_lbl + 1, 2), 3), dtype=np.uint8)
    phi = 0.618033988749895
    for i in range(1, max_lbl + 1):
        r, g, b = colorsys.hsv_to_rgb((i * phi) % 1.0, 0.65, 0.90)
        lut[i] = [int(r * 255), int(g * 255), int(b * 255)]
    base_color = lut[np.clip(base_labels, 0, max_lbl)]
    edge       = cv2.Canny((base_labels > 0).astype(np.uint8) * 255, 50, 150) > 0

    add_mask = np.zeros((h, w), dtype=np.uint8)
    del_mask = np.zeros((h, w), dtype=np.uint8)

    # state
    S = {
        "tool":       "brush",   # brush | eraser | fill | pick | pan
        "mode":       "add",     # add | delete
        "active_layer": "add",
        "drawing":    False,
        "last_xy":    None,
        "pan_start":  None,
        "pending":    False,
        "zoom":       1.0,
        "_prev_tool": "brush",
        "picked_label": 0,
    }
    cache: dict = {"photo": None}
    history: list = []
    future:  list = []
    result = {"payload": None}

    # tk variables
    opacity_var    = tk.DoubleVar(value=0.70)
    brush_var      = tk.IntVar(value=10)
    blend_var      = tk.StringVar(value="translucent")
    color_mode_var = tk.StringVar(value="auto")
    contour_var    = tk.IntVar(value=0)
    edit_dim_var   = tk.IntVar(value=2)
    show_seg_var   = tk.BooleanVar(value=True)
    show_add_var   = tk.BooleanVar(value=True)
    show_del_var   = tk.BooleanVar(value=True)
    show_img_var   = tk.BooleanVar(value=True)
    contiguous_var = tk.BooleanVar(value=True)
    preserve_var   = tk.BooleanVar(value=False)
    status_var     = tk.StringVar(value="Ready — brush active on add_rocks layer")

    # Window
    top = tk.Toplevel()
    top.title(f"Rock Segmentation Editor  ·  {stem}")
    top.geometry("1440x900")
    top.configure(bg=C["bg"])
    top.minsize(900, 600)

    main_frame = tk.Frame(top, bg=C["bg"])
    main_frame.pack(fill="both", expand=True)

    # Left Panel
    panel = tk.Frame(main_frame, bg=C["panel"], width=280)
    panel.pack(side="left", fill="y")
    panel.pack_propagate(False)

    def _sep(parent: tk.Frame) -> None:
        tk.Frame(parent, bg=C["sep"], height=1).pack(fill="x", padx=0, pady=2)

    def _section_label(parent: tk.Frame, text: str) -> None:
        tk.Label(parent, text=text, fg=C["fg_head"], bg=C["panel"],
                 font=("Segoe UI", 8)).pack(anchor="e", padx=8, pady=(6, 1))
        _sep(parent)

    # Tool icon bar
    tool_bar = tk.Frame(panel, bg=C["panel"])
    tool_bar.pack(fill="x", padx=4, pady=(8, 2))

    _tbtn_refs: dict[str, tk.Button] = {}

    _TOOLS = [
        ("✕",  "deselect", "Deselect"),
        ("⊕",  "add_pt",   "Add region"),
        ("✏",  "brush",    "Brush  [B]"),
        ("◼",  "fill",     "Fill   [F]"),
        ("◎",  "pick",     "Pick label  [P]"),
        ("✥",  "pan",      "Pan  [Space]"),
        ("⟲",  "_undo",    "Undo  [Ctrl+Z]"),
        ("⟳",  "_redo",    "Redo  [Ctrl+Y]"),
    ]

    def _select_tool(tid: str) -> None:
        S["tool"] = tid
        for k, b in _tbtn_refs.items():
            b.config(bg=C["sel"] if k == tid else C["btn"],
                     fg="white"   if k == tid else C["fg"])
        _tips = {"brush": "Brush — paint to mark rocks",
                 "eraser": "Eraser — remove marks",
                 "fill":   "Fill — flood-fill a rock region",
                 "pick":   "Pick — click rock to select whole region",
                 "pan":    "Pan — drag to move the view"}
        status_var.set(_tips.get(tid, f"Tool: {tid}"))

    for col, (icon, tid, _tip) in enumerate(_TOOLS):
        if tid in ("_undo", "_redo"):
            cmd = (lambda: _undo()) if tid == "_undo" else (lambda: _redo())
        elif tid == "deselect":
            cmd = lambda: _set_active_layer("base")
        elif tid == "add_pt":
            cmd = lambda: _select_tool("fill")
        elif tid in ("brush", "fill", "pick", "pan", "eraser"):
            cmd = lambda t=tid: _select_tool(t)
        else:
            cmd = lambda: None
        btn = tk.Button(
            tool_bar, text=icon, command=cmd,
            font=("Segoe UI Symbol", 12), width=2, height=1,
            bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
            activebackground=C["sel"], activeforeground="white",
            cursor="hand2",
        )
        btn.grid(row=0, column=col, padx=2, pady=2)
        _tbtn_refs[tid] = btn

    _select_tool("brush")
    _sep(panel)

    # Layer controls
    _section_label(panel, "layer controls")

    def _ctrl_row(lbl: str) -> tk.Frame:
        row = tk.Frame(panel, bg=C["panel"])
        row.pack(fill="x", padx=8, pady=1)
        tk.Label(row, text=lbl, width=16, anchor="w",
                 fg=C["fg"], bg=C["panel"], font=("Segoe UI", 9)).pack(side="left")
        return row

    # Opacity.
    orow = _ctrl_row("opacity:")
    tk.Scale(orow, variable=opacity_var, from_=0.0, to=1.0, resolution=0.05,
             orient="horizontal", showvalue=True, length=90,
             bg=C["panel"], fg=C["fg"], troughcolor=C["sep"],
             highlightthickness=0, sliderlength=10, bd=0,
             command=lambda _v: _request_redraw(True)).pack(side="left")

    # Blending.
    brow = _ctrl_row("blending:")
    blend_cb = ttk.Combobox(
        brow,
        values=["translucent", "additive", "opaque"],
        state="readonly",
        width=10,
        font=("Segoe UI", 9),
        textvariable=blend_var,
    )
    blend_cb.pack(side="left", padx=(4, 0))

    # label / mode row  (coloured swatch + -/label/+)
    lrow = _ctrl_row("label:")
    _swatch_cv = tk.Canvas(lrow, width=16, height=12, bg=C["panel"], highlightthickness=0)
    _swatch_cv.create_rectangle(0, 0, 16, 12, fill=C["green"], outline="", tags="sw")
    _swatch_cv.pack(side="left", padx=(4, 2))
    mode_minus_btn = tk.Button(
        lrow, text="−", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0, font=("Segoe UI", 10)
    )
    mode_minus_btn.pack(side="left")
    _mode_lbl = tk.Label(lrow, text="add", fg="white", bg=C["panel"],
                          font=("Segoe UI", 9, "bold"), width=6)
    _mode_lbl.pack(side="left")
    mode_plus_btn = tk.Button(
        lrow, text="+", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0, font=("Segoe UI", 10)
    )
    mode_plus_btn.pack(side="left")

    # Brush size.
    bsrow = _ctrl_row("brush size:")
    _bs_scale = tk.Scale(bsrow, variable=brush_var, from_=1, to=80, resolution=1,
                          orient="horizontal", showvalue=False, length=80,
                          bg=C["panel"], fg=C["fg"], troughcolor=C["sep"],
                          highlightthickness=0, sliderlength=10, bd=0)
    _bs_scale.pack(side="left")
    _bs_lbl = tk.Label(bsrow, textvariable=brush_var, fg=C["fg"], bg=C["panel"],
                        font=("Segoe UI", 9), width=3)
    _bs_lbl.pack(side="left", padx=2)
    tk.Button(bsrow, text="−", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
              command=lambda: brush_var.set(max(1, brush_var.get() - 1))).pack(side="left", padx=1)
    tk.Button(bsrow, text="+", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
              command=lambda: brush_var.set(min(80, brush_var.get() + 1))).pack(side="left")

    # Color mode.
    cmrow = _ctrl_row("color mode:")
    cm_cb = ttk.Combobox(
        cmrow,
        values=["auto", "cycle", "selection"],
        state="readonly",
        width=10,
        font=("Segoe UI", 9),
        textvariable=color_mode_var,
    )
    cm_cb.pack(side="left", padx=(4, 0))

    # Contour.
    corow = _ctrl_row("contour:")
    contour_minus_btn = tk.Button(corow, text="−", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0)
    contour_minus_btn.pack(side="left")
    contour_lbl = tk.Label(corow, text="  0  ", fg=C["fg"], bg=C["panel"], font=("Segoe UI", 9))
    contour_lbl.pack(side="left")
    contour_plus_btn = tk.Button(corow, text="+", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0)
    contour_plus_btn.pack(side="left")

    # N edit dim.
    nerow = _ctrl_row("n edit dim:")
    edit_minus_btn = tk.Button(nerow, text="−", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0)
    edit_minus_btn.pack(side="left")
    edit_dim_lbl = tk.Label(nerow, text="  2  ", fg=C["fg"], bg=C["panel"], font=("Segoe UI", 9))
    edit_dim_lbl.pack(side="left")
    edit_plus_btn = tk.Button(nerow, text="+", width=2, bg=C["btn"], fg=C["fg"], relief="flat", bd=0)
    edit_plus_btn.pack(side="left")

    # contiguous / preserve labels / show
    for lbl, var in [("contiguous:", contiguous_var),
                     ("preserve labels:", preserve_var),
                     ("show:", show_seg_var)]:
        rr = _ctrl_row(lbl)
        tk.Checkbutton(rr, variable=var, bg=C["panel"], fg=C["fg"],
                       selectcolor=C["btn"], activebackground=C["panel"],
                       bd=0, command=lambda: _request_redraw(True)).pack(side="left", padx=(4, 0))

    _sep(panel)

    # Layer list
    _section_label(panel, "layer list")

    # layer action buttons row
    la_row = tk.Frame(panel, bg=C["panel"])
    la_row.pack(fill="x", padx=8, pady=(2, 4))
    la_brush_btn = tk.Button(la_row, text="✎", bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
                             font=("Segoe UI Symbol", 11), width=3,
                             activebackground=C["btn_h"], cursor="hand2")
    la_brush_btn.pack(side="left", padx=2)
    la_vis_btn = tk.Button(la_row, text="▾", bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
                           font=("Segoe UI Symbol", 11), width=3,
                           activebackground=C["btn_h"], cursor="hand2")
    la_vis_btn.pack(side="left", padx=2)
    la_clear_btn = tk.Button(la_row, text="🗑", bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
                             font=("Segoe UI Symbol", 11), width=3,
                             activebackground=C["btn_h"], cursor="hand2")
    la_clear_btn.pack(side="left", padx=2)

    # Which layer row is highlighted
    _active_layer = {"id": "add"}
    _layer_row_widgets: dict[str, tk.Frame] = {}
    _layer_name_widgets: dict[str, tk.Label] = {}
    _layer_eye_widgets: dict[str, tk.Label] = {}
    # Placeholder until the real renderer is defined lower in the function.
    def _request_redraw(_full: bool = False) -> None:
        return

    def _set_mode(mode: str) -> None:
        S["mode"] = "add" if mode not in ("add", "delete") else mode
        S["active_layer"] = S["mode"]
        col = C["green"] if S["mode"] == "add" else C["red"]
        _swatch_cv.delete("sw")
        _swatch_cv.create_rectangle(0, 0, 16, 12, fill=col, outline="", tags="sw")
        _mode_lbl.config(text=S["mode"])
        _request_redraw()

    def _set_active_layer(layer_id: str) -> None:
        S["active_layer"] = layer_id
        _active_layer["id"] = layer_id
        for lid, rw in _layer_row_widgets.items():
            bg = C["sel"] if lid == layer_id else C["panel2"]
            rw.config(bg=bg)
            for child in rw.winfo_children():
                try:
                    child.config(bg=bg)
                except Exception:
                    pass
        # Update mode.
        for lid, nm in _layer_name_widgets.items():
            nm.config(fg="white" if lid == layer_id else C["fg"])
        if layer_id in ("add", "delete"):
            if layer_id == "add":
                show_add_var.set(True)
            else:
                show_del_var.set(True)
            _set_mode(layer_id)
        _select_tool("brush")

    def _make_layer_row(layer_id: str, name: str, color: str,
                        type_icon: str, vis_var: tk.BooleanVar) -> None:
        bg = C["sel"] if layer_id == _active_layer["id"] else C["panel2"]
        row = tk.Frame(panel, bg=bg, cursor="hand2")
        row.pack(fill="x", padx=4, pady=1)
        _layer_row_widgets[layer_id] = row

        # Visibility icon.
        eye_lbl = tk.Label(row, text="👁", bg=bg, fg=C["fg"],
                            font=("Segoe UI", 10), cursor="hand2", width=2)
        eye_lbl.pack(side="left", padx=(4, 0))
        _layer_eye_widgets[layer_id] = eye_lbl

        def _toggle_vis(lid=layer_id, vv=vis_var):
            vv.set(not vv.get())
            eye_lbl.config(text="👁" if vv.get() else "◌")
            _request_redraw(True)
        eye_lbl.bind("<Button-1>", lambda _e, lid=layer_id, vv=vis_var: _toggle_vis(lid, vv))

        # colour swatch (label layers only)
        if color:
            sw = tk.Canvas(row, width=16, height=12, bg=bg, highlightthickness=0)
            sw.create_rectangle(0, 0, 16, 12, fill=color, outline="")
            sw.pack(side="left", padx=2)

        # Layer name.
        fg_txt = "white" if layer_id == _active_layer["id"] else C["fg"]
        name_lbl = tk.Label(row, text=name, fg=fg_txt, bg=bg,
                             font=("Segoe UI", 9), anchor="w")
        name_lbl.pack(side="left", fill="x", expand=True, padx=4)
        _layer_name_widgets[layer_id] = name_lbl

        # Layer type icon.
        tk.Label(row, text=type_icon, fg=C["fg_dim"], bg=bg,
                 font=("Segoe UI Symbol", 9), width=2).pack(side="right", padx=(0, 4))

        for widget in (row, name_lbl):
            widget.bind("<Button-1>", lambda _e, lid=layer_id: _set_active_layer(lid))

    _make_layer_row("add",    "add_rocks",    C["green"], "✎", show_add_var)
    _make_layer_row("delete", "delete_rocks", C["red"],   "✎", show_del_var)
    _make_layer_row("base",   "segmentation", "",         "⬜", show_seg_var)
    _make_layer_row("img",    "image",        "",         "🖼", show_img_var)
    _set_mode("add")

    def _step_mode(delta: int) -> None:
        if delta < 0:
            _set_active_layer("add")
        else:
            _set_active_layer("delete")

    mode_minus_btn.config(command=lambda: _step_mode(-1))
    mode_plus_btn.config(command=lambda: _step_mode(1))

    def _set_contour(delta: int) -> None:
        contour_var.set(max(0, min(8, int(contour_var.get()) + delta)))
        contour_lbl.config(text=f" {int(contour_var.get()):2d} ")
        _request_redraw(True)

    contour_minus_btn.config(command=lambda: _set_contour(-1))
    contour_plus_btn.config(command=lambda: _set_contour(1))

    def _set_edit_dim(delta: int) -> None:
        edit_dim_var.set(max(1, min(3, int(edit_dim_var.get()) + delta)))
        edit_dim_lbl.config(text=f" {int(edit_dim_var.get()):2d} ")

    edit_minus_btn.config(command=lambda: _set_edit_dim(-1))
    edit_plus_btn.config(command=lambda: _set_edit_dim(1))

    def _toggle_all_visibility() -> None:
        any_hidden = not (show_add_var.get() and show_del_var.get() and show_seg_var.get() and show_img_var.get())
        show_add_var.set(any_hidden)
        show_del_var.set(any_hidden)
        show_seg_var.set(any_hidden)
        show_img_var.set(any_hidden)
        for lid, eye in _layer_eye_widgets.items():
            var_map = {"add": show_add_var, "delete": show_del_var, "base": show_seg_var, "img": show_img_var}
            eye.config(text="👁" if var_map[lid].get() else "◌")
        _request_redraw(True)

    def _clear_active_layer() -> None:
        lid = S.get("active_layer", "add")
        if lid == "add":
            add_mask.fill(0)
        elif lid == "delete":
            del_mask.fill(0)
        _request_redraw()

    la_brush_btn.config(command=lambda: _select_tool("brush"))
    la_vis_btn.config(command=_toggle_all_visibility)
    la_clear_btn.config(command=_clear_active_layer)

    _sep(panel)

    # Save / Cancel
    save_btn = tk.Button(panel, text="✔  Save Review",
                          bg="#1e6823", fg="white", relief="flat", bd=0,
                          font=("Segoe UI", 10, "bold"), padx=10, pady=6,
                          cursor="hand2", activebackground="#28882e")
    save_btn.pack(fill="x", padx=8, pady=(6, 2))

    cancel_btn = tk.Button(panel, text="✕  Close Without Saving",
                            bg=C["btn"], fg=C["fg"], relief="flat", bd=0,
                            font=("Segoe UI", 9), padx=10, pady=5, cursor="hand2",
                            activebackground=C["btn_h"])
    cancel_btn.pack(fill="x", padx=8, pady=(0, 8))

    # Canvas Area
    canvas_outer = tk.Frame(main_frame, bg=C["bg"])
    canvas_outer.pack(side="left", fill="both", expand=True)

    cf = tk.Frame(canvas_outer, bg=C["bg"])
    cf.pack(fill="both", expand=True, padx=2, pady=2)

    hbar = tk.Scrollbar(cf, orient="horizontal")
    vbar = tk.Scrollbar(cf, orient="vertical")
    canvas = tk.Canvas(cf, bg=C["bg"], highlightthickness=0,
                        xscrollcommand=hbar.set, yscrollcommand=vbar.set,
                        cursor="crosshair")
    hbar.config(command=canvas.xview)
    vbar.config(command=canvas.yview)
    hbar.pack(side="bottom", fill="x")
    vbar.pack(side="right",  fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    img_id = canvas.create_image(0, 0, anchor="nw", tags="img")

    # Status bar.
    sb = tk.Frame(canvas_outer, bg="#111111")
    sb.pack(fill="x")
    tk.Label(sb, textvariable=status_var, fg=C["fg_dim"], bg="#111111",
             font=("Segoe UI", 8), anchor="w").pack(side="left", padx=8, pady=2)

    # Render
    def _compose() -> np.ndarray:
        alpha = float(opacity_var.get())
        frame = rgb.astype(np.float32) if show_img_var.get() else np.zeros((h, w, 3), np.float32)
        if show_seg_var.get() and max_lbl > 0:
            idx = base_labels > 0
            labels_rgb = base_color.astype(np.float32)
            cmode = str(color_mode_var.get())
            if cmode == "selection":
                pick = int(S.get("picked_label", 0))
                labels_rgb = np.zeros_like(labels_rgb)
                if pick > 0:
                    sel = base_labels == pick
                    labels_rgb[sel] = np.array([255, 215, 0], dtype=np.float32)
            elif cmode == "cycle":
                labels_rgb = np.roll(labels_rgb, shift=1, axis=-1)

            blend = str(blend_var.get())
            if blend == "opaque":
                frame[idx] = labels_rgb[idx]
            elif blend == "additive":
                frame[idx] = np.clip(frame[idx] + alpha * labels_rgb[idx], 0, 255)
            else:  # translucent
                frame[idx] = (1.0 - alpha) * frame[idx] + alpha * labels_rgb[idx]

            edge_map = edge
            cpx = int(contour_var.get())
            if cpx > 0:
                kernel = np.ones((2 * cpx + 1, 2 * cpx + 1), dtype=np.uint8)
                edge_map = cv2.dilate(edge.astype(np.uint8), kernel, iterations=1) > 0
            frame[edge_map] = [58, 134, 255]
        if show_add_var.get() and add_mask.any():
            ia = add_mask > 0
            frame[ia] = 0.5 * frame[ia] + 0.5 * np.array([50, 205, 50], np.float32)
        if show_del_var.get() and del_mask.any():
            id_ = del_mask > 0
            frame[id_] = 0.5 * frame[id_] + 0.5 * np.array([220, 50, 50], np.float32)
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _render() -> None:
        S["pending"] = False
        z = S["zoom"]
        frame = _compose()
        sw = max(1, int(round(w * z)))
        sh = max(1, int(round(h * z)))
        interp = cv2.INTER_NEAREST if z >= 1.5 else cv2.INTER_LINEAR
        scaled = cv2.resize(frame, (sw, sh), interpolation=interp)
        cache["photo"] = ImageTk.PhotoImage(Image.fromarray(scaled))
        canvas.itemconfig(img_id, image=cache["photo"])
        canvas.config(scrollregion=(0, 0, sw, sh))
        status_var.set(
            f"Tool={S['tool']}  |  Mode={S['mode']}  |  Zoom={z:.2f}×  |  "
            f"Brush={brush_var.get()} px  |  Add={int(add_mask.sum())} px  |  Del={int(del_mask.sum())} px"
        )

    def _request_redraw(full: bool = False) -> None:
        if not S["pending"]:
            S["pending"] = True
            top.after(14, _render)

    # History
    def _push() -> None:
        history.append((add_mask.copy(), del_mask.copy()))
        if len(history) > 20:
            history.pop(0)
        future.clear()

    def _undo() -> None:
        if not history:
            return
        future.append((add_mask.copy(), del_mask.copy()))
        a, d = history.pop()
        add_mask[:] = a
        del_mask[:] = d
        _request_redraw()

    def _redo() -> None:
        if not future:
            return
        history.append((add_mask.copy(), del_mask.copy()))
        a, d = future.pop()
        add_mask[:] = a
        del_mask[:] = d
        _request_redraw()

    # Mouse / Tools
    def _img_xy(event) -> tuple[int, int]:
        z = S["zoom"]
        ix = int(canvas.canvasx(event.x) / z)
        iy = int(canvas.canvasy(event.y) / z)
        return max(0, min(w - 1, ix)), max(0, min(h - 1, iy))

    def _target() -> np.ndarray:
        return add_mask if S["mode"] == "add" else del_mask

    def _apply_preserve_rule() -> None:
        if not bool(preserve_var.get()):
            return
        if S["mode"] == "add":
            del_mask[add_mask > 0] = 0
        else:
            add_mask[del_mask > 0] = 0

    def _stroke(ix: int, iy: int) -> None:
        r   = max(1, int(brush_var.get()))
        tgt = _target()
        val = 0 if S["tool"] == "eraser" else 1
        lxy = S["last_xy"]
        if lxy is not None:
            lx, ly = lxy
            dist = max(abs(ix - lx), abs(iy - ly))
            for t in range(dist + 1):
                tx = int(lx + (ix - lx) * t / max(dist, 1))
                ty = int(ly + (iy - ly) * t / max(dist, 1))
                cv2.circle(tgt, (tx, ty), r, val, -1)
        else:
            cv2.circle(tgt, (ix, iy), r, val, -1)
        _apply_preserve_rule()
        S["last_xy"] = (ix, iy)

    def _fill_region(ix: int, iy: int) -> None:
        lbl = int(base_labels[iy, ix])
        tgt = _target()
        S["picked_label"] = lbl
        if lbl > 0:
            if bool(contiguous_var.get()):
                tgt[base_labels == lbl] = 1
            else:
                tgt[base_labels > 0] = 1
        else:
            cv2.circle(tgt, (ix, iy), max(1, brush_var.get() * 3), 1, -1)
        _apply_preserve_rule()

    def _pick_region(ix: int, iy: int) -> None:
        lbl = int(base_labels[iy, ix])
        S["picked_label"] = lbl
        if lbl <= 0:
            return
        if S.get("active_layer") not in ("add", "delete"):
            _request_redraw()
            return
        tgt = _target()
        tgt[base_labels == lbl] = 1
        _apply_preserve_rule()
        _request_redraw()

    def _on_press(event) -> None:
        canvas.focus_set()
        tool = S["tool"]
        if tool == "pan":
            canvas.scan_mark(event.x, event.y)
            return
        ix, iy = _img_xy(event)
        if S.get("active_layer") not in ("add", "delete") and tool in ("brush", "eraser", "fill"):
            status_var.set("Select add_rocks or delete_rocks layer to edit.")
            return
        if tool == "fill":
            _push()
            _fill_region(ix, iy)
            _request_redraw()
        elif tool == "pick":
            _push()
            _pick_region(ix, iy)
        elif tool in ("brush", "eraser"):
            _push()
            S["drawing"] = True
            S["last_xy"] = None
            _stroke(ix, iy)
            _request_redraw()

    def _on_drag(event) -> None:
        if S["tool"] == "pan":
            canvas.scan_dragto(event.x, event.y, gain=1)
            return
        if S["drawing"] and S["tool"] in ("brush", "eraser"):
            ix, iy = _img_xy(event)
            _stroke(ix, iy)
            _request_redraw()

    def _on_release(_e) -> None:
        S["drawing"] = False
        S["last_xy"] = None

    def _on_wheel(event) -> None:
        f = 1.12 if event.delta > 0 else 1.0 / 1.12
        S["zoom"] = max(0.1, min(8.0, S["zoom"] * f))
        _request_redraw()

    def _space_press(_e) -> None:
        S["_prev_tool"] = S["tool"]
        S["tool"] = "pan"
        canvas.config(cursor="fleur")

    def _space_release(_e) -> None:
        S["tool"] = S.get("_prev_tool", "brush")
        canvas.config(cursor="crosshair")

    canvas.bind("<Button-1>",        _on_press)
    canvas.bind("<B1-Motion>",       _on_drag)
    canvas.bind("<ButtonRelease-1>", _on_release)
    canvas.bind("<MouseWheel>",      _on_wheel)
    canvas.bind("<Button-2>",        lambda e: canvas.scan_mark(e.x, e.y))
    canvas.bind("<B2-Motion>",       lambda e: canvas.scan_dragto(e.x, e.y, gain=1))

    top.bind("<Control-z>",       lambda _e: _undo())
    top.bind("<Control-y>",       lambda _e: _redo())
    top.bind("<Control-Z>",       lambda _e: _undo())
    top.bind("b",                 lambda _e: _select_tool("brush"))
    top.bind("B",                 lambda _e: _select_tool("brush"))
    top.bind("e",                 lambda _e: _select_tool("eraser"))
    top.bind("E",                 lambda _e: _select_tool("eraser"))
    top.bind("f",                 lambda _e: _select_tool("fill"))
    top.bind("F",                 lambda _e: _select_tool("fill"))
    top.bind("p",                 lambda _e: _select_tool("pick"))
    top.bind("P",                 lambda _e: _select_tool("pick"))
    top.bind("<bracketleft>",     lambda _e: brush_var.set(max(1,  brush_var.get() - 2)))
    top.bind("<bracketright>",    lambda _e: brush_var.set(min(80, brush_var.get() + 2)))
    top.bind("<KeyPress-space>",  _space_press)
    top.bind("<KeyRelease-space>",_space_release)
    top.bind("a",                 lambda _e: _set_active_layer("add"))
    top.bind("d",                 lambda _e: _set_active_layer("delete"))
    blend_cb.bind("<<ComboboxSelected>>", lambda _e: _request_redraw(True))
    cm_cb.bind("<<ComboboxSelected>>", lambda _e: _request_redraw(True))
    opacity_var.trace_add("write", lambda *_: _request_redraw(True))
    show_seg_var.trace_add("write", lambda *_: _request_redraw(True))
    show_add_var.trace_add("write", lambda *_: _request_redraw())
    show_del_var.trace_add("write", lambda *_: _request_redraw())
    show_img_var.trace_add("write", lambda *_: _request_redraw(True))

    # Save / Cancel
    def _save() -> None:
        corrected, deleted_labels, added_count, delete_events = _apply_add_delete_corrections(
            base_labels=base_labels,
            add_binary=(add_mask > 0),
            delete_binary=(del_mask > 0),
            min_add_area=min_add_area,
            min_delete_touch=min_delete_touch,
            min_delete_overlap=min_delete_overlap,
        )
        result["payload"] = _save_finetune_outputs(
            image_path=image_path,
            input_mask_path=mask_path,
            output_dir=output_dir,
            stem=stem,
            basis=basis,
            base_count=base_count,
            corrected=corrected,
            deleted_labels=deleted_labels,
            added_count=added_count,
            delete_events=delete_events,
            min_delete_touch=min_delete_touch,
            min_delete_overlap=min_delete_overlap,
            min_add_area=min_add_area,
        )
        top.destroy()

    def _cancel() -> None:
        if messagebox.askyesno("Close", "Close without saving?"):
            top.destroy()

    save_btn.config(command=_save)
    cancel_btn.config(command=_cancel)

    _request_redraw()
    top.grab_set()
    top.focus_set()
    top.wait_window()
    return result["payload"]


def _count_rocks(mask: np.ndarray) -> int:
    if not isinstance(mask, np.ndarray) or mask.size == 0:
        return 0
    labels = np.unique(mask)
    labels = labels[labels > 0]
    return int(labels.size)


def _prepare_working_image(image_path: Path, output_path: Path, max_dim: int | None) -> tuple[Path, bool, tuple[int, int]]:
    """
    Optionally resize large images for faster segmentation.
    Returns: (working_image_path, resized_flag, original_hw)
    """
    image = io.imread(str(image_path))
    if image.ndim < 2:
        raise ValueError("Input image is invalid or unreadable.")
    h, w = int(image.shape[0]), int(image.shape[1])
    orig_hw = (h, w)

    if not max_dim or max_dim <= 0:
        return image_path, False, orig_hw

    longest = max(h, w)
    if longest <= max_dim:
        return image_path, False, orig_hw

    scale = float(max_dim) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    tmp_dir = output_path / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    working_path = tmp_dir / f"{image_path.stem}_working.png"
    io.imsave(str(working_path), resized)
    return working_path, True, orig_hw


def _prepare_output_dirs(output_root: Path, stem: str) -> dict[str, Path]:
    image_root = output_root / stem
    dirs = {
        "root": image_root,
        "tmp": image_root / "_tmp",
        "segmentation": image_root / "01_segmentation",
        "diagnostic": image_root / "02_diagnostic",
        "counts": image_root / "03_counts",
        "finetune": image_root / "04_finetune",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def process_image(
    image: str,
    output_dir: str,
    model_path: str | None = None,
    gpu: str | bool = "true",
    diameter: float | None = None,
    min_size: int = 15,
    edge_filter: float = 0.1,
    min_grain_size: float = 12,
    grid_resample: int | None = None,
    max_dimension: int | None = 3000,
    count_basis: str = "raw",
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Path]:
    def _notify(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    _notify(5, "Validating inputs...")
    image_path = Path(image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    _notify(10, "Preparing output folders...")
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    out_dirs = _prepare_output_dirs(output_path, stem)
    pred_dir = out_dirs["segmentation"] / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    _notify(15, "Checking image size...")
    working_image_path, was_resized, orig_hw = _prepare_working_image(image_path, out_dirs["tmp"], max_dimension)
    if was_resized:
        _notify(18, f"Large image detected. Resized for speed ({orig_hw[1]}x{orig_hw[0]}).")

    _notify(20, "Resolving model...")
    model_path_resolved = _resolve_model_path(model_path)
    use_gpu = gpu if isinstance(gpu, bool) else _str2bool(gpu)
    use_gpu = _resolve_gpu_flag(use_gpu)
    _notify(30, "Loading segmentation model...")
    model, model_path_resolved = _load_model_with_fallback(model_path_resolved, use_gpu)
    model_id = model_path_resolved.stem

    _notify(45, "Running segmentation...")
    predict_single_image(
        image_path=str(working_image_path),
        model=model,
        diameter=diameter,
        min_size=min_size,
        return_results=False,
        save_masks=True,
        tar_dir=str(pred_dir),
        model_id=model_id,
        mute=False,
    )
    _notify(70, "Building segmentation overlay...")

    working_stem = working_image_path.stem
    pred_mask_path = pred_dir / f"{working_stem}_{model_id}_pred.tif"
    if not pred_mask_path.exists():
        raise FileNotFoundError(f"Expected prediction mask was not created: {pred_mask_path}")

    # Output 1: colored segmentation overlay (similar to your first image).
    overlay_path = out_dirs["segmentation"] / f"{stem}_seg_overlay.png"
    fig1 = plt.figure(figsize=(10, 10))
    plotting.plot_single_img_pred(str(working_image_path), str(pred_mask_path), file_id=stem, alpha=0.5, bg_color="black")
    fig1.savefig(overlay_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig1)

    # Count tied to the first visualization image (raw segmentation overlay).
    mask = io.imread(str(pred_mask_path))
    raw_count = _count_rocks(mask)

    # Optional filtering/resampling for Output 2 (sampling/cleaning workflow).
    _notify(80, "Filtering grains...")
    filters = {
        "edge": [edge_filter > 0, float(edge_filter)],
        "px_cutoff": [min_grain_size > 0, float(min_grain_size)],
    }
    _, filtered_mask = grainsizing.filter_grains(
        labels=label(mask),
        properties=[
            "label",
            "area",
            "minor_axis_length",
            "major_axis_length",
            "centroid",
            "local_centroid",
        ],
        filters=filters,
        mask=mask.copy(),
        mute=True,
    )

    # Keep processing robust if filters remove everything or return invalid output.
    if not isinstance(filtered_mask, np.ndarray) or filtered_mask.size == 0:
        filtered_mask = mask.copy()

    if grid_resample and grid_resample > 0:
        _notify(88, "Resampling grains...")
        filtered_mask, _, _ = grainsizing.resample_masks(
            filtered_mask,
            filters=filters,
            method="wolman",
            grid_size=grid_resample,
            mute=True,
            snapping="nearest_outline",
        )

    _notify(92, "Counting rocks...")
    diagnostic_count = _count_rocks(filtered_mask)
    selected_count = raw_count if count_basis == "raw" else diagnostic_count

    _notify(94, "Saving diagnostics...")
    resampled_mask_path = out_dirs["diagnostic"] / f"{stem}_resampled_pred.tif"
    io.imsave(str(resampled_mask_path), filtered_mask.astype(np.uint16))

    # Output 2: diagnostic outline + axes view (similar to your second image).
    diagnostics_path = out_dirs["diagnostic"] / f"{stem}_resampled_axes_overlay.png"
    _save_axes_overlay(working_image_path, filtered_mask, diagnostics_path, title=f"{stem}_resampled_pred")

    counts_path = out_dirs["counts"] / f"{stem}_rock_counts.json"
    counts_payload = {
        "image": str(image_path),
        "working_image": str(working_image_path),
        "raw_count_first_image": raw_count,
        "diagnostic_count_second_image": diagnostic_count,
        "selected_count_basis": count_basis,
        "selected_count": selected_count,
        "resized_for_speed": was_resized,
        "original_size_hw": [int(orig_hw[0]), int(orig_hw[1])],
        "filters": {
            "edge_filter": float(edge_filter),
            "min_grain_size": float(min_grain_size),
            "grid_resample": int(grid_resample) if grid_resample else 0,
        },
    }

    numbered_overlay_path = out_dirs["segmentation"] / f"{stem}_numbered_overlay.png"
    _save_numbered_overlay(
        working_image_path,
        mask,
        numbered_overlay_path,
        title=f"{stem}_numbered_raw",
        count=raw_count,
    )
    counts_payload["numbered_overlay"] = str(numbered_overlay_path)

    numbered_diagnostic_path = out_dirs["diagnostic"] / f"{stem}_numbered_diagnostic_overlay.png"
    _save_numbered_overlay(
        working_image_path,
        filtered_mask,
        numbered_diagnostic_path,
        title=f"{stem}_numbered_diagnostic",
        count=diagnostic_count,
    )
    counts_payload["numbered_diagnostic_overlay"] = str(numbered_diagnostic_path)

    counts_path.write_text(json.dumps(counts_payload, indent=2), encoding="utf-8")
    model_version = str(model_id)
    _sync_artifact(local_path=image_path, sample_id=stem, category="images", model_version=model_version)
    _sync_artifact(local_path=overlay_path, sample_id=stem, category="images", model_version=model_version)
    _sync_artifact(local_path=numbered_overlay_path, sample_id=stem, category="images", model_version=model_version)
    _sync_artifact(local_path=diagnostics_path, sample_id=stem, category="images", model_version=model_version)
    _sync_artifact(local_path=numbered_diagnostic_path, sample_id=stem, category="images", model_version=model_version)
    _sync_artifact(local_path=pred_mask_path, sample_id=stem, category="masks", model_version=model_version)
    _sync_artifact(local_path=resampled_mask_path, sample_id=stem, category="masks", model_version=model_version)
    _notify(100, "Completed.")

    return {
        "overlay_path": overlay_path,
        "diagnostics_path": diagnostics_path,
        "mask_path": pred_mask_path,
        "diagnostic_mask_path": resampled_mask_path,
        "resampled_mask_path": resampled_mask_path,
        "resized_for_speed": was_resized,
        "original_size_hw": orig_hw,
        "working_image_path": working_image_path,
        "raw_count": raw_count,
        "diagnostic_count": diagnostic_count,
        "selected_count_basis": count_basis,
        "selected_count": selected_count,
        "counts_path": counts_path,
        "numbered_overlay_path": numbered_overlay_path,
        "numbered_diagnostic_path": numbered_diagnostic_path,
        "image_root_dir": out_dirs["root"],
        "finetune_dir": out_dirs["finetune"],
        "stem": stem,
    }


def launch_ui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import Image, ImageTk
    import threading
    import queue

    # colour palette
    UI = {
        "bg":        "#1e1e1e",
        "panel":     "#252526",
        "panel2":    "#2d2d30",
        "border":    "#3e3e42",
        "accent":    "#0e7aca",
        "accent2":   "#1a8fe3",
        "green":     "#4caf50",
        "green_d":   "#3d8b40",
        "red":       "#f44336",
        "fg":        "#d4d4d4",
        "fg_dim":    "#9d9d9d",
        "fg_head":   "#cccccc",
        "entry_bg":  "#3c3c3c",
        "btn":       "#3c3c3c",
        "btn_h":     "#505050",
        "card":      "#2a2a2e",
    }

    root = tk.Tk()
    root.title("Rock Segmentation Analyzer")
    root.geometry("900x680")
    root.configure(bg=UI["bg"])
    root.minsize(800, 580)
    root.resizable(True, True)

    # ttk style overrides so built-in widgets match dark theme
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TProgressbar", troughcolor=UI["panel2"], background=UI["accent"],
                    borderwidth=0, lightcolor=UI["accent"], darkcolor=UI["accent"])
    style.configure("TCombobox", fieldbackground=UI["entry_bg"], background=UI["btn"],
                    foreground=UI["fg"], selectbackground=UI["accent"],
                    arrowcolor=UI["fg"])
    style.map("TCombobox", fieldbackground=[("readonly", UI["entry_bg"])])

    image_var = tk.StringVar()
    output_var = tk.StringVar(value=str((Path.cwd() / "rock_outputs").resolve()))
    model_var = tk.StringVar()
    gpu_var = tk.BooleanVar(value=True)
    diameter_var = tk.StringVar(value="")
    min_size_var = tk.StringVar(value="15")
    edge_filter_var = tk.StringVar(value="0")
    min_grain_size_var = tk.StringVar(value="0")
    grid_resample_var = tk.StringVar(value="0")
    max_dimension_var = tk.StringVar(value="3000")
    count_basis_var = tk.StringVar(value="raw")
    fine_tune_var = tk.BooleanVar(value=False)
    status_var = tk.StringVar(value="Select an image and click  Analyze")
    progress_var = tk.DoubleVar(value=0.0)
    result_queue: "queue.Queue[tuple]" = queue.Queue()
    is_running = {"value": False}
    # Keep the latest successful run for the standalone fine-tune button.
    last_results: dict = {}

    def _browse_image() -> None:
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            image_var.set(path)

    def _browse_output() -> None:
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            output_var.set(path)

    def _browse_model() -> None:
        path = filedialog.askopenfilename(title="Select model file", filetypes=[("All files", "*.*")])
        if path:
            model_var.set(path)

    def _worker(
        image_path: str,
        out_dir: str,
        model_path: str | None,
        gpu_flag: bool,
        diameter: float | None,
        min_size: int,
        edge_filter: float,
        min_grain_size: float,
        grid_resample: int | None,
        max_dimension: int | None,
        count_basis: str,
    ) -> None:
        def _progress_cb(pct: int, msg: str) -> None:
            result_queue.put(("progress", pct, msg))

        try:
            results = process_image(
                image=image_path,
                output_dir=out_dir,
                model_path=model_path,
                gpu=gpu_flag,
                diameter=diameter,
                min_size=min_size,
                edge_filter=edge_filter,
                min_grain_size=min_grain_size,
                grid_resample=grid_resample,
                max_dimension=max_dimension,
                count_basis=count_basis,
                progress_cb=_progress_cb,
            )
            result_queue.put(("ok", results))
        except Exception as exc:
            result_queue.put(("err", exc, traceback.format_exc()))

    def _poll_worker() -> None:
        if not is_running["value"]:
            return

        try:
            item = result_queue.get_nowait()
        except queue.Empty:
            root.after(200, _poll_worker)
            return

        # Drain queue quickly so UI progress feels smooth.
        pending = [item]
        while True:
            try:
                pending.append(result_queue.get_nowait())
            except queue.Empty:
                break

        for current in pending:
            tag = current[0]
            if tag == "progress":
                if "running segmentation" in str(current[2]).lower():
                    if str(progress.cget("mode")) != "indeterminate":
                        progress.configure(mode="indeterminate")
                        progress.start(10)
                else:
                    if str(progress.cget("mode")) != "determinate":
                        progress.stop()
                        progress.configure(mode="determinate")
                progress_var.set(float(current[1]))
                status_var.set(str(current[2]))
            elif tag == "ok":
                progress.stop()
                progress.configure(mode="determinate")
                progress_var.set(100.0)
                results = current[1]
                # Save for the standalone fine-tune button.
                last_results.clear()
                last_results.update(results)
                # Refresh the results panel.
                raw_count_var.set(str(results.get("raw_count", "—")))
                diag_count_var.set(str(results.get("diagnostic_count", "—")))
                final_count_var.set(str(results.get("selected_count", "—")))
                ft_count_var.set("—")
                finetune_button.config(state="normal")
                resized_note = ""
                if results.get("resized_for_speed"):
                    oh, ow = results.get("original_size_hw", (None, None))
                    resized_note = f"  (resized from {ow}×{oh})"
                status_var.set(
                    f"✓ Done — {results.get('selected_count', '?')} rocks detected{resized_note}"
                )
                _update_preview(seg_preview_lbl, Path(results["overlay_path"]), "seg")
                _update_preview(diag_preview_lbl, Path(results["diagnostics_path"]), "diag")
                run_button.config(state="normal")
                is_running["value"] = False
            elif tag == "err":
                progress.stop()
                progress.configure(mode="determinate")
                run_button.config(state="normal")
                is_running["value"] = False
                exc = current[1]
                tb_text = current[2]
                status_var.set("Failed. See error dialog.")
                error_log = Path(output_var.get().strip() or Path.cwd().as_posix()) / "rock_visualizer_error.log"
                try:
                    error_log.parent.mkdir(parents=True, exist_ok=True)
                    error_log.write_text(tb_text, encoding="utf-8")
                except Exception:
                    pass
                messagebox.showerror("Error", str(exc))

        if is_running["value"]:
            root.after(200, _poll_worker)

    def _run() -> None:
        if is_running["value"]:
            return
        try:
            if not image_var.get().strip():
                raise ValueError("Please select an image.")
            if not output_var.get().strip():
                raise ValueError("Please select an output directory.")

            diameter = None if not diameter_var.get().strip() else float(diameter_var.get().strip())
            grid_resample = None if not grid_resample_var.get().strip() else int(grid_resample_var.get().strip())
            max_dimension = None if not max_dimension_var.get().strip() else int(max_dimension_var.get().strip())
            count_basis = count_basis_var.get().strip().lower() or "raw"
            min_size = int(min_size_var.get().strip())
            edge_filter = float(edge_filter_var.get().strip())
            min_grain_size = float(min_grain_size_var.get().strip())

            status_var.set("Processing... this can take a while.")
            progress_var.set(1.0)
            root.update_idletasks()
            run_button.config(state="disabled")
            is_running["value"] = True
            worker = threading.Thread(
                target=_worker,
                args=(
                    image_var.get().strip(),
                    output_var.get().strip(),
                    model_var.get().strip() or None,
                    gpu_var.get(),
                    diameter,
                    min_size,
                    edge_filter,
                    min_grain_size,
                    grid_resample,
                    max_dimension,
                    count_basis,
                ),
                daemon=True,
            )
            worker.start()
            root.after(200, _poll_worker)
        except Exception as exc:
            status_var.set("Failed. See error dialog.")
            error_log = Path(output_var.get().strip() or Path.cwd().as_posix()) / "rock_visualizer_error.log"
            try:
                error_log.parent.mkdir(parents=True, exist_ok=True)
                error_log.write_text(traceback.format_exc(), encoding="utf-8")
            except Exception:
                pass
            messagebox.showerror("Error", str(exc))

    # Helpers
    def _lbl(parent, text, dim=False, head=False):
        fg = UI["fg_dim"] if dim else (UI["fg_head"] if head else UI["fg"])
        return tk.Label(parent, text=text, fg=fg, bg=parent.cget("bg"),
                        font=("Segoe UI", 9))

    def _entry(parent, var, width=28):
        e = tk.Entry(parent, textvariable=var, width=width,
                     bg=UI["entry_bg"], fg=UI["fg"], insertbackground=UI["fg"],
                     relief="flat", bd=4, font=("Segoe UI", 9),
                     highlightthickness=1, highlightbackground=UI["border"],
                     highlightcolor=UI["accent"])
        return e

    def _btn(parent, text, cmd, accent=False, width=None):
        bg = UI["accent"]  if accent else UI["btn"]
        ab = UI["accent2"] if accent else UI["btn_h"]
        kw = {"width": width} if width else {}
        b = tk.Button(parent, text=text, command=cmd, bg=bg, fg="white",
                      activebackground=ab, activeforeground="white",
                      relief="flat", bd=0, font=("Segoe UI", 9),
                      padx=10, pady=5, cursor="hand2", **kw)
        return b

    def _section(parent, title):
        f = tk.Frame(parent, bg=UI["panel"])
        f.pack(fill="x", padx=0, pady=(8, 0))
        tk.Label(f, text=title.upper(), fg=UI["fg_dim"], bg=UI["panel"],
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(6, 2))
        tk.Frame(f, bg=UI["border"], height=1).pack(fill="x", padx=12)
        body = tk.Frame(f, bg=UI["panel"])
        body.pack(fill="x", padx=12, pady=6)
        return body

    def _file_row(parent, label_text, var, browse_cmd, note=None):
        row = tk.Frame(parent, bg=UI["panel"])
        row.pack(fill="x", pady=3)
        _lbl(row, label_text).pack(side="left", padx=(0, 8))
        _entry(row, var, width=52).pack(side="left", expand=True, fill="x")
        _btn(row, "Browse", browse_cmd).pack(side="left", padx=(6, 0))
        if note:
            _lbl(row, note, dim=True).pack(side="left", padx=(8, 0))

    def _param_row(parent, pairs):
        """pairs = [(label, var, width), ...]"""
        row = tk.Frame(parent, bg=UI["panel"])
        row.pack(fill="x", pady=3)
        for label_text, var, w in pairs:
            _lbl(row, label_text).pack(side="left", padx=(0, 4))
            _entry(row, var, width=w).pack(side="left", padx=(0, 16))
        return row

    # LAYOUT — HEADER
    header = tk.Frame(root, bg=UI["panel2"])
    header.pack(fill="x")
    tk.Label(header, text="🪨  Rock Segmentation Analyzer",
             fg="white", bg=UI["panel2"],
             font=("Segoe UI", 14, "bold")).pack(side="left", padx=18, pady=12)
    tk.Label(header, text="Cellpose · ImageGrains · Fine-Tune Editor",
             fg=UI["fg_dim"], bg=UI["panel2"],
             font=("Segoe UI", 9)).pack(side="left", pady=12)

    # scrollable body
    body_outer = tk.Frame(root, bg=UI["bg"])
    body_outer.pack(fill="both", expand=True)

    canvas_scroll = tk.Canvas(body_outer, bg=UI["bg"], highlightthickness=0)
    scrollbar = ttk.Scrollbar(body_outer, orient="vertical", command=canvas_scroll.yview)
    canvas_scroll.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas_scroll.pack(side="left", fill="both", expand=True)

    body = tk.Frame(canvas_scroll, bg=UI["bg"])
    _body_window = canvas_scroll.create_window((0, 0), window=body, anchor="nw")

    def _on_body_configure(event):
        canvas_scroll.configure(scrollregion=canvas_scroll.bbox("all"))
    def _on_canvas_resize(event):
        canvas_scroll.itemconfig(_body_window, width=event.width)
    body.bind("<Configure>", _on_body_configure)
    canvas_scroll.bind("<Configure>", _on_canvas_resize)
    canvas_scroll.bind_all("<MouseWheel>",
        lambda e: canvas_scroll.yview_scroll(int(-1 * (e.delta / 120)), "units"))

    # left/right columns
    cols = tk.Frame(body, bg=UI["bg"])
    cols.pack(fill="both", expand=True, padx=0)
    left  = tk.Frame(cols, bg=UI["bg"])
    left.pack(side="left", fill="both", expand=True)
    right = tk.Frame(cols, bg=UI["panel"], width=260)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)

    # SECTION 1: Input files
    s1 = _section(left, "1 · Input")
    _file_row(s1, "Image", image_var, _browse_image)
    _file_row(s1, "Output dir", output_var, _browse_output)
    _file_row(s1, "Model", model_var, _browse_model, note="(optional)")

    # SECTION 2: Segmentation parameters
    s2 = _section(left, "2 · Segmentation Parameters")

    gpu_row = tk.Frame(s2, bg=UI["panel"])
    gpu_row.pack(fill="x", pady=3)
    tk.Checkbutton(gpu_row, text="Use GPU (recommended)", variable=gpu_var,
                   bg=UI["panel"], fg=UI["fg"], selectcolor=UI["btn"],
                   activebackground=UI["panel"], font=("Segoe UI", 9)).pack(side="left")

    _param_row(s2, [
        ("Diameter (auto if blank)", diameter_var, 8),
        ("Min size", min_size_var, 6),
        ("Max dimension", max_dimension_var, 6),
    ])
    _param_row(s2, [
        ("Edge filter", edge_filter_var, 6),
        ("Min grain size", min_grain_size_var, 6),
        ("Grid resample", grid_resample_var, 6),
    ])

    cb_row = tk.Frame(s2, bg=UI["panel"])
    cb_row.pack(fill="x", pady=3)
    _lbl(cb_row, "Count basis").pack(side="left", padx=(0, 8))
    count_basis_combo = ttk.Combobox(cb_row, textvariable=count_basis_var,
                                      values=["raw", "diagnostic"],
                                      state="readonly", width=14,
                                      font=("Segoe UI", 9))
    count_basis_combo.pack(side="left")

    # SECTION 3: Actions
    s3 = _section(left, "3 · Run")

    ft_row = tk.Frame(s3, bg=UI["panel"])
    ft_row.pack(fill="x", pady=(2, 6))
    tk.Checkbutton(ft_row, text="Open Fine-Tune Editor automatically after segmentation",
                   variable=fine_tune_var, bg=UI["panel"], fg=UI["fg_dim"],
                   selectcolor=UI["btn"], activebackground=UI["panel"],
                   font=("Segoe UI", 9), state="disabled").pack(side="left")
    _lbl(ft_row, "(disabled: use the button)", dim=True).pack(side="left", padx=(8, 0))

    btn_row = tk.Frame(s3, bg=UI["panel"])
    btn_row.pack(fill="x", pady=(0, 4))
    run_button = _btn(btn_row, "▶  Analyze Image", _run, accent=True)
    run_button.pack(side="left")

    finetune_button = _btn(btn_row, "✏  Open Fine-Tune Editor",
                            lambda: _open_finetune_standalone())
    finetune_button.pack(side="left", padx=(10, 0))
    finetune_button.config(state="disabled")

    # Progress and status.
    prog_frame = tk.Frame(s3, bg=UI["panel"])
    prog_frame.pack(fill="x", pady=(6, 2))
    progress = ttk.Progressbar(prog_frame, orient="horizontal", length=500,
                                mode="determinate", maximum=100,
                                variable=progress_var, style="TProgressbar")
    progress.pack(fill="x", pady=(0, 4))
    tk.Label(prog_frame, textvariable=status_var, fg=UI["accent"],
             bg=UI["panel"], font=("Segoe UI", 9), anchor="w").pack(fill="x")

    # SECTION 4: Visual previews
    s4 = _section(left, "4 · Preview")
    preview_row = tk.Frame(s4, bg=UI["panel"])
    preview_row.pack(fill="x", pady=(2, 4))
    _lbl(preview_row, "Segmentation and diagnostic outputs appear here after each run.", dim=True).pack(
        anchor="w"
    )

    preview_refs = {"seg": None, "diag": None}
    cards = tk.Frame(s4, bg=UI["panel"])
    cards.pack(fill="both", expand=True)

    seg_card = tk.Frame(cards, bg=UI["card"], highlightthickness=1, highlightbackground=UI["border"])
    seg_card.pack(side="left", fill="both", expand=True, padx=(0, 6))
    _lbl(seg_card, "Segmentation Overlay", head=True).pack(anchor="w", padx=8, pady=(6, 4))
    seg_preview_lbl = tk.Label(
        seg_card,
        text="No segmentation preview yet",
        bg=UI["card"],
        fg=UI["fg_dim"],
        anchor="center",
    )
    seg_preview_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    diag_card = tk.Frame(cards, bg=UI["card"], highlightthickness=1, highlightbackground=UI["border"])
    diag_card.pack(side="left", fill="both", expand=True, padx=(6, 0))
    _lbl(diag_card, "Diagnostic Overlay", head=True).pack(anchor="w", padx=8, pady=(6, 4))
    diag_preview_lbl = tk.Label(
        diag_card,
        text="No diagnostic preview yet",
        bg=UI["card"],
        fg=UI["fg_dim"],
        anchor="center",
    )
    diag_preview_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    # RIGHT PANEL: Results card
    tk.Label(right, text="RESULTS", fg=UI["fg_dim"], bg=UI["panel"],
             font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=12, pady=(14, 4))
    tk.Frame(right, bg=UI["border"], height=1).pack(fill="x", padx=8)

    results_frame = tk.Frame(right, bg=UI["panel"])
    results_frame.pack(fill="both", expand=True, padx=8, pady=8)

    raw_count_var        = tk.StringVar(value="—")
    diag_count_var       = tk.StringVar(value="—")
    final_count_var      = tk.StringVar(value="—")
    ft_count_var         = tk.StringVar(value="—")

    def _result_metric(label, var, big=False):
        f = tk.Frame(results_frame, bg=UI["card"], pady=6)
        f.pack(fill="x", pady=3)
        tk.Label(f, text=label, fg=UI["fg_dim"], bg=UI["card"],
                 font=("Segoe UI", 8)).pack(anchor="w", padx=10)
        tk.Label(f, textvariable=var, fg="white" if not big else UI["accent"],
                 bg=UI["card"],
                 font=("Segoe UI", 22 if big else 14, "bold")).pack(anchor="w", padx=10, pady=(0, 4))

    _result_metric("Raw count (all grains)", raw_count_var)
    _result_metric("Diagnostic count (filtered)", diag_count_var)
    _result_metric("Selected count", final_count_var, big=True)
    tk.Frame(results_frame, bg=UI["border"], height=1).pack(fill="x", pady=6)
    _result_metric("Fine-tuned count", ft_count_var, big=True)

    _btn(results_frame, "📂  Open Output Folder",
         lambda: _open_folder(), width=22).pack(fill="x", pady=(8, 2))

    # FOOTER
    footer = tk.Frame(root, bg=UI["panel2"])
    footer.pack(fill="x", side="bottom")
    tk.Label(footer, text="Rock Segmentation Analyzer  ·  Powered by Cellpose & ImageGrains",
             fg=UI["fg_dim"], bg=UI["panel2"],
             font=("Segoe UI", 8)).pack(pady=5)

    # Callbacks that need UI references
    def _open_folder():
        out = output_var.get().strip()
        if out and Path(out).exists():
            import subprocess
            subprocess.Popen(f'explorer "{Path(out)}"')

    def _update_preview(target_label, image_path: Path, ref_key: str) -> None:
        try:
            if not image_path.exists():
                target_label.config(text=f"Missing file:\n{image_path.name}", image="")
                preview_refs[ref_key] = None
                return
            pil_img = Image.open(image_path).convert("RGB")
            # Keep previews responsive and consistent in size.
            pil_img.thumbnail((520, 260), Image.Resampling.LANCZOS)
            tk_img = ImageTk.PhotoImage(pil_img)
            target_label.config(image=tk_img, text="")
            preview_refs[ref_key] = tk_img
        except Exception:
            target_label.config(text=f"Preview error:\n{image_path.name}", image="")
            preview_refs[ref_key] = None

    def _open_finetune_standalone():
        r = last_results
        if not r:
            messagebox.showwarning("Fine-Tune", "Run the analyzer first.")
            return
        basis = str(r.get("selected_count_basis", "raw"))
        mask_for_review = (
            Path(r["mask_path"]) if basis == "raw"
            else Path(r["diagnostic_mask_path"])
        )
        status_var.set("Opening Fine-Tune Editor…")
        review = _open_builtin_finetune_editor(
            image_path=Path(r["working_image_path"]),
            mask_path=mask_for_review,
            output_dir=Path(r["finetune_dir"]),
            stem=str(r["stem"]),
            basis=basis,
        )
        if review:
            ft_count_var.set(str(review.get("corrected_count", "—")))
            status_var.set(f"Fine-tune saved. Corrected count: {review.get('corrected_count')}")
        else:
            status_var.set("Fine-tune editor closed without saving.")

    root.mainloop()


def launch_qt_ui() -> None:
    try:
        from PySide6.QtCore import Qt, QThread, Signal, QSize, QTimer, QPoint, QPointF
        from PySide6.QtGui import (
            QPixmap, QFont, QColor, QPalette, QIcon, QCursor, QImage,
            QShortcut, QKeySequence, QPainter, QPainterPath, QPen, QTransform,
        )
        from PySide6.QtWidgets import (
            QApplication,
            QCheckBox,
            QColorDialog,
            QComboBox,
            QDialog,
            QFileDialog,
            QFrame,
            QGraphicsDropShadowEffect,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QMainWindow,
            QMessageBox,
            QInputDialog,
            QPushButton,
            QProgressBar,
            QScrollArea,
            QSlider,
            QSizePolicy,
            QSpacerItem,
            QSplitter,
            QStatusBar,
            QVBoxLayout,
            QWidget,
        )
    except Exception as exc:
        raise RuntimeError(
            "PySide6 is not installed.  Run:  pip install PySide6"
        ) from exc

    # Global stylesheet
    # Inspired by Napari's dark theme: tight colours, rounded corners, subtle
    # borders, clean typography.
    GLOBAL_QSS = """
    /* ── base ─────────────────────────────────────────────────────────── */
    * { font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif; }
    QMainWindow, QWidget#central { background: #0f1114; }

    /* ── cards ────────────────────────────────────────────────────────── */
    QFrame#card {
        background: #1b1e23;
        border: 1px solid #2b2f38;
        border-radius: 10px;
    }
    QFrame#cardInner {
        background: transparent;
        border: none;
    }

    /* ── section headers ──────────────────────────────────────────────── */
    QLabel#sectionTitle {
        color: #8b919a;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.2px;
        padding: 0;
    }

    /* ── labels ───────────────────────────────────────────────────────── */
    QLabel          { color: #c5cad3; font-size: 12px; background: transparent; }
    QLabel#dimLabel { color: #6b7280; font-size: 11px; }
    QLabel#bigNum   { color: #60a5fa; font-size: 32px; font-weight: 800; }
    QLabel#greenNum { color: #34d399; font-size: 28px; font-weight: 800; }
    QLabel#metricCaption { color: #6b7280; font-size: 10px; font-weight: 600; }

    /* ── inputs ───────────────────────────────────────────────────────── */
    QLineEdit {
        background: #161920;
        border: 1px solid #2b2f38;
        border-radius: 6px;
        padding: 6px 10px;
        color: #c5cad3;
        font-size: 12px;
        selection-background-color: #2563eb;
    }
    QLineEdit:focus { border-color: #3b82f6; }
    QComboBox {
        background: #161920;
        border: 1px solid #2b2f38;
        border-radius: 6px;
        padding: 5px 10px;
        color: #c5cad3;
        font-size: 12px;
    }
    QComboBox::drop-down { border: none; width: 24px; }
    QComboBox::down-arrow { image: none; border-left: 4px solid transparent;
        border-right: 4px solid transparent; border-top: 5px solid #6b7280; }
    QComboBox QAbstractItemView { background: #1b1e23; color: #c5cad3;
        selection-background-color: #2563eb; border: 1px solid #2b2f38; }

    QCheckBox { color: #c5cad3; spacing: 6px; font-size: 12px; background: transparent; }
    QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px;
        border: 1px solid #3b4252; background: #161920; }
    QCheckBox::indicator:checked { background: #3b82f6; border-color: #3b82f6; }

    /* ── buttons ──────────────────────────────────────────────────────── */
    QPushButton {
        background: #1f2937;
        border: 1px solid #2b2f38;
        border-radius: 6px;
        padding: 7px 16px;
        color: #c5cad3;
        font-size: 12px;
        font-weight: 600;
    }
    QPushButton:hover   { background: #2b3544; border-color: #3b82f6; }
    QPushButton:pressed { background: #1e293b; }
    QPushButton:disabled{ color: #4b5563; border-color: #1f2937; }
    QPushButton#accent {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
            stop:0 #2563eb, stop:1 #3b82f6);
        border: none;
        color: white;
        padding: 8px 24px;
        font-size: 13px;
    }
    QPushButton#accent:hover {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
            stop:0 #3b82f6, stop:1 #60a5fa);
    }
    QPushButton#accent:disabled { background: #1e3a5f; color: #4b5563; }
    QPushButton#green {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
            stop:0 #059669, stop:1 #10b981);
        border: none; color: white; padding: 8px 22px; font-size: 13px;
    }
    QPushButton#green:hover {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
            stop:0 #10b981, stop:1 #34d399);
    }
    QPushButton#green:disabled { background: #064e3b; color: #4b5563; }
    QPushButton#danger {
        background: transparent;
        border: 1px solid #ef4444;
        color: #ef4444;
        padding: 6px 22px;
        font-size: 12px;
        border-radius: 6px;
    }
    QPushButton#danger:hover {
        background: rgba(239,68,68,0.12);
        border-color: #f87171;
        color: #f87171;
    }
    QPushButton#danger:disabled { border-color: #374151; color: #374151; }
    QPushButton#ghost {
        background: transparent;
        border: 1px solid #374151;
        color: #9ca3af;
        padding: 5px 16px;
        font-size: 11px;
        border-radius: 6px;
    }
    QPushButton#ghost:hover {
        background: rgba(255,255,255,0.05);
        border-color: #4b5563;
        color: #d1d5db;
    }
    QPushButton#ghost:disabled { border-color: #1f2937; color: #374151; }
    QPushButton#smallBtn {
        padding: 5px 12px;
        font-size: 11px;
        border-radius: 5px;
    }

    /* ── progress ─────────────────────────────────────────────────────── */
    QProgressBar {
        background: #161920;
        border: 1px solid #2b2f38;
        border-radius: 5px;
        text-align: center;
        color: #6b7280;
        font-size: 11px;
        max-height: 14px;
        min-height: 14px;
    }
    QProgressBar::chunk {
        background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
            stop:0 #2563eb, stop:1 #60a5fa);
        border-radius: 4px;
    }

    /* ── scrollbars ───────────────────────────────────────────────────── */
    QScrollArea          { border: none; background: transparent; }
    QScrollBar:vertical  { width: 8px; background: transparent; }
    QScrollBar::handle:vertical   { background: #2b2f38; border-radius: 4px; min-height: 30px; }
    QScrollBar::handle:vertical:hover { background: #3b4252; }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

    /* ── status bar ───────────────────────────────────────────────────── */
    QStatusBar       { background: #131519; color: #6b7280; font-size: 11px; border-top: 1px solid #1f2328; }
    QStatusBar QLabel{ color: #6b7280; font-size: 11px; background: transparent; }

    /* ── splitter ─────────────────────────────────────────────────────── */
    QSplitter::handle { background: #1f2328; }

    /* ── preview placeholder ──────────────────────────────────────────── */
    QLabel#previewPlaceholder {
        background: #131519;
        border: 1px dashed #2b2f38;
        border-radius: 8px;
        color: #4b5563;
        font-size: 12px;
    }
    QLabel#previewImage {
        background: #0f1114;
        border: 1px solid #2b2f38;
        border-radius: 8px;
    }

    /* ── separators ───────────────────────────────────────────────────── */
    QFrame#sep { background: #1f2328; max-height: 1px; min-height: 1px; border: none; }

    /* ── tab widget (overridable per-instance) ─────────────────────── */
    QTabWidget::pane { background: #1b1e23; border: 1px solid #2b2f38; }
    QTabBar::tab { background: #161920; color: #6b7280; padding: 8px 20px;
        border: 1px solid #2b2f38; border-bottom: none; font-weight: 600; }
    QTabBar::tab:selected { background: #1b1e23; color: #e5e7eb; }
    QTabBar::tab:hover:!selected { background: #1f2328; color: #c5cad3; }
    """

    # Helper widgets
    class DownwardComboBox(QComboBox):
        """Force popup placement below the widget for consistent UX."""
        def showPopup(self):
            super().showPopup()
            popup = self.view().window()
            g = self.mapToGlobal(QPoint(0, self.height()))
            popup.move(g)

    class ClickableImageLabel(QLabel):
        """Thumbnail preview that opens a full-size viewer on click."""
        clicked = Signal(str, str)

        def __init__(self, title: str, parent: QWidget | None = None):
            super().__init__(parent)
            self._title = title
            self._path = ""
            self.setObjectName("previewPlaceholder")
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.setText(f"{title}\nRun analysis to see preview")
            self.setMinimumSize(240, 160)
            self.setSizePolicy(QSizePolicy.Policy.Expanding,
                               QSizePolicy.Policy.Expanding)
            self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        def set_image_path(self, path: str) -> None:
            self._path = path
            pm = QPixmap(path)
            if pm.isNull():
                self.setObjectName("previewPlaceholder")
                self.setStyleSheet(self.styleSheet())
                self.setText(f"{self._title}\n(file not found)")
                self.setPixmap(QPixmap())
                return
            self.setObjectName("previewImage")
            self.setStyleSheet(self.styleSheet())
            w = max(self.width() - 16, 100)
            h = max(self.height() - 16, 80)
            scaled = pm.scaled(w, h,
                               Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
            self.setPixmap(scaled)
            self.setText("")
            self.setToolTip(f"Click to enlarge — {path}")

        def resizeEvent(self, event):
            super().resizeEvent(event)
            if self._path:
                self.set_image_path(self._path)

        def mousePressEvent(self, event):
            super().mousePressEvent(event)
            if self._path:
                self.clicked.emit(self._title, self._path)

    class ImagePreviewDialog(QDialog):
        """Modal preview popup with zoom + keyboard cycling across preview images."""
        def __init__(
            self,
            items: list[tuple[str, str]],
            start_index: int = 0,
            parent: QWidget | None = None,
        ):
            super().__init__(parent)
            self._items = [(str(t), str(p)) for t, p in items if str(p)]
            if not self._items:
                self._items = [("Preview", "")]
            self._idx = max(0, min(int(start_index), len(self._items) - 1))
            self._zoom = 1.0
            self._original_pm = QPixmap()

            self.setWindowTitle("Preview")
            self.resize(1200, 850)
            self.setStyleSheet("QDialog { background: #0f1114; }")
            self.setModal(True)
            self.setWindowModality(Qt.WindowModality.WindowModal)
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)

            self._scroll = QScrollArea(self)
            self._scroll.setWidgetResizable(False)
            self._scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._scroll.viewport().setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._scroll.installEventFilter(self)
            self._img_lbl = QLabel()
            self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._img_lbl.setStyleSheet("background: #0f1114;")
            self._img_lbl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._scroll.setWidget(self._img_lbl)
            layout.addWidget(self._scroll)

            # Bottom bar.
            self._bar = QLabel("  ")
            self._bar.setObjectName("dimLabel")
            self._bar.setFixedHeight(28)
            self._bar.setStyleSheet("background: #131519; color: #4b5563; padding-left: 12px;")
            layout.addWidget(self._bar)

            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self._set_current(self._idx, reset_zoom=False)
            QTimer.singleShot(50, lambda: (self._zoom_fit(), self.setFocus()))  # Fit + grab focus on open.

        def _set_current(self, idx: int, reset_zoom: bool = True) -> None:
            self._idx = int(max(0, min(idx, len(self._items) - 1)))
            title, image_path = self._items[self._idx]
            self._original_pm = QPixmap(image_path)
            self.setWindowTitle(title)
            if reset_zoom:
                self._zoom_fit()
            else:
                self._apply_zoom()

        def _cycle(self, direction: int) -> None:
            if not self._items:
                return
            nxt = (self._idx + int(direction)) % len(self._items)
            self._set_current(nxt, reset_zoom=True)
            self.setFocus()  # Ensure dialog keeps focus after cycling.

        def eventFilter(self, obj, event) -> bool:
            """Intercept arrow keys from scroll area so they cycle images."""
            if event.type() == event.Type.KeyPress:
                key = event.key()
                if key == Qt.Key.Key_Left:
                    self._cycle(-1)
                    return True
                if key == Qt.Key.Key_Right:
                    self._cycle(1)
                    return True
            return super().eventFilter(obj, event)

        def _apply_zoom(self) -> None:
            if self._original_pm.isNull():
                self._img_lbl.setPixmap(QPixmap())
                self._img_lbl.setText("Image not found.")
                return
            z = self._zoom
            sw = max(1, int(self._original_pm.width() * z))
            sh = max(1, int(self._original_pm.height() * z))
            pm = self._original_pm.scaled(
                sw, sh,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation if z < 2.0
                else Qt.TransformationMode.FastTransformation,
            )
            self._img_lbl.setPixmap(pm)
            self._img_lbl.setFixedSize(pm.size())
            _title, image_path = self._items[self._idx]
            self._bar.setText(
                f"  [{self._idx + 1}/{len(self._items)}]  Zoom: {z:.0%}  |  {image_path}"
            )

        def _zoom_fit(self) -> None:
            if self._original_pm.isNull():
                return
            vw = max(1, self._scroll.viewport().width() - 8)
            vh = max(1, self._scroll.viewport().height() - 8)
            self._zoom = min(vw / max(1, self._original_pm.width()),
                             vh / max(1, self._original_pm.height()))
            self._apply_zoom()

        def wheelEvent(self, event) -> None:
            delta = event.angleDelta().y()
            factor = 1.15 if delta > 0 else 1.0 / 1.15
            old_z = self._zoom
            new_z = max(0.05, min(10.0, old_z * factor))
            # Mouse position relative to the scroll viewport.
            pos = event.position()
            cx, cy = int(pos.x()), int(pos.y())
            hbar = self._scroll.horizontalScrollBar()
            vbar = self._scroll.verticalScrollBar()
            ix = (hbar.value() + cx) / old_z
            iy = (vbar.value() + cy) / old_z
            self._zoom = new_z
            self._apply_zoom()
            hbar.setValue(int(ix * new_z - cx))
            vbar.setValue(int(iy * new_z - cy))
            event.accept()

        def keyPressEvent(self, event) -> None:
            key = event.key()
            step = 60
            if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self._zoom = min(10.0, self._zoom * 1.2)
                self._apply_zoom()
            elif key == Qt.Key.Key_Minus:
                self._zoom = max(0.05, self._zoom / 1.2)
                self._apply_zoom()
            elif key == Qt.Key.Key_0:
                self._zoom = 1.0
                self._apply_zoom()
            elif key == Qt.Key.Key_9:
                self._zoom_fit()
            elif key == Qt.Key.Key_Left:
                self._cycle(-1)
            elif key == Qt.Key.Key_Right:
                self._cycle(1)
            elif key == Qt.Key.Key_Up:
                self._scroll.verticalScrollBar().setValue(
                    self._scroll.verticalScrollBar().value() - step)
            elif key == Qt.Key.Key_Down:
                self._scroll.verticalScrollBar().setValue(
                    self._scroll.verticalScrollBar().value() + step)
            else:
                super().keyPressEvent(event)

    class _PaintCanvas(QLabel):
        """Canvas that emits image-space coordinates (zoom-corrected)."""
        press_at = Signal(int, int)
        move_at = Signal(int, int)
        release_stroke = Signal()
        wheel_zoom = Signal(float, int, int)    # delta, center_x, center_y (widget coords)

        def __init__(self, parent: QWidget | None = None):
            super().__init__(parent)
            self._drawing = False
            self._zoom = 1.0
            self.setMouseTracking(True)
            self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        def _to_image(self, wx: float, wy: float) -> tuple[int, int]:
            z = max(self._zoom, 0.01)
            return int(wx / z), int(wy / z)

        def mousePressEvent(self, event):
            if event.button() == Qt.MouseButton.LeftButton:
                self._drawing = True
                ix, iy = self._to_image(event.position().x(), event.position().y())
                self.press_at.emit(ix, iy)
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self._drawing and (event.buttons() & Qt.MouseButton.LeftButton):
                ix, iy = self._to_image(event.position().x(), event.position().y())
                self.move_at.emit(ix, iy)
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if self._drawing and event.button() == Qt.MouseButton.LeftButton:
                self._drawing = False
                self.release_stroke.emit()
            super().mouseReleaseEvent(event)

        def wheelEvent(self, event):
            delta = event.angleDelta().y()
            self.wheel_zoom.emit(float(delta), int(event.position().x()), int(event.position().y()))
            event.accept()

    class EmbeddedFineTuneEditor(QWidget):
        """Canvas-only editor.  Tool controls live in the left side-panel."""
        applied = Signal(object)
        saved = Signal(object)
        status = Signal(str)

        def __init__(self, parent: QWidget | None = None):
            super().__init__(parent)
            self.image_path: Path | None = None
            self.mask_path: Path | None = None
            self.output_dir: Path | None = None
            self.stem: str | None = None
            self.basis: str = "raw"
            self.base_count: int = 0

            self.image_rgb: np.ndarray | None = None
            self.base_labels: np.ndarray | None = None
            self.add_mask: np.ndarray | None = None
            self.del_mask: np.ndarray | None = None
            self.mode: str = "add"
            self.tool: str = "brush"
            self.brush: int = 12
            self.opacity: float = 0.35
            self._last_xy: tuple[int, int] | None = None
            self._pan_last_xy: tuple[int, int] | None = None
            self._redraw_pending = False
            self.show_segmentation = True
            self.show_add = True
            self.show_delete = True
            self.show_image = True
            self._undo_stack: list[tuple[np.ndarray, np.ndarray]] = []
            self._redo_stack: list[tuple[np.ndarray, np.ndarray]] = []
            # --- rendering caches (avoid per-frame LUT / Canny) ---
            self._base_composite: np.ndarray | None = None  # uint8 RGB with seg overlay baked
            self._seg_lut: np.ndarray | None = None
            self._edge_mask: np.ndarray | None = None
            # Keep a small configurable add-color palette for side-panel compatibility.
            self.add_palette: list[tuple[int, int, int]] = [
                (20, 210, 120),
                (255, 159, 67),
                (255, 99, 132),
                (72, 201, 176),
                (120, 111, 255),
                (0, 210, 255),
                (176, 190, 197),
                (255, 214, 10),
            ]
            self.active_add_color_id: int = 1

            self.min_add_area = 12
            self.min_delete_touch = 8
            self.min_delete_overlap = 0.20
            self._zoom = 1.0
            self._zoom_min = 0.1
            self._zoom_max = 10.0
            self._rendered_pm: QPixmap | None = None   # unscaled pixmap cache

            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)

            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(False)
            self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.canvas = _PaintCanvas()
            self.canvas.setStyleSheet("background: #111318; border: 1px solid #2b2f38;")
            self.canvas.press_at.connect(self._press)
            self.canvas.move_at.connect(self._move)
            self.canvas.release_stroke.connect(self._release)
            self.canvas.wheel_zoom.connect(self._on_wheel_zoom)
            self.scroll.setWidget(self.canvas)
            root.addWidget(self.scroll, 1)

            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._render_now)

            # let editor grab keyboard focus
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        def _to_uint8_rgb(self, arr: np.ndarray) -> np.ndarray:
            arr = np.asarray(arr)
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[..., :3]
            if arr.dtype.kind in {"f"}:
                mx = float(np.nanmax(arr)) if arr.size else 1.0
                if mx <= 1.0:
                    arr = arr * 255.0
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return arr

        def _set_mode(self, text: str) -> None:
            self.mode = str(text)
            self.status.emit(f"Edit mode: {self.mode}")

        def _set_tool(self, text: str) -> None:
            self.tool = str(text)
            self.status.emit(f"Tool: {self.tool}  |  Mode: {self.mode}")

        def set_active_add_color_id(self, color_id: int) -> None:
            if not self.add_palette:
                return
            self.active_add_color_id = max(1, min(int(color_id), len(self.add_palette)))
            self.status.emit(f"Active add color: #{self.active_add_color_id}")
            self._request_redraw()

        def set_add_palette_color(self, color_id: int, rgb: tuple[int, int, int]) -> None:
            if not self.add_palette:
                return
            cid = max(1, min(int(color_id), len(self.add_palette)))
            self.add_palette[cid - 1] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
            if self.active_add_color_id == cid:
                self._request_redraw()

        def get_add_palette(self) -> list[tuple[int, int, int]]:
            return list(self.add_palette)

        def _set_brush(self, value: int) -> None:
            self.brush = int(value)

        def set_opacity(self, value: float) -> None:
            self.opacity = float(value)
            self._base_composite = None   # needs re-blend
            self._request_redraw()

        def set_layer_visible(self, layer_name: str, visible: bool) -> None:
            dirty_base = False
            if layer_name == "segmentation":
                self.show_segmentation = bool(visible)
                dirty_base = True
            elif layer_name == "add_rocks":
                self.show_add = bool(visible)
            elif layer_name == "delete_rocks":
                self.show_delete = bool(visible)
            elif layer_name == "image":
                self.show_image = bool(visible)
                dirty_base = True
            if dirty_base:
                self._base_composite = None
            self._request_redraw()

        def load_session(self, *, image_path: Path, mask_path: Path, output_dir: Path, stem: str, basis: str) -> None:
            self.image_path = image_path
            self.mask_path = mask_path
            self.output_dir = output_dir
            self.stem = stem
            self.basis = basis
            img = io.imread(str(image_path))
            labels = io.imread(str(mask_path))
            labels = np.squeeze(labels)
            if labels.ndim != 2:
                raise ValueError("Fine-tune requires a 2D label mask.")
            self.image_rgb = self._to_uint8_rgb(img)
            self.base_labels = labels.astype(np.int32, copy=False)
            self.add_mask = np.zeros_like(self.base_labels, dtype=np.uint8)
            self.del_mask = np.zeros_like(self.base_labels, dtype=np.uint8)
            self._undo_stack.clear()
            self._redo_stack.clear()
            # invalidate + rebuild caches
            self._seg_lut = None
            self._edge_mask = None
            self._base_composite = None
            self._rebuild_base_composite()
            self.base_count = int(np.unique(self.base_labels[self.base_labels > 0]).size)
            self.status.emit(
                f"Loaded {self.base_count} labels | Tool: {self.tool} | Mode: {self.mode}"
            )
            self._request_redraw()

        def _request_redraw(self) -> None:
            if not self._timer.isActive():
                self._timer.start(16)

        # ---- cached rendering pipeline ----

        def _build_seg_lut(self) -> np.ndarray:
            """Build (and cache) the colour LUT for label IDs — once per session."""
            if self._seg_lut is not None:
                return self._seg_lut
            import colorsys as _cs
            labels = self.base_labels
            if labels is None:
                return np.zeros((2, 3), dtype=np.uint8)
            max_lbl = int(labels.max())
            _phi = 0.618033988749895
            lut = np.zeros((max(max_lbl + 1, 2), 3), dtype=np.uint8)
            for i in range(1, max_lbl + 1):
                r, g, b = _cs.hsv_to_rgb((i * _phi) % 1.0, 0.65, 0.90)
                lut[i] = [int(r * 255), int(g * 255), int(b * 255)]
            self._seg_lut = lut
            return lut

        def _build_edge_mask(self) -> np.ndarray:
            """Build (and cache) the edge mask — once per session."""
            if self._edge_mask is not None:
                return self._edge_mask
            if self.base_labels is None:
                return np.zeros((1, 1), dtype=bool)
            fg = (self.base_labels > 0).astype(np.uint8) * 255
            self._edge_mask = cv2.Canny(fg, 40, 120) > 0
            return self._edge_mask

        def _rebuild_base_composite(self) -> None:
            """Composite image + segmentation overlay + edges into a cached buffer.

            Called once on load and again only when opacity / seg-visibility toggles.
            """
            if self.image_rgb is None or self.base_labels is None:
                return
            img = self.image_rgb.copy() if self.show_image else np.zeros_like(self.image_rgb)
            labels = self.base_labels
            fg = labels > 0
            if self.show_segmentation and np.any(fg):
                lut = self._build_seg_lut()
                max_lbl = int(labels.max())
                clr = lut[np.clip(labels, 0, max_lbl)]
                a = self.opacity
                img[fg] = ((1.0 - a) * img[fg] + a * clr[fg]).astype(np.uint8)
            if self.show_segmentation:
                edge = self._build_edge_mask()
                img[edge] = np.array([70, 150, 255], dtype=np.uint8)
            self._base_composite = img

        def _render_now(self) -> None:
            """Fast per-frame render: starts from the cached base composite and
            only stamps the lightweight add/delete mask layers on top.
            """
            if self.image_rgb is None or self.base_labels is None:
                return
            if self._base_composite is None:
                self._rebuild_base_composite()
            if self._base_composite is None:
                return

            img = self._base_composite.copy()

            # fast overlay — avoid per-pixel float conversion where possible
            if self.add_palette:
                ar, ag, ab = self.add_palette[max(0, min(len(self.add_palette) - 1, self.active_add_color_id - 1))]
            else:
                ar, ag, ab = (20, 210, 120)
            _add_tint = np.array(
                [int(ar * 0.45), int(ag * 0.45), int(ab * 0.45)],
                dtype=np.int16,
            )
            _del_tint = np.array([104, 32, 32], dtype=np.int16) # 0.45 * [230,70,70]
            if self.show_add and self.add_mask is not None:
                am = self.add_mask > 0
                if np.any(am):
                    pix = img[am].astype(np.int16)
                    pix = ((pix * 55) >> 6) + _add_tint  # ~0.55x via integer shift
                    np.clip(pix, 0, 255, out=pix)
                    img[am] = pix.astype(np.uint8)
            if self.show_delete and self.del_mask is not None:
                dm = self.del_mask > 0
                if np.any(dm):
                    pix = img[dm].astype(np.int16)
                    pix = ((pix * 55) >> 6) + _del_tint
                    np.clip(pix, 0, 255, out=pix)
                    img[dm] = pix.astype(np.uint8)

            h, w = img.shape[:2]
            qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._rendered_pm = QPixmap.fromImage(qimg)
            self._apply_zoom()

        def _apply_zoom(self) -> None:
            """Scale the cached rendered pixmap by current zoom and push to canvas."""
            if self._rendered_pm is None:
                return
            z = self._zoom
            self.canvas._zoom = z
            if abs(z - 1.0) < 0.01:
                pm = self._rendered_pm
            else:
                sw = max(1, int(self._rendered_pm.width() * z))
                sh = max(1, int(self._rendered_pm.height() * z))
                # Use FastTransformation during brush interaction for speed;
                # quality is still good for an overlay editor.
                pm = self._rendered_pm.scaled(
                    sw, sh,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            self.canvas.setPixmap(pm)
            self.canvas.setFixedSize(pm.size())

        def _set_zoom(self, new_zoom: float, anchor_wx: int | None = None, anchor_wy: int | None = None) -> None:
            """Set zoom, optionally keeping a widget-space anchor point stable."""
            old_z = self._zoom
            new_z = max(self._zoom_min, min(self._zoom_max, new_zoom))
            if abs(new_z - old_z) < 0.001:
                return
            hbar = self.scroll.horizontalScrollBar()
            vbar = self.scroll.verticalScrollBar()
            if anchor_wx is not None and anchor_wy is not None:
                # Anchor in image space.
                ix = anchor_wx / old_z
                iy = anchor_wy / old_z
            else:
                ix = iy = None
            self._zoom = new_z
            self._apply_zoom()
            if ix is not None and iy is not None:
                # scroll so that the same image pixel stays under cursor
                target_wx = ix * new_z
                target_wy = iy * new_z
                hbar.setValue(int(target_wx - (anchor_wx - hbar.value()) * 0 - self.scroll.viewport().width() / 2 + (anchor_wx - self.scroll.viewport().width() / 2)))
                vbar.setValue(int(target_wy - (anchor_wy - self.scroll.viewport().height() / 2)))
            self.status.emit(f"Zoom: {new_z:.0%}")

        def _on_wheel_zoom(self, delta: float, cx: int, cy: int) -> None:
            factor = 1.15 if delta > 0 else 1.0 / 1.15
            old_z = self._zoom
            new_z = max(self._zoom_min, min(self._zoom_max, old_z * factor))
            if abs(new_z - old_z) < 0.001:
                return
            # keep image point under cursor stable
            hbar = self.scroll.horizontalScrollBar()
            vbar = self.scroll.verticalScrollBar()
            # widget→image coords at old zoom
            ix = (hbar.value() + cx) / old_z
            iy = (vbar.value() + cy) / old_z
            self._zoom = new_z
            self._apply_zoom()
            # scroll so that same image pixel is under cursor
            hbar.setValue(int(ix * new_z - cx))
            vbar.setValue(int(iy * new_z - cy))
            self.status.emit(f"Zoom: {new_z:.0%}")

        def zoom_in(self) -> None:
            self._set_zoom(self._zoom * 1.2)

        def zoom_out(self) -> None:
            self._set_zoom(self._zoom / 1.2)

        def zoom_fit(self) -> None:
            if self._rendered_pm is None:
                return
            vw = self.scroll.viewport().width()
            vh = self.scroll.viewport().height()
            pw = max(1, self._rendered_pm.width())
            ph = max(1, self._rendered_pm.height())
            self._set_zoom(min(vw / pw, vh / ph))

        def zoom_reset(self) -> None:
            self._set_zoom(1.0)

        def keyPressEvent(self, event) -> None:
            key = event.key()
            step = 40
            if key == Qt.Key.Key_Plus or key == Qt.Key.Key_Equal:
                self.zoom_in()
            elif key == Qt.Key.Key_Minus:
                self.zoom_out()
            elif key == Qt.Key.Key_0:
                self.zoom_reset()
            elif key == Qt.Key.Key_9:
                self.zoom_fit()
            elif key == Qt.Key.Key_Left:
                self.scroll.horizontalScrollBar().setValue(
                    self.scroll.horizontalScrollBar().value() - step)
            elif key == Qt.Key.Key_Right:
                self.scroll.horizontalScrollBar().setValue(
                    self.scroll.horizontalScrollBar().value() + step)
            elif key == Qt.Key.Key_Up:
                self.scroll.verticalScrollBar().setValue(
                    self.scroll.verticalScrollBar().value() - step)
            elif key == Qt.Key.Key_Down:
                self.scroll.verticalScrollBar().setValue(
                    self.scroll.verticalScrollBar().value() + step)
            elif key == Qt.Key.Key_B:
                self._set_tool("brush")
            elif key == Qt.Key.Key_F:
                self._set_tool("fill")
            elif key == Qt.Key.Key_P:
                self._set_tool("pick")
            elif key == Qt.Key.Key_Z and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.undo()
            elif key == Qt.Key.Key_Y and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.redo()
            else:
                super().keyPressEvent(event)

        def _paint_to_masks(self, x: int, y: int, last: tuple[int, int] | None) -> None:
            if self.base_labels is None or self.add_mask is None or self.del_mask is None:
                return
            h, w = self.base_labels.shape
            x = int(max(0, min(w - 1, x)))
            y = int(max(0, min(h - 1, y)))
            if self.mode == "add":
                target = self.add_mask
                opposite = self.del_mask
            else:
                target = self.del_mask
                opposite = self.add_mask
            cv2.circle(target, (x, y), int(self.brush), color=1, thickness=-1)
            cv2.circle(opposite, (x, y), int(self.brush), color=0, thickness=-1)
            if last is not None:
                lx, ly = last
                cv2.line(target, (int(lx), int(ly)), (x, y), color=1, thickness=max(2, int(self.brush * 2)))
                cv2.line(opposite, (int(lx), int(ly)), (x, y), color=0, thickness=max(2, int(self.brush * 2)))

        def _push_undo(self) -> None:
            if self.add_mask is None or self.del_mask is None:
                return
            self._undo_stack.append((self.add_mask.copy(), self.del_mask.copy()))
            if len(self._undo_stack) > 30:
                self._undo_stack.pop(0)
            self._redo_stack.clear()

        def _apply_point_region(self, x: int, y: int) -> None:
            if self.base_labels is None or self.add_mask is None or self.del_mask is None:
                return
            h, w = self.base_labels.shape
            x = int(max(0, min(w - 1, x)))
            y = int(max(0, min(h - 1, y)))
            lbl = int(self.base_labels[y, x])
            if lbl <= 0:
                self._paint_to_masks(x, y, None)
                return
            region = self.base_labels == lbl
            if self.mode == "add":
                self.add_mask[region] = 1
                self.del_mask[region] = 0
            else:
                self.del_mask[region] = 1
                self.add_mask[region] = 0

        def undo(self) -> None:
            if not self._undo_stack or self.add_mask is None or self.del_mask is None:
                self.status.emit("Nothing to undo.")
                return
            self._redo_stack.append((self.add_mask.copy(), self.del_mask.copy()))
            add_prev, del_prev = self._undo_stack.pop()
            self.add_mask[...] = add_prev
            self.del_mask[...] = del_prev
            self.status.emit("Undo")
            self._request_redraw()

        def redo(self) -> None:
            if not self._redo_stack or self.add_mask is None or self.del_mask is None:
                self.status.emit("Nothing to redo.")
                return
            self._undo_stack.append((self.add_mask.copy(), self.del_mask.copy()))
            add_next, del_next = self._redo_stack.pop()
            self.add_mask[...] = add_next
            self.del_mask[...] = del_next
            self.status.emit("Redo")
            self._request_redraw()

        def _press(self, x: int, y: int) -> None:
            self._last_xy = (x, y)
            if self.tool == "pan":
                self._pan_last_xy = (x, y)
                return
            if self.tool == "deselect":
                self.status.emit("Deselect tool active.")
                return
            self._push_undo()
            if self.tool in ("fill", "pick", "add_pt"):
                self._apply_point_region(x, y)
            else:
                self._paint_to_masks(x, y, None)
            self._request_redraw()

        def _move(self, x: int, y: int) -> None:
            if self.tool == "pan":
                if self._pan_last_xy is not None:
                    lx, ly = self._pan_last_xy
                    dx = x - lx
                    dy = y - ly
                    hbar = self.scroll.horizontalScrollBar()
                    vbar = self.scroll.verticalScrollBar()
                    hbar.setValue(hbar.value() - dx)
                    vbar.setValue(vbar.value() - dy)
                    self._pan_last_xy = (x, y)
                return
            if self.tool not in ("brush",):
                return
            self._paint_to_masks(x, y, self._last_xy)
            self._last_xy = (x, y)
            self._request_redraw()

        def _release(self) -> None:
            self._last_xy = None
            self._pan_last_xy = None

        def _clear_edits(self) -> None:
            if self.add_mask is not None:
                self._push_undo()
                self.add_mask[...] = 0
            if self.del_mask is not None:
                self.del_mask[...] = 0
            self.status.emit("Edits cleared.")
            self._request_redraw()

        def _compute_corrections(self) -> tuple[np.ndarray, list[int], int, list[dict[str, float | int]]] | None:
            if any(
                x is None
                for x in [
                    self.image_path,
                    self.mask_path,
                    self.output_dir,
                    self.stem,
                    self.base_labels,
                    self.add_mask,
                    self.del_mask,
                ]
            ):
                self.status.emit("Fine-tune unavailable. Run analysis first.")
                return None
            return _apply_add_delete_corrections(
                base_labels=self.base_labels,
                add_binary=(self.add_mask > 0),
                delete_binary=(self.del_mask > 0),
                min_add_area=self.min_add_area,
                min_delete_touch=self.min_delete_touch,
                min_delete_overlap=self.min_delete_overlap,
            )

        def _apply_preview(self) -> None:
            computed = self._compute_corrections()
            if computed is None:
                return
            corrected, _, _, _ = computed
            payload = _save_finetune_preview_outputs(
                image_path=Path(self.image_path),
                output_dir=Path(self.output_dir),
                stem=str(self.stem),
                corrected=corrected,
            )
            # Commit preview corrections into the editor baseline so the canvas
            # renders true segmented regions (not temporary add/delete smudges).
            self.base_labels = corrected.astype(np.int32, copy=False)
            self.base_count = int(payload.get("corrected_count", self.base_count))
            if self.add_mask is not None:
                self.add_mask[...] = 0
            if self.del_mask is not None:
                self.del_mask[...] = 0
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._seg_lut = None
            self._edge_mask = None
            self._base_composite = None
            self._rebuild_base_composite()
            self._request_redraw()
            self.status.emit(f"Fine-tune applied (preview) — corrected count: {payload.get('corrected_count')}")
            self.applied.emit(payload)

        def _save(self) -> None:
            computed = self._compute_corrections()
            if computed is None:
                return
            corrected, deleted_labels, added_count, delete_events = computed
            payload = _save_finetune_outputs(
                image_path=Path(self.image_path),
                input_mask_path=Path(self.mask_path),
                output_dir=Path(self.output_dir),
                stem=str(self.stem),
                basis=str(self.basis),
                base_count=int(self.base_count),
                corrected=corrected,
                deleted_labels=deleted_labels,
                added_count=int(added_count),
                delete_events=delete_events,
                min_delete_touch=self.min_delete_touch,
                min_delete_overlap=self.min_delete_overlap,
                min_add_area=self.min_add_area,
            )
            self.status.emit(f"Fine-tune saved — corrected count: {payload.get('corrected_count')}")
            self.saved.emit(payload)

    class EmbeddedClassifyEditor(QWidget):
        """Napari-like classifier canvas: assign a class colour to each segmented grain."""
        saved = Signal(object)
        status = Signal(str)
        class_changed = Signal(int)
        grain_picked = Signal(int)  # label_id when user picks a grain (pick tool)

        def __init__(self, parent: QWidget | None = None):
            super().__init__(parent)
            self.image_path: Path | None = None
            self.mask_path: Path | None = None
            self.output_dir: Path | None = None
            self.stem: str | None = None
            self.image_rgb: np.ndarray | None = None
            self.labels: np.ndarray | None = None
            self.grain_classes: np.ndarray | None = None
            self.class_names: list[str] = []
            self.class_colors: list[tuple[int, int, int]] = []
            self.active_class: int = 1
            self.tool: str = "brush"
            self.brush: int = 12
            self.opacity: float = 0.45
            self.show_image = True
            self.show_segmentation = True
            self.show_classes = True
            self._undo_stack: list[np.ndarray] = []
            self._redo_stack: list[np.ndarray] = []
            self._last_xy: tuple[int, int] | None = None
            self._pan_last_xy: tuple[int, int] | None = None
            self._zoom = 1.0
            self._zoom_min = 0.1
            self._zoom_max = 10.0
            self._rendered_pm: QPixmap | None = None
            self._base_composite: np.ndarray | None = None
            self._seg_lut: np.ndarray | None = None
            self._edge_mask: np.ndarray | None = None

            root = QVBoxLayout(self)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)
            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(False)
            self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.canvas = _PaintCanvas()
            self.canvas.setStyleSheet("background: #111318; border: 1px solid #2b2f38;")
            self.canvas.press_at.connect(self._press)
            self.canvas.move_at.connect(self._move)
            self.canvas.release_stroke.connect(self._release)
            self.canvas.wheel_zoom.connect(self._on_wheel_zoom)
            self.scroll.setWidget(self.canvas)
            root.addWidget(self.scroll, 1)

            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._render_now)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        def _to_uint8_rgb(self, arr: np.ndarray) -> np.ndarray:
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] > 3:
                arr = arr[..., :3]
            if arr.dtype.kind in {"f"}:
                mx = float(np.nanmax(arr)) if arr.size else 1.0
                if mx <= 1.0:
                    arr = arr * 255.0
            return np.clip(arr, 0, 255).astype(np.uint8)

        def _request_redraw(self) -> None:
            if not self._timer.isActive():
                self._timer.start(16)

        def set_opacity(self, value: float) -> None:
            self.opacity = float(max(0.0, min(1.0, value)))
            self._request_redraw()

        def _push_undo(self) -> None:
            if self.grain_classes is None:
                return
            self._undo_stack.append(self.grain_classes.copy())
            if len(self._undo_stack) > 30:
                self._undo_stack.pop(0)
            self._redo_stack.clear()

        def _build_seg_lut(self) -> np.ndarray:
            if self._seg_lut is not None:
                return self._seg_lut
            labels = self.labels
            if labels is None:
                return np.zeros((2, 3), dtype=np.uint8)
            import colorsys as _cs
            max_lbl = int(labels.max())
            phi = 0.618033988749895
            lut = np.zeros((max(max_lbl + 1, 2), 3), dtype=np.uint8)
            for i in range(1, max_lbl + 1):
                r, g, b = _cs.hsv_to_rgb((i * phi) % 1.0, 0.58, 0.84)
                lut[i] = [int(r * 255), int(g * 255), int(b * 255)]
            self._seg_lut = lut
            return lut

        def _build_edge_mask(self) -> np.ndarray:
            if self._edge_mask is not None:
                return self._edge_mask
            if self.labels is None:
                return np.zeros((1, 1), dtype=bool)
            self._edge_mask = cv2.Canny(((self.labels > 0).astype(np.uint8) * 255), 40, 120) > 0
            return self._edge_mask

        def _rebuild_base_composite(self) -> None:
            if self.image_rgb is None or self.labels is None:
                return
            img = self.image_rgb.copy() if self.show_image else np.zeros_like(self.image_rgb)
            fg = self.labels > 0
            if self.show_segmentation and np.any(fg):
                # Classify view keeps segmentation as outlines only, so class
                # colours remain visually dominant and easier to review.
                edge = self._build_edge_mask()
                img[edge] = np.array([70, 150, 255], dtype=np.uint8)
            self._base_composite = img

        def load_session(
            self,
            *,
            image_path: Path,
            mask_path: Path,
            output_dir: Path,
            stem: str,
            class_names: list[str],
            class_colors: list[tuple[int, int, int]],
            suggested_classes: np.ndarray | None = None,
        ) -> None:
            self.image_path = image_path
            self.mask_path = mask_path
            self.output_dir = output_dir
            self.stem = stem
            self.class_names = class_names
            self.class_colors = class_colors

            img = io.imread(str(image_path))
            labels = io.imread(str(mask_path))
            labels = np.squeeze(labels)
            if labels.ndim != 2:
                raise ValueError("Classification requires a 2D label mask.")
            labels = labels.astype(np.int32, copy=False)
            max_lbl = int(labels.max())
            self.image_rgb = self._to_uint8_rgb(img)
            self.labels = labels
            self.grain_classes = np.zeros(max_lbl + 1, dtype=np.uint8)
            self._undo_stack.clear()
            self._redo_stack.clear()
            suggested_count = 0

            # Apply model suggestions first; manual labels still take priority.
            if suggested_classes is not None:
                sc = np.asarray(suggested_classes).astype(np.int32, copy=False)
                if sc.shape[0] > max_lbl:
                    sc = sc[: max_lbl + 1]
                if sc.shape[0] == max_lbl + 1:
                    sc = np.clip(sc, 0, max(0, len(self.class_names) - 1))
                    self.grain_classes[:] = sc.astype(np.uint8, copy=False)
                    suggested_count = int(np.sum(self.grain_classes > 0))

            # Bring back prior manual labels when we have them.
            if output_dir.exists():
                prior_json = output_dir / f"{stem}_classifications.json"
                if prior_json.exists():
                    try:
                        payload = json.loads(prior_json.read_text(encoding="utf-8"))
                        for row in payload.get("assignments", []):
                            lid = int(row.get("label_id", 0))
                            cid = int(row.get("class_id", 0))
                            if 0 < lid < self.grain_classes.shape[0] and 0 <= cid < len(self.class_names):
                                self.grain_classes[lid] = cid
                    except Exception:
                        pass

            self._seg_lut = None
            self._edge_mask = None
            self._base_composite = None
            self._rebuild_base_composite()
            if suggested_count > 0:
                self.status.emit(
                    f"Classification session loaded with AI suggestions ({suggested_count} grains)."
                )
            else:
                self.status.emit("Classification session loaded.")
            self._request_redraw()

        def _assign_label(self, lbl: int, class_id: int) -> None:
            if self.grain_classes is None:
                return
            if lbl <= 0 or lbl >= self.grain_classes.shape[0]:
                return
            self.grain_classes[lbl] = np.uint8(class_id)

        def _sample_labels_on_path(self, x: int, y: int, last: tuple[int, int] | None) -> set[int]:
            if self.labels is None:
                return set()
            h, w = self.labels.shape
            x = int(max(0, min(w - 1, x)))
            y = int(max(0, min(h - 1, y)))
            points = [(x, y)]
            if last is not None:
                lx, ly = last
                n = max(abs(x - lx), abs(y - ly))
                n = max(1, min(120, n))
                for i in range(1, n + 1):
                    t = i / float(n)
                    points.append((int(lx + (x - lx) * t), int(ly + (y - ly) * t)))
            out: set[int] = set()
            r = int(max(2, self.brush))
            for px, py in points:
                x0 = max(0, px - r)
                x1 = min(w, px + r + 1)
                y0 = max(0, py - r)
                y1 = min(h, py + r + 1)
                if x0 >= x1 or y0 >= y1:
                    continue
                roi = self.labels[y0:y1, x0:x1]
                vals = np.unique(roi[roi > 0])
                for v in vals:
                    out.add(int(v))
            return out

        def _assign_at_point(self, x: int, y: int, last: tuple[int, int] | None = None) -> None:
            touched = self._sample_labels_on_path(x, y, last)
            if not touched:
                return
            for lbl in touched:
                self._assign_label(lbl, self.active_class)

        def _render_now(self) -> None:
            if self.labels is None or self.grain_classes is None:
                return
            if self._base_composite is None:
                self._rebuild_base_composite()
            if self._base_composite is None:
                return
            img = self._base_composite.copy()
            if self.show_classes:
                class_ids = self.grain_classes[np.clip(self.labels, 0, self.grain_classes.shape[0] - 1)]
                fg = class_ids > 0
                if np.any(fg) and self.class_colors:
                    palette = np.array(self.class_colors, dtype=np.uint8)
                    tint = palette[np.clip(class_ids, 0, palette.shape[0] - 1)]
                    a = float(max(0.0, min(1.0, self.opacity)))
                    img[fg] = ((1.0 - a) * img[fg] + a * tint[fg]).astype(np.uint8)
            h, w = img.shape[:2]
            qimg = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._rendered_pm = QPixmap.fromImage(qimg)
            self._apply_zoom()

        def _apply_zoom(self) -> None:
            if self._rendered_pm is None:
                return
            z = self._zoom
            self.canvas._zoom = z
            if abs(z - 1.0) < 0.01:
                pm = self._rendered_pm
            else:
                sw = max(1, int(self._rendered_pm.width() * z))
                sh = max(1, int(self._rendered_pm.height() * z))
                pm = self._rendered_pm.scaled(
                    sw, sh,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            self.canvas.setPixmap(pm)
            self.canvas.setFixedSize(pm.size())

        def _set_zoom(self, new_zoom: float) -> None:
            self._zoom = max(self._zoom_min, min(self._zoom_max, float(new_zoom)))
            self._apply_zoom()
            self.status.emit(f"Classification zoom: {self._zoom:.0%}")

        def _on_wheel_zoom(self, delta: float, cx: int, cy: int) -> None:
            old_z = self._zoom
            new_z = old_z * (1.15 if delta > 0 else (1.0 / 1.15))
            new_z = max(self._zoom_min, min(self._zoom_max, new_z))
            if abs(new_z - old_z) < 1e-3:
                return
            hbar = self.scroll.horizontalScrollBar()
            vbar = self.scroll.verticalScrollBar()
            ix = (hbar.value() + cx) / old_z
            iy = (vbar.value() + cy) / old_z
            self._zoom = new_z
            self._apply_zoom()
            hbar.setValue(int(ix * new_z - cx))
            vbar.setValue(int(iy * new_z - cy))

        def set_tool(self, tool: str) -> None:
            self.tool = str(tool)
            self.status.emit(f"Classify tool: {self.tool}")

        def set_brush(self, value: int) -> None:
            self.brush = int(value)

        def set_active_class(self, class_id: int) -> None:
            self.active_class = int(class_id)
            if 0 <= self.active_class < len(self.class_names):
                self.status.emit(f"Class selected: {self.class_names[self.active_class]}")
            self.class_changed.emit(self.active_class)

        def set_class_catalog(
            self,
            class_names: list[str],
            class_colors: list[tuple[int, int, int]],
        ) -> None:
            """Update available classes from the UI (supports runtime +label)."""
            self.class_names = list(class_names)
            self.class_colors = list(class_colors)
            if self.grain_classes is not None and self.class_names:
                max_cls = len(self.class_names) - 1
                self.grain_classes = np.clip(self.grain_classes, 0, max_cls).astype(np.uint8, copy=False)
                if self.active_class > max_cls:
                    self.active_class = max_cls
            self.class_changed.emit(self.active_class)
            self._request_redraw()

        def remove_class(self, class_id: int) -> None:
            """
            Remove a class index from current assignments.
            - Grains assigned to removed class become unlabeled (0).
            - Class ids above removed index shift down by 1.
            """
            cid = int(class_id)
            if cid <= 0:
                return
            if self.grain_classes is not None:
                self._push_undo()
                gc = self.grain_classes.astype(np.int32, copy=False)
                remapped = gc.copy()
                remapped[gc == cid] = 0
                remapped[gc > cid] -= 1
                self.grain_classes = remapped.astype(np.uint8, copy=False)
            if self.active_class == cid:
                self.active_class = max(1, cid - 1)
            elif self.active_class > cid:
                self.active_class -= 1
            self.class_changed.emit(self.active_class)
            self._request_redraw()

        def set_layer_visible(self, layer_name: str, visible: bool) -> None:
            if layer_name == "segmentation":
                self.show_segmentation = bool(visible)
                self._base_composite = None
            elif layer_name == "classes":
                self.show_classes = bool(visible)
            elif layer_name == "image":
                self.show_image = bool(visible)
                self._base_composite = None
            self._request_redraw()

        def _press(self, x: int, y: int) -> None:
            self._last_xy = (x, y)
            if self.tool == "pan":
                self._pan_last_xy = (x, y)
                return
            if self.labels is None or self.grain_classes is None:
                return
            self._push_undo()
            x = int(max(0, min(self.labels.shape[1] - 1, x)))
            y = int(max(0, min(self.labels.shape[0] - 1, y)))
            if self.tool == "pick":
                lbl = int(self.labels[y, x])
                if lbl > 0:
                    cid = int(self.grain_classes[lbl])
                    self.set_active_class(cid)
                    self.grain_picked.emit(lbl)
                return
            if self.tool in ("fill", "add_pt"):
                lbl = int(self.labels[y, x])
                if lbl > 0:
                    self._assign_label(lbl, self.active_class)
            else:
                self._assign_at_point(x, y)
            self._request_redraw()

        def _move(self, x: int, y: int) -> None:
            if self.tool == "pan":
                if self._pan_last_xy is not None:
                    lx, ly = self._pan_last_xy
                    dx = x - lx
                    dy = y - ly
                    hbar = self.scroll.horizontalScrollBar()
                    vbar = self.scroll.verticalScrollBar()
                    hbar.setValue(hbar.value() - dx)
                    vbar.setValue(vbar.value() - dy)
                    self._pan_last_xy = (x, y)
                return
            if self.tool != "brush":
                return
            self._assign_at_point(x, y, self._last_xy)
            self._last_xy = (x, y)
            self._request_redraw()

        def _release(self) -> None:
            self._last_xy = None
            self._pan_last_xy = None

        def undo(self) -> None:
            if not self._undo_stack or self.grain_classes is None:
                self.status.emit("Nothing to undo.")
                return
            self._redo_stack.append(self.grain_classes.copy())
            self.grain_classes = self._undo_stack.pop()
            self._request_redraw()

        def redo(self) -> None:
            if not self._redo_stack or self.grain_classes is None:
                self.status.emit("Nothing to redo.")
                return
            self._undo_stack.append(self.grain_classes.copy())
            self.grain_classes = self._redo_stack.pop()
            self._request_redraw()

        def clear_all(self) -> None:
            if self.grain_classes is None:
                return
            self._push_undo()
            self.grain_classes[:] = 0
            self._request_redraw()
            self.status.emit("Classification cleared.")

        def save(self) -> None:
            if any(x is None for x in [self.image_path, self.mask_path, self.output_dir, self.stem, self.grain_classes]):
                self.status.emit("Classification unavailable. Run analysis first.")
                return
            payload = _save_classification_outputs(
                image_path=Path(self.image_path),
                input_mask_path=Path(self.mask_path),
                output_dir=Path(self.output_dir),
                stem=str(self.stem),
                grain_classes=np.asarray(self.grain_classes),
                class_names=list(self.class_names),
                class_colors_rgb=list(self.class_colors),
            )
            self.status.emit(
                f"Classification saved — labeled grains: {payload.get('labeled_grains')}/{payload.get('total_grains')}"
            )
            self.saved.emit(payload)

        def keyPressEvent(self, event) -> None:
            key = event.key()
            step = 40
            if key == Qt.Key.Key_Plus or key == Qt.Key.Key_Equal:
                self._set_zoom(self._zoom * 1.2)
            elif key == Qt.Key.Key_Minus:
                self._set_zoom(self._zoom / 1.2)
            elif key == Qt.Key.Key_0:
                self._set_zoom(1.0)
            elif key == Qt.Key.Key_Left:
                self.scroll.horizontalScrollBar().setValue(self.scroll.horizontalScrollBar().value() - step)
            elif key == Qt.Key.Key_Right:
                self.scroll.horizontalScrollBar().setValue(self.scroll.horizontalScrollBar().value() + step)
            elif key == Qt.Key.Key_Up:
                self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().value() - step)
            elif key == Qt.Key.Key_Down:
                self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().value() + step)
            elif key == Qt.Key.Key_B:
                self.set_tool("brush")
            elif key == Qt.Key.Key_F:
                self.set_tool("fill")
            elif key == Qt.Key.Key_P:
                self.set_tool("pick")
            elif key == Qt.Key.Key_Z and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.undo()
            elif key == Qt.Key.Key_Y and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.redo()
            else:
                super().keyPressEvent(event)

    class SegWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(object)
        failed = Signal(str, str)

        def __init__(self, image_path, out_dir, model_path, gpu_flag,
                     diameter, min_size, edge_filter, min_grain_size,
                     grid_resample, max_dimension, count_basis):
            super().__init__()
            self._kw = dict(
                image_path=image_path, out_dir=out_dir, model_path=model_path,
                gpu_flag=gpu_flag, diameter=diameter, min_size=min_size,
                edge_filter=edge_filter, min_grain_size=min_grain_size,
                grid_resample=grid_resample, max_dimension=max_dimension,
                count_basis=count_basis,
            )

        def run(self):
            kw = self._kw

            def _cb(pct, msg):
                self.progress.emit(pct, msg)

            try:
                results = process_image(
                    image=kw["image_path"], output_dir=kw["out_dir"],
                    model_path=kw["model_path"], gpu=kw["gpu_flag"],
                    diameter=kw["diameter"], min_size=kw["min_size"],
                    edge_filter=kw["edge_filter"],
                    min_grain_size=kw["min_grain_size"],
                    grid_resample=kw["grid_resample"],
                    max_dimension=kw["max_dimension"],
                    count_basis=kw["count_basis"],
                    progress_cb=_cb,
                )
                self.finished_ok.emit(results)
            except Exception as exc:
                self.failed.emit(str(exc), traceback.format_exc())

    class TrainWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(object)
        failed = Signal(str, str)

        def __init__(self, output_root: str, epochs: int, use_gpu: bool):
            super().__init__()
            self._kw = {
                "output_root": output_root,
                "epochs": int(epochs),
                "use_gpu": bool(use_gpu),
            }

        def run(self):
            kw = self._kw

            def _cb(pct: int, msg: str) -> None:
                self.progress.emit(int(pct), str(msg))

            try:
                payload = train_ml_backend(
                    output_root=Path(kw["output_root"]),
                    epochs=int(kw["epochs"]),
                    use_gpu=bool(kw["use_gpu"]),
                    progress_cb=_cb,
                )
                self.finished_ok.emit(payload)
            except Exception as exc:
                self.failed.emit(str(exc), traceback.format_exc())

    class ExternalDatasetTrainWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(object)
        failed = Signal(str, str)

        def __init__(self, output_root: str, images_root: str, epochs: int, use_gpu: bool):
            super().__init__()
            self._kw = {
                "output_root": output_root,
                "images_root": images_root,
                "epochs": int(epochs),
                "use_gpu": bool(use_gpu),
                "require_metadata_csv": False,
            }

        def run(self):
            kw = self._kw

            def _cb(pct: int, msg: str) -> None:
                self.progress.emit(int(pct), str(msg))

            try:
                payload = train_ml_backend_from_labeled_images(
                    output_root=Path(kw["output_root"]),
                    images_root=Path(kw["images_root"]),
                    epochs=int(kw["epochs"]),
                    use_gpu=bool(kw["use_gpu"]),
                    progress_cb=_cb,
                    require_metadata_csv=bool(kw.get("require_metadata_csv", False)),
                )
                self.finished_ok.emit(payload)
            except Exception as exc:
                self.failed.emit(str(exc), traceback.format_exc())

    class SharedDatasetSetupWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(object)
        failed = Signal(str, str)

        def __init__(self, output_root: str, source_kind: str, source_value: str):
            super().__init__()
            self._kw = {
                "output_root": str(output_root),
                "source_kind": str(source_kind),
                "source_value": str(source_value),
            }

        def run(self):
            kw = self._kw
            try:
                out_root = Path(kw["output_root"]).expanduser().resolve()
                ml_root = out_root / "ml_backend"
                shared_root = ml_root / "shared_dataset"
                archives_dir = shared_root / "archives"
                data_dir = shared_root / "data"
                ml_root.mkdir(parents=True, exist_ok=True)
                archives_dir.mkdir(parents=True, exist_ok=True)
                data_dir.mkdir(parents=True, exist_ok=True)

                dataset_path: Path
                source_kind = str(kw["source_kind"]).strip().lower()
                source_value = str(kw["source_value"]).strip()
                self.progress.emit(3, "Preparing shared dataset...")
                if source_kind == "local":
                    local_path = Path(source_value).expanduser().resolve()
                    if not local_path.exists() or not local_path.is_dir():
                        raise FileNotFoundError(f"Local dataset folder not found: {local_path}")
                    dataset_path = local_path
                    self.progress.emit(95, "Local shared dataset path registered.")
                elif source_kind == "download":
                    url = source_value or _DEFAULT_VOLCASH_FIGSHARE_URL
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    archive_path = archives_dir / f"volcashdb_{ts}.zip"

                    def _hook(blocks: int, block_size: int, total_size: int) -> None:
                        if total_size <= 0:
                            return
                        done = int(blocks) * int(block_size)
                        ratio = max(0.0, min(1.0, float(done) / float(total_size)))
                        self.progress.emit(5 + int(ratio * 70), "Downloading shared dataset...")

                    self.progress.emit(5, f"Downloading dataset from {url}")
                    urllib.request.urlretrieve(url, str(archive_path), reporthook=_hook)
                    if not archive_path.exists():
                        raise RuntimeError("Dataset download completed but archive file is missing.")
                    if not zipfile.is_zipfile(str(archive_path)):
                        raise RuntimeError(
                            "Downloaded file is not a ZIP archive. "
                            "Use 'Use Local Folder' or provide a direct archive URL."
                        )
                    extract_dir = data_dir / f"volcashdb_{ts}"
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    self.progress.emit(80, "Extracting dataset archive...")
                    with zipfile.ZipFile(str(archive_path), "r") as zf:
                        zf.extractall(str(extract_dir))
                    dataset_path = extract_dir
                    self.progress.emit(95, "Downloaded and extracted shared dataset.")
                else:
                    raise ValueError(f"Unsupported setup mode: {source_kind}")

                registry = {
                    "active_dataset_path": str(dataset_path),
                    "source_kind": source_kind,
                    "source_value": source_value,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                registry_path = ml_root / "shared_dataset_registry.json"
                registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
                self.progress.emit(100, "Shared dataset ready.")
                self.finished_ok.emit(
                    {
                        "registry_path": str(registry_path),
                        "dataset_path": str(dataset_path),
                        "source_kind": source_kind,
                    }
                )
            except Exception as exc:
                self.failed.emit(str(exc), traceback.format_exc())

    class SuggestWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(object)
        failed = Signal(str, str)

        def __init__(
            self,
            output_root: str,
            image_path: str,
            mask_path: str,
            class_names: list[str],
            sample_out_dir: str,
            use_gpu: bool,
        ):
            super().__init__()
            self._kw = {
                "output_root": output_root,
                "image_path": image_path,
                "mask_path": mask_path,
                "class_names": list(class_names),
                "sample_out_dir": sample_out_dir,
                "use_gpu": bool(use_gpu),
            }

        def run(self):
            kw = self._kw

            def _cb(pct: int, msg: str) -> None:
                self.progress.emit(int(pct), str(msg))

            try:
                payload = predict_classes_from_latest_model(
                    output_root=Path(str(kw["output_root"])),
                    image_path=Path(str(kw["image_path"])),
                    mask_path=Path(str(kw["mask_path"])),
                    class_catalog_names=list(kw["class_names"]),
                    sample_out_dir=Path(str(kw["sample_out_dir"])),
                    use_gpu=bool(kw["use_gpu"]),
                    progress_cb=_cb,
                )
                self.finished_ok.emit(payload if payload is not None else {})
            except Exception as exc:
                self.failed.emit(str(exc), traceback.format_exc())

    class ExplainWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(object)
        failed = Signal(str, str)

        def __init__(
            self,
            image_path: Path,
            mask_path: Path,
            label_id: int,
            checkpoint_path: Path,
            output_dir: Path,
            class_names: list[str],
            use_gpu: bool,
        ):
            super().__init__()
            self._kw = {
                "image_path": image_path,
                "mask_path": mask_path,
                "label_id": int(label_id),
                "checkpoint_path": checkpoint_path,
                "output_dir": output_dir,
                "class_names": list(class_names),
                "use_gpu": bool(use_gpu),
            }

        def run(self):
            kw = self._kw
            try:
                self.progress.emit(10, "Extracting grain crop...")
                result = explain_grain_from_mask(
                    image_path=Path(kw["image_path"]),
                    mask_path=Path(kw["mask_path"]),
                    label_id=kw["label_id"],
                    checkpoint_path=Path(kw["checkpoint_path"]),
                    output_dir=Path(kw["output_dir"]),
                    class_names=kw["class_names"],
                    use_gpu=kw["use_gpu"],
                )
                self.progress.emit(100, "Done.")
                self.finished_ok.emit(result if result else {})
            except Exception as exc:
                self.failed.emit(str(exc), traceback.format_exc())

    # Tiny builder helpers
    def _card() -> QFrame:
        f = QFrame()
        f.setObjectName("card")
        return f

    def _sep() -> QFrame:
        f = QFrame()
        f.setObjectName("sep")
        f.setFixedHeight(1)
        return f

    def _section_title(text: str) -> QLabel:
        l = QLabel(text.upper())
        l.setObjectName("sectionTitle")
        return l

    def _browse_btn(slot) -> QPushButton:
        b = QPushButton("Browse")
        b.setObjectName("smallBtn")
        b.setFixedWidth(72)
        b.clicked.connect(slot)
        return b

    # ---- Eye-open / eye-closed icon helpers --------------------------------
    import math as _math

    def _draw_eye_pixmap(opened: bool, sz: int = 18, color: str = "#c5cad3") -> QPixmap:
        pix = QPixmap(sz, sz)
        pix.fill(QColor(0, 0, 0, 0))
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(color))
        pen.setWidthF(1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        if opened:
            path = QPainterPath()
            path.moveTo(1, sz / 2)
            path.cubicTo(sz * 0.28, sz * 0.10, sz * 0.72, sz * 0.10, sz - 1, sz / 2)
            path.cubicTo(sz * 0.72, sz * 0.90, sz * 0.28, sz * 0.90, 1, sz / 2)
            p.drawPath(path)
            p.setBrush(QColor(color))
            r = sz * 0.16
            p.drawEllipse(QPointF(sz / 2, sz / 2), r, r)
        else:
            y_top = sz * 0.32
            y_sag = sz * 0.68
            path = QPainterPath()
            path.moveTo(1, y_top)
            path.cubicTo(sz * 0.30, y_sag + 2, sz * 0.70, y_sag + 2, sz - 1, y_top)
            p.drawPath(path)
            lash = sz * 0.18
            for lx, ly, angle in [
                (sz * 0.18, y_top + (y_sag - y_top) * 0.30, -0.50),
                (sz * 0.34, y_top + (y_sag - y_top) * 0.72, -0.18),
                (sz * 0.50, y_sag + 1,                        0.00),
                (sz * 0.66, y_top + (y_sag - y_top) * 0.72,  0.18),
                (sz * 0.82, y_top + (y_sag - y_top) * 0.30,  0.50),
            ]:
                dx = _math.sin(angle) * lash
                dy = _math.cos(angle) * lash
                p.drawLine(QPointF(lx, ly), QPointF(lx + dx, ly + dy))
        p.end()
        return pix

    def _make_eye_toggle_icon(sz: int = 18) -> QIcon:
        icon = QIcon()
        icon.addPixmap(
            _draw_eye_pixmap(True, sz, "#c5cad3"),
            QIcon.Mode.Normal, QIcon.State.On,
        )
        icon.addPixmap(
            _draw_eye_pixmap(False, sz, "#4b5563"),
            QIcon.Mode.Normal, QIcon.State.Off,
        )
        return icon

    _eye_toggle_icon = None  # created after QApplication exists
    _EYE_BTN_CSS = """
        QPushButton {
            border: none; background: transparent; padding: 0px;
        }
        QPushButton:hover {
            background: rgba(255,255,255,0.06); border-radius: 3px;
        }
    """

    def _metric_widget(caption: str, style_name: str = "") -> tuple:
        """Returns (container_widget, value_label)."""
        w = QWidget()
        w.setStyleSheet("background: transparent;")
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        cap = QLabel(caption)
        cap.setObjectName("metricCaption")
        val = QLabel("—")
        if style_name:
            val.setObjectName(style_name)
        else:
            val.setStyleSheet("font-size: 20px; font-weight: 700; color: #e5e7eb;")
        v.addWidget(cap)
        v.addWidget(val)
        return w, val

    # Application
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(GLOBAL_QSS)
    _eye_toggle_icon = _make_eye_toggle_icon(18)

    win = QMainWindow()
    win.setWindowTitle("Rock Segmentation Analyzer")
    win.resize(1260, 920)
    win.setMinimumSize(900, 600)
    menu_bar = win.menuBar()
    file_menu = menu_bar.addMenu("File")
    ml_menu = menu_bar.addMenu("ML Backend")
    act_open_saved_finetune = ml_menu.addAction("Open Saved Fine-Tune Session...")
    act_open_saved_session = ml_menu.addAction("Open Saved Classify Session...")
    act_train_saved_data = ml_menu.addAction("Train from Saved Data...")
    act_train_external_data = ml_menu.addAction("Train from External Dataset Folder...")
    ml_menu.addSeparator()
    act_setup_shared_dataset = ml_menu.addAction("Setup Shared Dataset for Team...")
    act_train_shared_dataset = ml_menu.addAction("Train from Shared Dataset")
    act_open_shared_dataset = ml_menu.addAction("Open Shared Dataset Folder")
    ml_menu.addSeparator()
    act_open_ml_root = ml_menu.addAction("Open ML Backend Folder")
    file_menu.addSeparator()
    act_exit = file_menu.addAction("Exit")

    central = QWidget()
    central.setObjectName("central")
    win.setCentralWidget(central)
    main_layout = QVBoxLayout(central)
    main_layout.setContentsMargins(0, 0, 0, 0)
    main_layout.setSpacing(0)

    # HEADER
    header = QFrame()
    header.setFixedHeight(56)
    header.setStyleSheet(
        "QFrame { background: #131519; border-bottom: 1px solid #1f2328; }"
    )
    h_lay = QHBoxLayout(header)
    h_lay.setContentsMargins(20, 0, 20, 0)
    title = QLabel("Rock Segmentation Analyzer")
    title.setStyleSheet(
        "font-size: 16px; font-weight: 700; color: #e5e7eb; letter-spacing: 0.5px;"
    )
    subtitle = QLabel("Cellpose  ·  ImageGrains  ·  Fine-Tune  ·  Classification")
    subtitle.setStyleSheet("font-size: 11px; color: #4b5563; padding-left: 12px;")
    h_lay.addWidget(title)
    h_lay.addWidget(subtitle)
    h_lay.addStretch()
    hot_reload_btn = QPushButton("Reload App")
    hot_reload_btn.setObjectName("smallBtn")
    hot_reload_btn.setFixedWidth(96)
    hot_reload_btn.setToolTip("Restart app in place (Ctrl+Shift+R)")
    h_lay.addWidget(hot_reload_btn)
    main_layout.addWidget(header)

    # BODY
    body = QWidget()
    body.setStyleSheet("background: #0f1114;")
    body_lay = QHBoxLayout(body)
    body_lay.setContentsMargins(16, 16, 16, 16)
    body_lay.setSpacing(16)

    # -- LEFT column: QStackedWidget with three pages ---------------------------
    from PySide6.QtWidgets import QStackedWidget, QTabWidget

    left_stack = QStackedWidget()
    left_stack.setMinimumWidth(340)
    left_stack.setMaximumWidth(420)

    # PAGE 0 — Analysis controls (Input / Parameters / Analyze)
    analysis_page = QScrollArea()
    analysis_page.setWidgetResizable(True)
    ap_inner = QWidget()
    ap_inner.setStyleSheet("background: transparent;")
    ap_layout = QVBoxLayout(ap_inner)
    ap_layout.setContentsMargins(0, 0, 6, 0)
    ap_layout.setSpacing(14)

    # --- 1. INPUT card --------------------------------------------------------
    input_card = _card()
    ic_lay = QVBoxLayout(input_card)
    ic_lay.setContentsMargins(18, 16, 18, 18)
    ic_lay.setSpacing(10)
    ic_lay.addWidget(_section_title("Input"))
    ic_lay.addWidget(_sep())

    image_edit = QLineEdit()
    image_edit.setPlaceholderText("Path to rock image (jpg/png/tif)…")
    out_edit = QLineEdit(str((Path.cwd() / "rock_outputs").resolve()))
    model_edit = QLineEdit()
    model_edit.setPlaceholderText("(auto-detected)")

    def _browse_file(target):
        path, _ = QFileDialog.getOpenFileName(
            win, "Select Image", "",
            "Images (*.jpg *.jpeg *.png *.tif *.tiff);;All (*)")
        if path:
            target.setText(path)

    def _browse_dir(target):
        path = QFileDialog.getExistingDirectory(win, "Select Directory")
        if path:
            target.setText(path)

    for label_text, widget, slot in [
        ("Image", image_edit, lambda: _browse_file(image_edit)),
        ("Output directory", out_edit, lambda: _browse_dir(out_edit)),
        ("Model (optional)", model_edit, lambda: _browse_file(model_edit)),
    ]:
        lbl = QLabel(label_text)
        lbl.setObjectName("dimLabel")
        ic_lay.addWidget(lbl)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(widget, 1)
        row.addWidget(_browse_btn(slot))
        ic_lay.addLayout(row)

    ap_layout.addWidget(input_card)

    # --- 2. PARAMETERS card ---------------------------------------------------
    params_card = _card()
    pc_lay = QVBoxLayout(params_card)
    pc_lay.setContentsMargins(18, 16, 18, 18)
    pc_lay.setSpacing(10)
    pc_lay.addWidget(_section_title("Segmentation Parameters"))
    pc_lay.addWidget(_sep())

    gpu_chk = QCheckBox("Use GPU acceleration")
    gpu_chk.setChecked(True)
    pc_lay.addWidget(gpu_chk)

    param_grid = QGridLayout()
    param_grid.setHorizontalSpacing(14)
    param_grid.setVerticalSpacing(8)

    diameter_edit = QLineEdit("")
    diameter_edit.setPlaceholderText("auto")
    min_size_edit = QLineEdit("15")
    edge_filter_edit = QLineEdit("0")
    min_grain_edit = QLineEdit("0")
    grid_resample_edit = QLineEdit("0")
    max_dim_edit = QLineEdit("3000")
    basis_combo = QComboBox()
    basis_combo.addItems(["raw", "diagnostic"])

    fields = [
        ("Diameter", diameter_edit), ("Min size", min_size_edit),
        ("Edge filter", edge_filter_edit), ("Min grain size", min_grain_edit),
        ("Grid resample", grid_resample_edit), ("Max dimension", max_dim_edit),
    ]
    for idx, (label_text, w) in enumerate(fields):
        r, c = divmod(idx, 3)
        lbl = QLabel(label_text)
        lbl.setObjectName("dimLabel")
        sub = QVBoxLayout()
        sub.setSpacing(3)
        sub.addWidget(lbl)
        sub.addWidget(w)
        param_grid.addLayout(sub, r, c)

    pc_lay.addLayout(param_grid)

    basis_row = QHBoxLayout()
    bl = QLabel("Count basis")
    bl.setObjectName("dimLabel")
    basis_row.addWidget(bl)
    basis_row.addWidget(basis_combo, 1)
    basis_row.addStretch(2)
    pc_lay.addLayout(basis_row)

    ap_layout.addWidget(params_card)

    # --- 3. ACTIONS card (Analyze only) ----------------------------------------
    action_card = _card()
    ac_lay = QVBoxLayout(action_card)
    ac_lay.setContentsMargins(18, 16, 18, 18)
    ac_lay.setSpacing(10)
    ac_lay.addWidget(_section_title("Analyze"))
    ac_lay.addWidget(_sep())

    run_btn = QPushButton("  ▶  Analyze Image")
    run_btn.setObjectName("accent")
    run_btn.setMinimumHeight(38)
    run_btn.setStyleSheet("""
        QPushButton {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #2563eb, stop:1 #3b82f6);
            border: none; color: white; padding: 8px 24px;
            font-size: 13px; font-weight: 700; border-radius: 6px;
            text-align: left;
        }
        QPushButton:hover {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #3b82f6, stop:1 #60a5fa);
        }
        QPushButton:disabled { background: #1e3a5f; color: #4b5563; }
    """)
    ac_lay.addWidget(run_btn)

    an_next_btn = QPushButton("  ➜  Next Step: Fine-Tune")
    an_next_btn.setObjectName("ghost")
    an_next_btn.setMinimumHeight(32)
    ac_lay.addWidget(an_next_btn)

    progress = QProgressBar()
    progress.setRange(0, 100)
    progress.setValue(0)
    progress.setFixedHeight(14)
    progress.setTextVisible(False)
    ac_lay.addWidget(progress)

    status_lbl = QLabel("Select an image and press ▶ Analyze")
    status_lbl.setStyleSheet("color: #60a5fa; font-size: 11px;")
    status_lbl.setWordWrap(True)
    ac_lay.addWidget(status_lbl)

    ap_layout.addWidget(action_card)
    ap_layout.addStretch()

    analysis_page.setWidget(ap_inner)
    left_stack.addWidget(analysis_page)          # index 0

    # PAGE 1 — Fine-Tune side panel  (Napari-like tools)
    ft_page = QScrollArea()
    ft_page.setWidgetResizable(True)
    ft_inner = QWidget()
    ft_inner.setStyleSheet("background: transparent;")
    ft_layout = QVBoxLayout(ft_inner)
    ft_layout.setContentsMargins(0, 0, 6, 0)
    ft_layout.setSpacing(14)

    # 1. Tool bar card
    tool_card = _card()
    tc_lay = QVBoxLayout(tool_card)
    tc_lay.setContentsMargins(14, 12, 14, 14)
    tc_lay.setSpacing(8)
    tc_lay.addWidget(_section_title("Tools"))
    tc_lay.addWidget(_sep())

    _TOOL_BTN_CSS = """
        QPushButton {{
            background: #1f2937;
            border: 1px solid #2b2f38;
            border-radius: 6px;
            color: {fg};
            font-family: "Segoe UI", "Arial", sans-serif;
            font-size: 11px;
            font-weight: 700;
            padding: 0px;
        }}
        QPushButton:hover {{ background: #2b3544; border-color: #3b82f6; }}
        QPushButton:checked {{ background: #2563eb; color: #ffffff; border-color: #2563eb; }}
    """
    _BLUE_BTN_CSS = """
        QPushButton {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #2563eb, stop:1 #3b82f6);
            border: none; color: white; padding: 8px 24px;
            font-size: 13px; font-weight: 700; border-radius: 6px;
            text-align: left;
        }
        QPushButton:hover {
            background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #3b82f6, stop:1 #60a5fa);
        }
        QPushButton:disabled { background: #1e3a5f; color: #4b5563; }
    """
    # ── icon helpers ────────────────────────────────────────────────────
    _TOOL_ICON_FILES = {
        "deselect":    "cross.png",
        "add_pt":      "add-anchor.png",
        "brush":       "paint-brush.png",
        "fill":        "paint-bucket.png",
        "pick":        "color-picker.png",
        "undo":        "undo.png",
        "color_wheel": "colour.png",
    }
    _tool_icon_dir = REPO_ROOT / "assets" / "tool_icons"

    def _builtin_tool_icon(tid: str, color_hex: str) -> QIcon:
        sz = 18
        pix = QPixmap(sz, sz)
        pix.fill(QColor(0, 0, 0, 0))
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = QColor(color_hex)
        pen = QPen(c); pen.setWidth(2)
        p.setPen(pen); p.setBrush(c)
        if tid == "deselect":
            p.setBrush(QColor(0, 0, 0, 0))
            p.drawEllipse(6, 6, 12, 12)
            p.drawLine(8, 8, 16, 16); p.drawLine(16, 8, 8, 16)
        elif tid == "add_pt":
            p.setPen(QPen(c, 2))
            p.drawLine(12, 5, 12, 19); p.drawLine(5, 12, 19, 12)
        elif tid == "brush":
            path = QPainterPath()
            path.moveTo(6, 17); path.lineTo(11, 12); path.lineTo(16, 17)
            path.lineTo(11, 22); path.closeSubpath()
            p.drawPath(path); p.drawRoundedRect(11, 3, 7, 12, 3, 3)
        elif tid == "fill":
            p.drawRoundedRect(5, 4, 10, 10, 2, 2)
            p.drawEllipse(15, 13, 5, 7)
        elif tid == "pick":
            p.setPen(QPen(c, 2))
            p.drawEllipse(6, 6, 7, 7); p.drawLine(12, 12, 19, 19)
            p.drawEllipse(17, 17, 3, 3)
        elif tid in ("undo", "redo"):
            p.setPen(QPen(c, 2)); p.setBrush(QColor(0, 0, 0, 0))
            path = QPainterPath()
            if tid == "undo":
                path.moveTo(18, 7); path.cubicTo(10, 7, 7, 9, 7, 13)
                path.cubicTo(7, 17, 10, 19, 16, 19)
                p.drawPath(path)
                p.drawLine(7, 13, 11, 10); p.drawLine(7, 13, 11, 16)
            else:
                path.moveTo(6, 7); path.cubicTo(14, 7, 17, 9, 17, 13)
                path.cubicTo(17, 17, 14, 19, 8, 19)
                p.drawPath(path)
                p.drawLine(17, 13, 13, 10); p.drawLine(17, 13, 13, 16)
        p.end()
        return QIcon(pix)

    def _tool_icon(tid: str) -> QIcon | None:
        if tid == "redo":
            undo_fp = _tool_icon_dir / _TOOL_ICON_FILES.get("undo", "")
            if undo_fp.exists():
                px = QPixmap(str(undo_fp))
                if not px.isNull():
                    mirrored = px.transformed(QTransform().scale(-1, 1))
                    return QIcon(mirrored)
        fp = _tool_icon_dir / _TOOL_ICON_FILES.get(tid, "")
        if fp.exists():
            return QIcon(str(fp))
        return None

    # Row 1: selection / drawing tools
    tool_row1 = QHBoxLayout()
    tool_row1.setSpacing(5)
    _TOOLS_ROW1 = [
        ("deselect", "Deselect  [Esc]",                          "#9ca3af"),
        ("add_pt",   "Add region (click)",                        "#34d399"),
        ("brush",    "Brush  [B]",                                "#60a5fa"),
        ("fill",     "Fill region  [F]",                          "#f59e0b"),
        ("pick",     "Pick ADD color from existing add  [P]",     "#a78bfa"),
        ("undo",     "Undo  [Ctrl+Z]",                            "#9ca3af"),
        ("redo",     "Redo  [Ctrl+Y]",                            "#9ca3af"),
    ]
    _tool_btns: dict[str, QPushButton] = {}
    for tid, tip, fg in _TOOLS_ROW1:
        b = QPushButton("")
        b.setToolTip(tip)
        b.setFixedSize(30, 30)
        b.setStyleSheet(_TOOL_BTN_CSS.format(fg=fg))
        b.setCheckable(tid not in ("undo", "redo"))
        icon = _tool_icon(tid)
        if icon is None:
            icon = _builtin_tool_icon(tid, fg)
        b.setIcon(icon)
        b.setIconSize(QSize(24, 24))
        _tool_btns[tid] = b
        tool_row1.addWidget(b)
    tool_row1.addStretch()
    tc_lay.addLayout(tool_row1)

    # Row 3: add-color picker
    add_color_row = QHBoxLayout()
    add_color_row.setSpacing(6)
    add_color_lbl = QLabel("Add Color")
    add_color_lbl.setStyleSheet("color: #9ca3af; font-size: 11px;")
    ft_add_color_combo = QComboBox()
    ft_add_color_combo.setMinimumWidth(126)
    ft_add_color_preview = QPushButton()
    ft_add_color_preview.setFixedSize(22, 20)
    ft_add_color_preview.setEnabled(False)
    ft_add_color_preview.setStyleSheet(
        "QPushButton { border: 1px solid #4b5563; border-radius: 4px; background: #14b86f; }"
    )
    ft_add_color_wheel_btn = QPushButton("")
    ft_add_color_wheel_btn.setFixedSize(30, 20)
    ft_add_color_wheel_btn.setToolTip("Open color wheel for selected ADD slot")
    wheel_icon = _tool_icon("color_wheel")
    if wheel_icon is not None:
        ft_add_color_wheel_btn.setIcon(wheel_icon)
        ft_add_color_wheel_btn.setIconSize(QSize(14, 14))
    else:
        ft_add_color_wheel_btn.setText("🎨")
    add_color_row.addWidget(add_color_lbl)
    add_color_row.addWidget(ft_add_color_combo, 1)
    add_color_row.addWidget(ft_add_color_preview)
    add_color_row.addWidget(ft_add_color_wheel_btn)
    tc_lay.addLayout(add_color_row)

    _tool_btns["brush"].setChecked(True)

    ft_layout.addWidget(tool_card)

    # 2. Layer controls card
    layer_card = _card()
    lc_lay = QVBoxLayout(layer_card)
    lc_lay.setContentsMargins(14, 12, 14, 14)
    lc_lay.setSpacing(0)
    lc_lay.addWidget(_section_title("Layer Controls"))
    lc_lay.addWidget(_sep())

    # --- grid layout for tidy alignment ---
    from PySide6.QtWidgets import QGridLayout as _QGL
    ctrl_grid = _QGL()
    ctrl_grid.setContentsMargins(0, 8, 0, 0)
    ctrl_grid.setHorizontalSpacing(8)
    ctrl_grid.setVerticalSpacing(10)

    _dim_lbl_css = "color: #6b7280; font-size: 11px;"
    _val_lbl_css = "color: #e5e7eb; font-size: 11px; font-weight: 700;"

    # Row 0: opacity
    _op_lbl = QLabel("opacity")
    _op_lbl.setStyleSheet(_dim_lbl_css)
    ft_opacity_slider = QSlider(Qt.Orientation.Horizontal)
    ft_opacity_slider.setRange(0, 100)
    ft_opacity_slider.setValue(35)
    ft_opacity_lbl = QLabel("0.35")
    ft_opacity_lbl.setFixedWidth(32)
    ft_opacity_lbl.setStyleSheet(_val_lbl_css)
    ctrl_grid.addWidget(_op_lbl, 0, 0)
    ctrl_grid.addWidget(ft_opacity_slider, 0, 1)
    ctrl_grid.addWidget(ft_opacity_lbl, 0, 2)

    # Row 1: edit mode  (toggle button)
    _md_lbl = QLabel("mode")
    _md_lbl.setStyleSheet(_dim_lbl_css)
    ft_mode_btn = QPushButton("  ADD  ")
    ft_mode_btn.setCheckable(True)
    ft_mode_btn.setChecked(False)  # unchecked = add, checked = delete
    ft_mode_btn.setStyleSheet("""
        QPushButton {
            background: #065f46; color: #34d399; border: 1px solid #059669;
            border-radius: 5px; padding: 4px 14px; font-size: 11px; font-weight: 700;
        }
        QPushButton:checked {
            background: #7f1d1d; color: #fca5a5; border-color: #dc2626;
        }
        QPushButton:hover { border-width: 2px; }
    """)
    _mode_swatch = QLabel()
    _mode_swatch.setFixedSize(10, 10)
    _mode_swatch.setStyleSheet("background: #34d399; border-radius: 5px;")
    _md_row = QHBoxLayout()
    _md_row.setSpacing(6)
    _md_row.addWidget(_mode_swatch)
    _md_row.addWidget(ft_mode_btn)
    _md_row.addStretch()
    ctrl_grid.addWidget(_md_lbl, 1, 0)
    ctrl_grid.addLayout(_md_row, 1, 1, 1, 2)

    # Row 2: brush size
    _bs_lbl = QLabel("brush size")
    _bs_lbl.setStyleSheet(_dim_lbl_css)
    ft_brush_slider = QSlider(Qt.Orientation.Horizontal)
    ft_brush_slider.setRange(2, 80)
    ft_brush_slider.setValue(12)
    ft_brush_lbl = QLabel("12")
    ft_brush_lbl.setFixedWidth(32)
    ft_brush_lbl.setStyleSheet(_val_lbl_css)
    ctrl_grid.addWidget(_bs_lbl, 2, 0)
    ctrl_grid.addWidget(ft_brush_slider, 2, 1)
    ctrl_grid.addWidget(ft_brush_lbl, 2, 2)

    ctrl_grid.setColumnMinimumWidth(0, 80)
    ctrl_grid.setColumnStretch(1, 1)
    lc_lay.addLayout(ctrl_grid)

    ft_layout.addWidget(layer_card)

    # 3. Layer list card
    ll_card = _card()
    ll_lay = QVBoxLayout(ll_card)
    ll_lay.setContentsMargins(14, 12, 14, 14)
    ll_lay.setSpacing(4)
    ll_lay.addWidget(_section_title("Layer List"))
    ll_lay.addWidget(_sep())

    _LAYER_DEFS = [
        ("segmentation",  "#3a86ff", False),   # not selectable as edit target
        ("add_rocks",     "#4caf50", True),
        ("delete_rocks",  "#f44336", True),
        ("image",         "#6b7280", False),
    ]

    # (eye icon + _EYE_BTN_CSS defined in helpers above)
    _LAYER_ROW_CSS_NORMAL = (
        "QFrame {{ background: transparent; border-radius: 4px; }}"
    )
    _LAYER_ROW_CSS_SELECTED = (
        "QFrame {{ background: #1e293b; border: 1px solid #2563eb; border-radius: 4px; }}"
    )

    _layer_eye_btns: dict[str, QPushButton] = {}
    _layer_visibility: dict[str, bool] = {}
    _layer_row_frames: dict[str, QFrame] = {}
    _active_edit_layer: dict[str, str] = {"name": "add_rocks"}

    for layer_name, color, selectable in _LAYER_DEFS:
        _layer_visibility[layer_name] = True

        row_frame = QFrame()
        row_frame.setFixedHeight(30)
        row_frame.setStyleSheet(_LAYER_ROW_CSS_SELECTED if layer_name == "add_rocks" else _LAYER_ROW_CSS_NORMAL)
        row_frame.setCursor(QCursor(Qt.CursorShape.PointingHandCursor) if selectable else QCursor(Qt.CursorShape.ArrowCursor))
        rl = QHBoxLayout(row_frame)
        rl.setContentsMargins(6, 2, 6, 2)
        rl.setSpacing(8)

        # visibility toggle
        eye = QPushButton()
        eye.setToolTip(f"Toggle {layer_name} visibility")
        eye.setCheckable(True)
        eye.setChecked(True)
        eye.setFixedSize(22, 22)
        eye.setIcon(_eye_toggle_icon)
        eye.setIconSize(QSize(18, 18))
        eye.setStyleSheet(_EYE_BTN_CSS)

        # Color swatch.
        swatch = QLabel()
        swatch.setFixedSize(10, 10)
        swatch.setStyleSheet(f"background: {color}; border-radius: 5px; border: none;")

        # name
        name_lbl = QLabel(layer_name)
        name_lbl.setStyleSheet("font-size: 11px; color: #c5cad3; background: transparent; border: none;")

        rl.addWidget(eye)
        rl.addWidget(swatch)
        rl.addWidget(name_lbl, 1)

        ll_lay.addWidget(row_frame)
        _layer_eye_btns[layer_name] = eye
        _layer_row_frames[layer_name] = row_frame

    def _select_edit_layer(layer_name: str) -> None:
        """Highlight clicked layer and switch edit mode."""
        _active_edit_layer["name"] = layer_name
        for ln, frm in _layer_row_frames.items():
            if ln == layer_name:
                frm.setStyleSheet(_LAYER_ROW_CSS_SELECTED)
            else:
                frm.setStyleSheet(_LAYER_ROW_CSS_NORMAL)
        if layer_name == "add_rocks":
            new_mode = "add"
        elif layer_name == "delete_rocks":
            new_mode = "delete"
        else:
            return
        embedded_editor._set_mode(new_mode)
        ft_mode_btn.setChecked(new_mode == "delete")
        ft_mode_btn.setText("  DELETE  " if new_mode == "delete" else "  ADD  ")
        _mode_swatch.setStyleSheet(
            f"background: {'#fca5a5' if new_mode == 'delete' else '#34d399'}; border-radius: 5px;"
        )
        ft_status.setText(f"Edit mode: {new_mode}")

    # wire clickable layer rows  (only for add_rocks / delete_rocks)
    for layer_name, _color, selectable in _LAYER_DEFS:
        if selectable:
            frm = _layer_row_frames[layer_name]
            # Install a mouse-press event filter
            frm.mousePressEvent = (lambda ln: lambda e: _select_edit_layer(ln))(layer_name)

    ft_layout.addWidget(ll_card)

    # 4. Actions card
    ft_actions_card = _card()
    fta_lay = QVBoxLayout(ft_actions_card)
    fta_lay.setContentsMargins(18, 16, 18, 18)
    fta_lay.setSpacing(10)
    fta_lay.addWidget(_section_title("Actions"))
    fta_lay.addWidget(_sep())

    # ── Primary: Apply preview ────────────────────────────────────────────
    ft_apply_btn = QPushButton("  ✔  Apply Fine-Tune (Preview)")
    ft_apply_btn.setMinimumHeight(38)
    ft_apply_btn.setStyleSheet(_BLUE_BTN_CSS)
    fta_lay.addWidget(ft_apply_btn)

    # ── Secondary: Save final fine-tune ───────────────────────────────────
    ft_save_btn = QPushButton("  💾  Save Fine-Tune")
    ft_save_btn.setMinimumHeight(38)
    ft_save_btn.setStyleSheet(_BLUE_BTN_CSS)
    fta_lay.addWidget(ft_save_btn)

    ft_next_btn = QPushButton("  ➜  Next Step: Classify (without save)")
    ft_next_btn.setObjectName("ghost")
    ft_next_btn.setMinimumHeight(32)
    fta_lay.addWidget(ft_next_btn)

    ft_save_bar = QProgressBar()
    ft_save_bar.setRange(0, 0)
    ft_save_bar.setFixedHeight(3)
    ft_save_bar.setTextVisible(False)
    ft_save_bar.setVisible(False)
    ft_save_bar.setStyleSheet(
        "QProgressBar { background: #1f2937; border: none; border-radius: 2px; }"
        "QProgressBar::chunk { background: #3b82f6; border-radius: 2px; }"
    )
    fta_lay.addWidget(ft_save_bar)

    # ── Secondary: Clear ──────────────────────────────────────────────────
    ft_clear_btn = QPushButton("✕  Clear Edits")
    ft_clear_btn.setObjectName("danger")
    ft_clear_btn.setMinimumHeight(30)
    fta_lay.addWidget(ft_clear_btn)

    # ── Status label ──────────────────────────────────────────────────────
    ft_status = QLabel("Run analysis first to enable fine-tuning")
    ft_status.setWordWrap(True)
    ft_status.setStyleSheet("color: #60a5fa; font-size: 11px;")
    fta_lay.addWidget(ft_status)

    ft_layout.addWidget(ft_actions_card)
    ft_layout.addStretch()

    ft_page.setWidget(ft_inner)
    left_stack.addWidget(ft_page)                # index 1

    # PAGE 2 — Classification side panel
    cls_page = QScrollArea()
    cls_page.setWidgetResizable(True)
    cls_inner = QWidget()
    cls_inner.setStyleSheet("background: transparent;")
    cls_layout = QVBoxLayout(cls_inner)
    cls_layout.setContentsMargins(0, 0, 6, 0)
    cls_layout.setSpacing(14)

    class_catalog: list[dict[str, object]] = [
        {"name": "unlabeled", "color": (0, 0, 0)},
        {"name": "ash", "color": (255, 159, 67)},
        {"name": "pumice", "color": (255, 99, 132)},
        {"name": "lithic", "color": (72, 201, 176)},
        {"name": "crystal", "color": (120, 111, 255)},
        {"name": "glass", "color": (0, 210, 255)},
        {"name": "unknown", "color": (176, 190, 197)},
    ]

    def _class_names() -> list[str]:
        return [str(x["name"]) for x in class_catalog]

    def _class_colors() -> list[tuple[int, int, int]]:
        return [tuple(x["color"]) for x in class_catalog]

    def _next_class_color(seed: int) -> tuple[int, int, int]:
        # Deterministic vivid color wheel for user-added classes.
        hue = (seed * 0.618033988749895) % 1.0
        import colorsys as _cs
        r, g, b = _cs.hsv_to_rgb(hue, 0.70, 0.95)
        return int(r * 255), int(g * 255), int(b * 255)

    def _catalog_path() -> Path:
        out = out_edit.text().strip() or "."
        return Path(out).expanduser().resolve() / "ml_backend" / "class_catalog.json"

    def _save_class_catalog_to_disk() -> None:
        try:
            cp = _catalog_path()
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps({"classes": class_catalog}, indent=2), encoding="utf-8")
            _upload_ml_backend_shared_file(cp, object_name="class_catalog.json")
        except Exception:
            pass

    def _load_class_catalog_from_disk() -> None:
        out_root = Path(out_edit.text().strip() or ".").expanduser().resolve()
        _prefetch_ml_backend_assets(output_root=out_root)
        cp = _catalog_path()
        if not cp.exists():
            return
        try:
            payload = json.loads(cp.read_text(encoding="utf-8"))
            classes = payload.get("classes", [])
            cleaned: list[dict[str, object]] = []
            for row in classes:
                nm = str(row.get("name", "")).strip().lower()
                color = row.get("color", [128, 128, 128])
                if not nm:
                    continue
                if isinstance(color, (list, tuple)) and len(color) >= 3:
                    clr = (int(color[0]), int(color[1]), int(color[2]))
                else:
                    clr = _next_class_color(len(cleaned) + 1)
                cleaned.append({"name": nm, "color": clr})
            if cleaned and cleaned[0]["name"] != "unlabeled":
                cleaned.insert(0, {"name": "unlabeled", "color": (0, 0, 0)})
            if len(cleaned) >= 2:
                class_catalog.clear()
                class_catalog.extend(cleaned)
        except Exception:
            pass

    cls_tool_card = _card()
    ctc = QVBoxLayout(cls_tool_card)
    ctc.setContentsMargins(14, 12, 14, 14)
    ctc.setSpacing(8)
    ctc.addWidget(_section_title("Classify Tools"))
    ctc.addWidget(_sep())

    # Hidden combo — kept as data backend for class tracking
    cls_combo = DownwardComboBox()
    cls_combo.hide()

    # Read-only "active class" display
    _cls_active_row = QHBoxLayout()
    _cls_active_row.setSpacing(8)
    _cls_active_swatch = QLabel()
    _cls_active_swatch.setFixedSize(12, 12)
    _cls_active_swatch.setStyleSheet("background: #34d399; border-radius: 6px;")
    _cls_active_name = QLabel("—")
    _cls_active_name.setStyleSheet(
        "font-size: 12px; font-weight: 600; color: #e5e7eb; background: transparent;"
    )
    _cls_active_row.addWidget(_cls_active_swatch)
    _cls_active_row.addWidget(_cls_active_name, 1)
    ctc.addLayout(_cls_active_row)

    cls_tool_row = QHBoxLayout()
    cls_tool_row.setSpacing(5)
    cls_tool_btns: dict[str, QPushButton] = {}
    for label, tid, tip, fg in [
        (" B ", "brush", "Brush assign [B]", "#60a5fa"),
        (" F ", "fill", "Fill whole grain [F]", "#f59e0b"),
        (" P ", "pick", "Pick class from grain [P]", "#a78bfa"),
        (" H ", "pan", "Pan / drag", "#9ca3af"),
        ("Undo", "undo", "Undo [Ctrl+Z]", "#9ca3af"),
        ("Redo", "redo", "Redo [Ctrl+Y]", "#9ca3af"),
    ]:
        b = QPushButton(label)
        b.setToolTip(tip)
        b.setFixedHeight(30)
        b.setStyleSheet(_TOOL_BTN_CSS.format(fg=fg))
        b.setCheckable(tid not in ("undo", "redo"))
        cls_tool_btns[tid] = b
        cls_tool_row.addWidget(b)
    cls_tool_btns["brush"].setChecked(True)
    ctc.addLayout(cls_tool_row)

    cls_brush_row = QHBoxLayout()
    cls_brush_row.setSpacing(8)
    cls_brush_lbl = QLabel("brush size")
    cls_brush_lbl.setStyleSheet("color: #6b7280; font-size: 11px;")
    cls_brush_slider = QSlider(Qt.Orientation.Horizontal)
    cls_brush_slider.setRange(2, 80)
    cls_brush_slider.setValue(12)
    cls_brush_val = QLabel("12")
    cls_brush_val.setStyleSheet("color: #e5e7eb; font-size: 11px; font-weight: 700;")
    cls_brush_val.setFixedWidth(28)
    cls_brush_row.addWidget(cls_brush_lbl)
    cls_brush_row.addWidget(cls_brush_slider, 1)
    cls_brush_row.addWidget(cls_brush_val)
    ctc.addLayout(cls_brush_row)

    cls_opacity_row = QHBoxLayout()
    cls_opacity_row.setSpacing(8)
    cls_opacity_lbl = QLabel("overlay opacity")
    cls_opacity_lbl.setStyleSheet("color: #6b7280; font-size: 11px;")
    cls_opacity_slider = QSlider(Qt.Orientation.Horizontal)
    cls_opacity_slider.setRange(0, 100)
    cls_opacity_slider.setValue(45)
    cls_opacity_val = QLabel("0.45")
    cls_opacity_val.setStyleSheet("color: #e5e7eb; font-size: 11px; font-weight: 700;")
    cls_opacity_val.setFixedWidth(34)
    cls_opacity_row.addWidget(cls_opacity_lbl)
    cls_opacity_row.addWidget(cls_opacity_slider, 1)
    cls_opacity_row.addWidget(cls_opacity_val)
    ctc.addLayout(cls_opacity_row)
    cls_layout.addWidget(cls_tool_card)

    cls_layer_card = _card()
    clc = QVBoxLayout(cls_layer_card)
    clc.setContentsMargins(14, 12, 14, 14)
    clc.setSpacing(4)
    clc.addWidget(_section_title("Layer List"))
    clc.addWidget(_sep())

    cls_labels_head = QHBoxLayout()
    cls_labels_head.setSpacing(6)
    cls_labels_head.addWidget(QLabel("Class labels"))
    cls_labels_head.addStretch()
    cls_add_btn_2 = QPushButton("+")
    cls_add_btn_2.setToolTip("Add a new class label")
    cls_add_btn_2.setFixedSize(24, 24)
    cls_add_btn_2.setStyleSheet(
        "QPushButton { font-size: 15px; font-weight: 700; padding: 0px; }"
    )
    cls_labels_head.addWidget(cls_add_btn_2)
    clc.addLayout(cls_labels_head)

    cls_labels_box = QVBoxLayout()
    cls_labels_box.setSpacing(3)
    clc.addLayout(cls_labels_box)
    clc.addWidget(_sep())

    cls_eye_btns: dict[str, QPushButton] = {}
    for layer_name, sw in [("classes", "#34d399"), ("segmentation", "#3a86ff"), ("image", "#6b7280")]:
        row = QHBoxLayout()
        eye = QPushButton()
        eye.setCheckable(True)
        eye.setChecked(True)
        eye.setFixedSize(22, 22)
        eye.setIcon(_eye_toggle_icon)
        eye.setIconSize(QSize(18, 18))
        eye.setStyleSheet(_EYE_BTN_CSS)
        dot = QLabel()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(f"background: {sw}; border-radius: 5px;")
        nm = QLabel(layer_name)
        nm.setStyleSheet("font-size: 11px; color: #c5cad3;")
        row.addWidget(eye)
        row.addWidget(dot)
        row.addWidget(nm, 1)
        clc.addLayout(row)
        cls_eye_btns[layer_name] = eye
    cls_layout.addWidget(cls_layer_card)

    cls_action_card = _card()
    cac = QVBoxLayout(cls_action_card)
    cac.setContentsMargins(18, 16, 18, 18)
    cac.setSpacing(10)
    cac.addWidget(_section_title("Actions"))
    cac.addWidget(_sep())

    # ── Primary: Save ─────────────────────────────────────────────────────
    cls_save_btn = QPushButton("  💾  Save Classifications")
    cls_save_btn.setMinimumHeight(38)
    cls_save_btn.setStyleSheet(_BLUE_BTN_CSS)
    cac.addWidget(cls_save_btn)

    cls_save_bar = QProgressBar()
    cls_save_bar.setRange(0, 0)
    cls_save_bar.setFixedHeight(3)
    cls_save_bar.setTextVisible(False)
    cls_save_bar.setVisible(False)
    cls_save_bar.setStyleSheet(
        "QProgressBar { background: #1f2937; border: none; border-radius: 2px; }"
        "QProgressBar::chunk { background: #3b82f6; border-radius: 2px; }"
    )
    cac.addWidget(cls_save_bar)

    # ── Secondary row: Clear  ·  Open ML Folder ───────────────────────────
    _sec_row = QHBoxLayout()
    _sec_row.setSpacing(8)
    cls_clear_btn = QPushButton("✕  Clear")
    cls_clear_btn.setObjectName("danger")
    cls_clear_btn.setMinimumHeight(30)
    _sec_row.addWidget(cls_clear_btn)
    cls_open_ml_btn = QPushButton("📁  ML Folder")
    cls_open_ml_btn.setObjectName("ghost")
    cls_open_ml_btn.setMinimumHeight(30)
    _sec_row.addWidget(cls_open_ml_btn)
    cac.addLayout(_sec_row)

    # ── Explain: Why this class? (Grad-CAM) ─────────────────────────────
    cls_explain_btn = QPushButton("  🔍  Why this class? (Explain)")
    cls_explain_btn.setToolTip(
        "Pick a grain with the Pick tool [P], then click here to see what the model focused on (Grad-CAM)."
    )
    cls_explain_btn.setObjectName("ghost")
    cls_explain_btn.setMinimumHeight(30)
    cac.addWidget(cls_explain_btn)

    cac.addWidget(_sep())
    cac.addWidget(_section_title("Train Model"))
    cac.addWidget(_sep())

    # ── Epochs row ────────────────────────────────────────────────────────
    cls_train_row = QHBoxLayout()
    cls_train_row.setSpacing(8)
    cls_train_lbl = QLabel("Epochs")
    cls_train_lbl.setStyleSheet("color: #9ca3af; font-size: 12px;")
    cls_epochs_edit = QLineEdit("20")
    cls_epochs_edit.setFixedSize(52, 28)
    cls_epochs_edit.setPlaceholderText("20")
    cls_epochs_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
    cls_train_row.addWidget(cls_train_lbl)
    cls_train_row.addWidget(cls_epochs_edit)
    cls_train_row.addStretch(1)
    cac.addLayout(cls_train_row)

    # ── Train button ──────────────────────────────────────────────────────
    cls_train_btn = QPushButton("  ⚡  Train Model from Saved Labels")
    cls_train_btn.setMinimumHeight(38)
    cls_train_btn.setStyleSheet(_BLUE_BTN_CSS)
    cac.addWidget(cls_train_btn)

    cls_train_bar = QProgressBar()
    cls_train_bar.setRange(0, 100)
    cls_train_bar.setValue(0)
    cls_train_bar.setFixedHeight(3)
    cls_train_bar.setTextVisible(False)
    cls_train_bar.setStyleSheet(
        "QProgressBar { background: #1f2937; border: none; border-radius: 2px; }"
        "QProgressBar::chunk { background: #3b82f6; border-radius: 2px; }"
    )
    cac.addWidget(cls_train_bar)

    # ── Status label ──────────────────────────────────────────────────────
    cls_status = QLabel("Run analysis first to enable classification")
    cls_status.setWordWrap(True)
    cls_status.setStyleSheet("color: #60a5fa; font-size: 11px;")
    cac.addWidget(cls_status)
    cls_layout.addWidget(cls_action_card)
    cls_layout.addStretch()

    cls_page.setWidget(cls_inner)
    left_stack.addWidget(cls_page)               # index 2

    # -- RIGHT area (previews + results) ----------------------------------------
    right_widget = QWidget()
    right_widget.setStyleSheet("background: transparent;")
    right_lay = QVBoxLayout(right_widget)
    right_lay.setContentsMargins(0, 0, 0, 0)
    right_lay.setSpacing(14)

    # --- Results strip ---------------------------------------------------------
    results_card = _card()
    rc_lay = QHBoxLayout(results_card)
    rc_lay.setContentsMargins(20, 14, 20, 14)
    rc_lay.setSpacing(28)

    m1w, raw_lbl = _metric_widget("Raw count")
    m2w, diag_count_lbl = _metric_widget("Diagnostic count")
    m3w, selected_lbl = _metric_widget("Selected count", "bigNum")
    m4w, fine_lbl = _metric_widget("Fine-tuned count", "greenNum")

    for mw in (m1w, m2w, m3w, m4w):
        rc_lay.addWidget(mw)
    rc_lay.addStretch()

    minio_console_btn = QPushButton("MinIO Console")
    minio_console_btn.setObjectName("smallBtn")
    minio_console_btn.setFixedWidth(120)
    rc_lay.addWidget(minio_console_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    open_out_btn = QPushButton("Open Folder")
    open_out_btn.setObjectName("smallBtn")
    open_out_btn.setFixedWidth(100)
    rc_lay.addWidget(open_out_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    right_lay.addWidget(results_card)

    # --- Tabbed area: Previews | Fine-Tune ------------------------------------
    tabs = QTabWidget()
    tabs.setStyleSheet("""
        QTabWidget::pane {
            background: #1b1e23;
            border: 1px solid #2b2f38;
            border-top: none;
            border-radius: 0 0 10px 10px;
        }
        QTabBar::tab {
            background: #161920;
            color: #6b7280;
            border: 1px solid #2b2f38;
            border-bottom: none;
            padding: 8px 24px;
            font-size: 12px;
            font-weight: 600;
            min-width: 120px;
        }
        QTabBar::tab:selected {
            background: #1b1e23;
            color: #e5e7eb;
            border-bottom: 2px solid #3b82f6;
        }
        QTabBar::tab:hover:!selected {
            background: #1f2328;
            color: #c5cad3;
        }
        QTabBar::tab:first { border-top-left-radius: 8px; }
        QTabBar::tab:last  { border-top-right-radius: 8px; }
    """)

    step_hint = QLabel("")
    step_hint.setWordWrap(True)
    step_hint.setStyleSheet(
        "padding: 8px 10px; border-radius: 7px; font-size: 12px; font-weight: 700;"
    )
    right_lay.addWidget(step_hint)

    # -- TAB 1: Previews -------------------------------------------------------
    preview_page = QWidget()
    preview_page.setStyleSheet("background: transparent;")
    pv_lay = QVBoxLayout(preview_page)
    pv_lay.setContentsMargins(14, 14, 14, 14)
    pv_lay.setSpacing(10)

    pv_hint = QLabel("Click a preview to enlarge")
    pv_hint.setObjectName("dimLabel")
    pv_hint.setStyleSheet("font-size: 10px; color: #4b5563;")
    pv_lay.addWidget(pv_hint)

    preview_grid = QGridLayout()
    preview_grid.setSpacing(10)
    seg_lbl = ClickableImageLabel("Segmentation Overlay")
    diag_lbl = ClickableImageLabel("Diagnostic Overlay")
    count_lbl = ClickableImageLabel("Count Overlay")
    preview_grid.addWidget(seg_lbl, 0, 0)
    preview_grid.addWidget(diag_lbl, 0, 1)
    preview_grid.addWidget(count_lbl, 1, 0, 1, 2)
    pv_lay.addLayout(preview_grid, 1)

    tabs.addTab(preview_page, "  Previews ○  ")

    # -- TAB 2: Fine-Tune (embedded editor canvas) ----------------------------
    embedded_editor = EmbeddedFineTuneEditor()

    finetune_page = QWidget()
    finetune_page.setStyleSheet("background: transparent;")
    ft_tab_lay = QVBoxLayout(finetune_page)
    ft_tab_lay.setContentsMargins(4, 4, 4, 4)
    ft_tab_lay.setSpacing(0)
    ft_tab_lay.addWidget(embedded_editor, 1)

    tabs.addTab(finetune_page, "  Fine-Tune ○  ")

    # -- TAB 3: Classification (embedded classifier canvas) -------------------
    embedded_class_editor = EmbeddedClassifyEditor()

    classify_page = QWidget()
    classify_page.setStyleSheet("background: transparent;")
    cls_tab_lay = QVBoxLayout(classify_page)
    cls_tab_lay.setContentsMargins(4, 4, 4, 4)
    cls_tab_lay.setSpacing(0)
    cls_tab_lay.addWidget(embedded_class_editor, 1)

    tabs.addTab(classify_page, "  Classify ○  ")

    right_lay.addWidget(tabs, 1)

    # --- Tab ↔ Left panel sync ------------------------------------------------
    def _on_tab_changed(idx: int) -> None:
        left_stack.setCurrentIndex(idx)
    tabs.currentChanged.connect(_on_tab_changed)

    # --- Assemble body ---------------------------------------------------------
    body_lay.addWidget(left_stack)
    body_lay.addWidget(right_widget, 1)

    main_layout.addWidget(body, 1)

    # STATUS BAR
    sbar = QStatusBar()
    sbar.showMessage("Rock Segmentation Analyzer  ·  Powered by Cellpose & ImageGrains")
    win.setStatusBar(sbar)

    # Callbacks
    last_results: dict = {}
    worker_ref: dict = {"w": None}
    train_worker_ref: dict = {"w": None}
    suggest_worker_ref: dict = {"w": None}
    explain_worker_ref: dict = {"w": None}
    last_picked_grain_ref: dict = {"label_id": 0}
    shared_setup_worker_ref: dict = {"w": None}
    train_progress_dialog_ref: dict = {"d": None, "bar": None, "msg": None, "pct": None}
    class_session_ctx: dict = {}
    workflow_state: dict[str, bool] = {
        "analysis_done": False,
        "finetune_saved": False,
        "classification_saved": False,
    }

    def _refresh_step_dots() -> None:
        tab_bar = tabs.tabBar()
        for i in range(3):
            tab_bar.setTabTextColor(i, QColor("#9ca3af"))

        if not workflow_state["analysis_done"]:
            tabs.setTabText(0, "  Previews [Ready]  ")
            tabs.setTabText(1, "  Fine-Tune [Pending]  ")
            tabs.setTabText(2, "  Classify [Pending]  ")
            tab_bar.setTabTextColor(0, QColor("#93c5fd"))
            step_hint.setText("Next step: run Analyze Image from the left panel.")
            step_hint.setStyleSheet(
                "background: rgba(59, 130, 246, 0.12); color: #dbeafe; "
                "border: 1px solid #1e3a8a; padding: 8px 10px; border-radius: 7px; "
                "font-size: 12px; font-weight: 600;"
            )
        elif not workflow_state["finetune_saved"]:
            tabs.setTabText(0, "  Previews [Done]  ")
            tabs.setTabText(1, "  Fine-Tune [Ready]  ")
            tabs.setTabText(2, "  Classify [Pending]  ")
            tab_bar.setTabTextColor(0, QColor("#22c55e"))
            tab_bar.setTabTextColor(1, QColor("#60a5fa"))
            step_hint.setText("Next step: Fine-Tune, then use 'Next Step: Classify' (save is optional).")
            step_hint.setStyleSheet(
                "background: rgba(59, 130, 246, 0.12); color: #dbeafe; "
                "border: 1px solid #1e3a8a; padding: 8px 10px; border-radius: 7px; "
                "font-size: 12px; font-weight: 600;"
            )
        elif not workflow_state["classification_saved"]:
            tabs.setTabText(0, "  Previews [Done]  ")
            tabs.setTabText(1, "  Fine-Tune [Done]  ")
            tabs.setTabText(2, "  Classify [Ready]  ")
            tab_bar.setTabTextColor(0, QColor("#22c55e"))
            tab_bar.setTabTextColor(1, QColor("#22c55e"))
            tab_bar.setTabTextColor(2, QColor("#60a5fa"))
            step_hint.setText("Next step: open Classify and click Save Classifications.")
            step_hint.setStyleSheet(
                "background: rgba(59, 130, 246, 0.12); color: #dbeafe; "
                "border: 1px solid #1e3a8a; padding: 8px 10px; border-radius: 7px; "
                "font-size: 12px; font-weight: 600;"
            )
        else:
            tabs.setTabText(0, "  Previews [Done]  ")
            tabs.setTabText(1, "  Fine-Tune [Done]  ")
            tabs.setTabText(2, "  Classify [Done]  ")
            tab_bar.setTabTextColor(0, QColor("#22c55e"))
            tab_bar.setTabTextColor(1, QColor("#22c55e"))
            tab_bar.setTabTextColor(2, QColor("#22c55e"))
            step_hint.setText("Workflow complete: Analyze, Fine-Tune, and Classify are saved.")
            step_hint.setStyleSheet(
                "background: rgba(34, 197, 94, 0.14); color: #86efac; "
                "border: 1px solid #166534; padding: 8px 10px; border-radius: 7px; "
                "font-size: 12px; font-weight: 600;"
            )

    _refresh_step_dots()

    def _hot_reload() -> None:
        busy = (
            (worker_ref["w"] is not None and worker_ref["w"].isRunning())
            or (train_worker_ref["w"] is not None and train_worker_ref["w"].isRunning())
            or (suggest_worker_ref["w"] is not None and suggest_worker_ref["w"].isRunning())
            or (explain_worker_ref["w"] is not None and explain_worker_ref["w"].isRunning())
            or (shared_setup_worker_ref["w"] is not None and shared_setup_worker_ref["w"].isRunning())
        )
        if busy:
            QMessageBox.information(win, "Reload App", "Please wait for active tasks to finish before reloading.")
            return
        try:
            subprocess.Popen([sys.executable, *sys.argv], cwd=str(Path.cwd()))
            QApplication.instance().quit()
        except Exception as exc:
            QMessageBox.warning(win, "Reload App", f"Could not restart app: {exc}")

    hot_reload_btn.clicked.connect(_hot_reload)
    hot_reload_shortcut = QShortcut(QKeySequence("Ctrl+Shift+R"), win)
    hot_reload_shortcut.activated.connect(_hot_reload)

    def _open_output_folder():
        out = out_edit.text().strip()
        if out and Path(out).exists():
            subprocess.Popen(f'explorer "{Path(out)}"')

    def _open_minio_console_from_ui() -> None:
        url = _minio_console_url()
        if not url:
            QMessageBox.information(
                win,
                "MinIO Console",
                "MinIO console URL is not configured. Set MINIO_CONSOLE_URL or MinIO config first.",
            )
            return
        if not _open_minio_console(force=True):
            QMessageBox.warning(win, "MinIO Console", f"Could not open browser for:\n{url}")

    minio_console_btn.clicked.connect(_open_minio_console_from_ui)
    open_out_btn.clicked.connect(_open_output_folder)

    # -- preview click → full viewer --
    def _open_preview_popup(title: str, image_path: str) -> None:
        items: list[tuple[str, str]] = []
        for lbl in (seg_lbl, diag_lbl, count_lbl):
            p = getattr(lbl, "_path", "")
            t = getattr(lbl, "_title", "Preview")
            if p:
                items.append((str(t), str(p)))
        if not items:
            return
        start_idx = 0
        for i, (t, p) in enumerate(items):
            if p == str(image_path):
                start_idx = i
                break
        ImagePreviewDialog(items=items, start_index=start_idx, parent=win).exec()

    for lbl in (seg_lbl, diag_lbl, count_lbl):
        lbl.clicked.connect(_open_preview_popup)

    def _update_previews(results):
        seg_lbl.set_image_path(str(results.get("overlay_path", "")))
        diag_lbl.set_image_path(str(results.get("diagnostics_path", "")))
        count_lbl.set_image_path(str(results.get("numbered_overlay_path", "")))

    def _on_progress(pct, msg):
        if "running segmentation" in str(msg).lower():
            progress.setRange(0, 0)
        else:
            if progress.maximum() == 0:
                progress.setRange(0, 100)
            progress.setValue(max(0, min(100, int(pct))))
        status_lbl.setText(msg)
        sbar.showMessage(msg, 5000)

    def _start_class_suggestions() -> None:
        if not class_session_ctx:
            return
        if suggest_worker_ref["w"] is not None and suggest_worker_ref["w"].isRunning():
            return
        out_root = out_edit.text().strip()
        if not out_root:
            return
        sw = SuggestWorker(
            output_root=out_root,
            image_path=str(class_session_ctx["image_path"]),
            mask_path=str(class_session_ctx["mask_path"]),
            class_names=_class_names(),
            sample_out_dir=str(class_session_ctx["class_out_dir"]),
            use_gpu=bool(gpu_chk.isChecked()),
        )

        def _on_suggest_progress(pct: int, msg: str) -> None:
            cls_status.setText(msg)
            sbar.showMessage(msg, 3000)

        def _on_suggest_done(payload: dict) -> None:
            if not payload:
                cls_status.setText("No trained model yet. Train once, then suggestions will auto-appear.")
                return
            try:
                class_session_ctx["ai_payload"] = payload
                suggested = np.asarray(payload.get("grain_classes"))
                embedded_class_editor.load_session(
                    image_path=Path(class_session_ctx["image_path"]),
                    mask_path=Path(class_session_ctx["mask_path"]),
                    output_dir=Path(class_session_ctx["class_out_dir"]),
                    stem=str(class_session_ctx["stem"]),
                    class_names=_class_names(),
                    class_colors=_class_colors(),
                    suggested_classes=suggested,
                )
                avg_conf = float(payload.get("avg_confidence", 0.0))
                sug_n = int(payload.get("suggested_count", 0))
                total_n = int(payload.get("total_labels", 0))
                temp_main = float(payload.get("temperature_main", 1.0))
                subtype_suggestions = payload.get("crystal_subtype_suggestions", {}) or {}
                subtype_n = int(len(subtype_suggestions))
                cls_status.setText(
                    (
                        f"AI suggestions loaded: {sug_n}/{total_n} grains "
                        f"(avg confidence {avg_conf:.2f}, calibrated T={temp_main:.2f}, "
                        f"crystal subtype hints: {subtype_n})"
                    )
                )
            except Exception as exc:
                cls_status.setText(f"Could not apply AI suggestions: {exc}")

        def _on_suggest_failed(err_msg: str, _tb: str) -> None:
            cls_status.setText(f"AI suggestion failed: {err_msg}")

        sw.progress.connect(_on_suggest_progress)
        sw.finished_ok.connect(_on_suggest_done)
        sw.failed.connect(_on_suggest_failed)
        suggest_worker_ref["w"] = sw
        sw.start()

    def _on_success(results):
        progress.setRange(0, 100)
        progress.setValue(100)
        run_btn.setEnabled(True)
        workflow_state["analysis_done"] = True
        workflow_state["finetune_saved"] = False
        workflow_state["classification_saved"] = False
        _refresh_step_dots()
        ft_status.setText("Fine-tune ready — paint to add or remove rocks.")
        cls_status.setText("Classification available — save Fine-Tune first for corrected-mask workflow.")
        last_results.clear()
        last_results.update(results)
        raw_lbl.setText(str(results.get("raw_count", "—")))
        diag_count_lbl.setText(str(results.get("diagnostic_count", "—")))
        selected_lbl.setText(str(results.get("selected_count", "—")))
        fine_lbl.setText("—")
        _update_previews(results)
        try:
            basis = str(results.get("selected_count_basis", "raw"))
            mask_for_review = (
                Path(results["mask_path"]) if basis == "raw"
                else Path(results["diagnostic_mask_path"])
            )
            _load_class_catalog_from_disk()
            _refresh_class_combo(prefer_id=1)
            _rebuild_class_label_rows(active_id=1)
            ml_root = Path(out_edit.text().strip()).expanduser().resolve() / "ml_backend"
            class_out_dir = ml_root / "classification" / str(results["stem"])
            class_out_dir.mkdir(parents=True, exist_ok=True)
            embedded_editor.load_session(
                image_path=Path(results["working_image_path"]),
                mask_path=mask_for_review,
                output_dir=Path(results["finetune_dir"]),
                stem=str(results["stem"]),
                basis=basis,
            )
            class_session_ctx.clear()
            class_session_ctx.update(
                {
                    "image_path": Path(results["working_image_path"]),
                    "mask_path": Path(mask_for_review),  # replaced by corrected mask after fine-tune save
                    "class_out_dir": Path(class_out_dir),
                    "stem": str(results["stem"]),
                }
            )
        except Exception as exc:
            ft_status.setText(f"Could not load fine-tune session: {exc}")
            cls_status.setText(f"Could not load classify session: {exc}")
        note = ""
        if results.get("resized_for_speed"):
            oh, ow = results.get("original_size_hw", (None, None))
            note = f"  (resized from {ow}x{oh})"
        msg = f"Done — {results.get('selected_count', '?')} rocks detected{note}"
        status_lbl.setText(msg)
        sbar.showMessage(msg)

    def _on_failed(err_msg, tb):
        progress.setRange(0, 100)
        progress.setValue(0)
        run_btn.setEnabled(True)
        status_lbl.setText("Failed. Check error dialog.")
        error_log = Path(out_edit.text().strip() or ".") / "rock_visualizer_error.log"
        try:
            error_log.parent.mkdir(parents=True, exist_ok=True)
            error_log.write_text(tb, encoding="utf-8")
        except Exception:
            pass
        QMessageBox.critical(win, "Error", err_msg)

    def _run():
        if worker_ref["w"] is not None and worker_ref["w"].isRunning():
            return
        img = image_edit.text().strip()
        out = out_edit.text().strip()
        if not img:
            QMessageBox.warning(win, "Input", "Please select an image.")
            return
        if not out:
            QMessageBox.warning(win, "Input", "Please select an output directory.")
            return
        try:
            diameter = None if not diameter_edit.text().strip() else float(diameter_edit.text())
            grid_res = None if not grid_resample_edit.text().strip() else int(grid_resample_edit.text())
            max_dim = None if not max_dim_edit.text().strip() else int(max_dim_edit.text())
            msz = int(min_size_edit.text().strip())
            ef = float(edge_filter_edit.text().strip())
            mg = float(min_grain_edit.text().strip())
            cb = basis_combo.currentText().strip().lower() or "raw"
        except Exception as exc:
            QMessageBox.warning(win, "Parameters", f"Invalid value: {exc}")
            return
        run_btn.setEnabled(False)
        progress.setRange(0, 100)
        progress.setValue(1)
        status_lbl.setText("Processing…")
        workflow_state["analysis_done"] = False
        workflow_state["finetune_saved"] = False
        workflow_state["classification_saved"] = False
        _refresh_step_dots()
        class_session_ctx.clear()
        w = SegWorker(img, out, model_edit.text().strip() or None,
                      bool(gpu_chk.isChecked()), diameter, msz, ef, mg,
                      grid_res, max_dim, cb)
        w.progress.connect(_on_progress)
        w.finished_ok.connect(_on_success)
        w.failed.connect(_on_failed)
        worker_ref["w"] = w
        w.start()

    def _on_editor_status(msg: str):
        status_lbl.setText(msg)
        ft_status.setText(msg)
        sbar.showMessage(msg, 5000)

    def _on_editor_saved(payload: dict):
        cc = payload.get("corrected_count")
        if cc is not None:
            fine_lbl.setText(str(cc))
        corrected_overlay = payload.get("corrected_overlay")
        corrected_numbered = payload.get("corrected_numbered_overlay")
        if corrected_overlay:
            seg_lbl.set_image_path(str(corrected_overlay))
        if corrected_numbered:
            count_lbl.set_image_path(str(corrected_numbered))
        _on_editor_status(f"Fine-tune saved — corrected count: {payload.get('corrected_count')}")
        try:
            corrected_mask = payload.get("corrected_mask")
            corrected_image = payload.get("image")
            stem = str(class_session_ctx.get("stem") or last_results.get("stem") or "")
            class_out_dir = Path(
                class_session_ctx.get("class_out_dir")
                or (Path(out_edit.text().strip() or ".").expanduser().resolve() / "ml_backend" / "classification" / stem)
            )
            class_out_dir.mkdir(parents=True, exist_ok=True)
            if not corrected_mask or not corrected_image or not stem:
                raise ValueError("Missing corrected fine-tune outputs.")
            embedded_class_editor.load_session(
                image_path=Path(str(corrected_image)),
                mask_path=Path(str(corrected_mask)),
                output_dir=class_out_dir,
                stem=stem,
                class_names=_class_names(),
                class_colors=_class_colors(),
            )
            class_session_ctx.clear()
            class_session_ctx.update(
                {
                    "image_path": Path(str(corrected_image)),
                    "mask_path": Path(str(corrected_mask)),
                    "class_out_dir": class_out_dir,
                    "stem": stem,
                }
            )
            workflow_state["finetune_saved"] = True
            workflow_state["classification_saved"] = False
            _refresh_step_dots()
            cls_status.setText("Classification ready — loaded fine-tuned mask.")
            _start_class_suggestions()
        except Exception as exc:
            cls_status.setText(f"Could not load classify session from fine-tune output: {exc}")

    def _on_editor_applied(payload: dict):
        cc = payload.get("corrected_count")
        if cc is not None:
            fine_lbl.setText(str(cc))
        corrected_overlay = payload.get("corrected_overlay")
        corrected_numbered = payload.get("corrected_numbered_overlay")
        if corrected_overlay:
            seg_lbl.set_image_path(str(corrected_overlay))
        if corrected_numbered:
            count_lbl.set_image_path(str(corrected_numbered))
        workflow_state["finetune_saved"] = False
        workflow_state["classification_saved"] = False
        _refresh_step_dots()
        ft_status.setText("Preview applied. Review overlays, then click Save Fine-Tune to continue.")
        cls_status.setText("Waiting for Fine-Tune save.")
        status_lbl.setText(f"Fine-tune preview applied — corrected count: {payload.get('corrected_count')}")
        sbar.showMessage(status_lbl.text(), 5000)

    def _load_classify_from_current_finetune(*, silent: bool = False) -> bool:
        """
        Build classification input from the current Fine-Tune editor state.
        This does not require a Fine-Tune save; it writes a working mask only.
        """
        try:
            if any(
                x is None
                for x in [
                    embedded_editor.image_path,
                    embedded_editor.output_dir,
                    embedded_editor.stem,
                ]
            ):
                if not silent:
                    QMessageBox.warning(win, "Next Step", "Run Analyze first, then open Fine-Tune.")
                return False

            computed = embedded_editor._compute_corrections()
            if computed is None:
                return False
            corrected, _, _, _ = computed

            image_path = Path(str(embedded_editor.image_path))
            stem = str(embedded_editor.stem)
            out_root = Path(out_edit.text().strip() or ".").expanduser().resolve()
            class_out_dir = Path(
                class_session_ctx.get("class_out_dir")
                or (out_root / "ml_backend" / "classification" / stem)
            )
            class_out_dir.mkdir(parents=True, exist_ok=True)

            # Working mask used to bootstrap classification without forcing save.
            classify_working_mask = class_out_dir / f"{stem}_classify_working_labels.tif"
            io.imsave(str(classify_working_mask), corrected.astype(np.uint16))

            _load_class_catalog_from_disk()
            _refresh_class_combo(prefer_id=1)
            _rebuild_class_label_rows(active_id=1)

            embedded_class_editor.load_session(
                image_path=image_path,
                mask_path=classify_working_mask,
                output_dir=class_out_dir,
                stem=stem,
                class_names=_class_names(),
                class_colors=_class_colors(),
            )
            class_session_ctx.clear()
            class_session_ctx.update(
                {
                    "image_path": image_path,
                    "mask_path": classify_working_mask,
                    "class_out_dir": class_out_dir,
                    "stem": stem,
                }
            )
            workflow_state["analysis_done"] = True
            workflow_state["classification_saved"] = False
            _refresh_step_dots()
            cls_status.setText("Classification ready from current fine-tune state (save optional).")
            return True
        except Exception as exc:
            cls_status.setText(f"Could not open classify from current fine-tune state: {exc}")
            return False

    def _goto_finetune_step() -> None:
        if not workflow_state["analysis_done"]:
            QMessageBox.information(win, "Next Step", "Run Analyze first.")
            return
        tabs.setCurrentIndex(1)
        ft_status.setText("Fine-tune step ready.")

    def _goto_classify_step_from_finetune() -> None:
        if not workflow_state["analysis_done"]:
            QMessageBox.information(win, "Next Step", "Run Analyze first.")
            return
        if _load_classify_from_current_finetune():
            tabs.setCurrentIndex(2)
            status_lbl.setText("Moved to Classify. You can continue without saving Fine-Tune.")
            sbar.showMessage(status_lbl.text(), 5000)
            _start_class_suggestions()

    def _on_class_status(msg: str):
        status_lbl.setText(msg)
        cls_status.setText(msg)
        sbar.showMessage(msg, 5000)

    def _on_class_saved(payload: dict):
        overlay = payload.get("classification_overlay")
        if overlay:
            diag_lbl.set_image_path(str(overlay))
        labeled = payload.get("labeled_grains", 0)
        total = payload.get("total_grains", 0)
        workflow_state["classification_saved"] = True
        _refresh_step_dots()
        _on_class_status(f"Classification saved — labeled grains: {labeled}/{total}")

    def _on_train_progress(pct: int, msg: str):
        cls_status.setText(msg)
        if 0 < pct <= 100:
            cls_train_bar.setValue(pct)
        dlg = train_progress_dialog_ref.get("d")
        if dlg is not None:
            bar = train_progress_dialog_ref.get("bar")
            lbl = train_progress_dialog_ref.get("msg")
            pct_lbl = train_progress_dialog_ref.get("pct")
            if bar is not None and 0 <= int(pct) <= 100:
                bar.setValue(int(pct))
            if lbl is not None:
                lbl.setText(str(msg))
            if pct_lbl is not None and 0 <= int(pct) <= 100:
                pct_lbl.setText(f"{int(pct)}%")
        status_lbl.setText(msg)
        sbar.showMessage(msg, 5000)

    def _on_train_done(payload: dict):
        cls_train_btn.setEnabled(True)
        cls_train_bar.setValue(100)
        dlg = train_progress_dialog_ref.get("d")
        if dlg is not None:
            dlg.close()
            dlg.deleteLater()
            train_progress_dialog_ref.update({"d": None, "bar": None, "msg": None, "pct": None})
        run_dir = payload.get("run_dir")
        metrics = payload.get("metrics", {})
        training_source = str(payload.get("training_source", "saved_classifications"))
        best = float(metrics.get("best_val_macro_f1", metrics.get("best_val_acc", 0.0)))
        calib = metrics.get("calibration", {}) if isinstance(metrics.get("calibration", {}), dict) else {}
        ece_after = float(calib.get("ece_after", 0.0))
        temp_main = float(metrics.get("temperature_main", 1.0))
        minio_msg = _minio_sync_status_message()
        if training_source in {"external_labeled_images", "volcash_metadata_csv"}:
            ext_classes = [
                str(x).strip().lower()
                for x in payload.get("dataset_summary", {}).get("classes", [])
                if str(x).strip()
            ]
            if ext_classes:
                class_catalog.clear()
                class_catalog.append({"name": "unlabeled", "color": (0, 0, 0)})
                for i, nm in enumerate(ext_classes, start=1):
                    class_catalog.append({"name": nm, "color": _next_class_color(i)})
                _save_class_catalog_to_disk()
                _refresh_class_combo(prefer_id=1)
                _rebuild_class_label_rows(active_id=1)
        cls_status.setText(
            f"Training complete — best val macro-F1: {best:.3f}, calibrated ECE: {ece_after:.3f}, T={temp_main:.2f}"
        )
        sbar.showMessage("Training complete.", 6000)
        # Immediately refresh suggestions on the currently loaded image.
        _start_class_suggestions()
        QMessageBox.information(
            win,
            "Training complete",
            (
                "Model trained successfully.\n\n"
                f"Best val macro-F1: {best:.3f}\n"
                f"Calibrated ECE: {ece_after:.3f}\n"
                f"Temperature: {temp_main:.2f}\n"
                f"Run folder:\n{run_dir}\n\n{minio_msg}"
            ),
        )

    def _on_train_failed(err_msg: str, tb: str):
        cls_train_btn.setEnabled(True)
        cls_train_bar.setValue(0)
        dlg = train_progress_dialog_ref.get("d")
        if dlg is not None:
            dlg.close()
            dlg.deleteLater()
            train_progress_dialog_ref.update({"d": None, "bar": None, "msg": None, "pct": None})
        cls_status.setText(f"Training failed: {err_msg}")
        train_log = Path(out_edit.text().strip() or ".") / "ml_backend" / "training_error.log"
        try:
            train_log.parent.mkdir(parents=True, exist_ok=True)
            train_log.write_text(tb, encoding="utf-8")
        except Exception:
            pass
        QMessageBox.critical(win, "Training failed", err_msg)

    def _train_model_from_saved_labels():
        if train_worker_ref["w"] is not None and train_worker_ref["w"].isRunning():
            return
        out = out_edit.text().strip()
        if not out:
            QMessageBox.warning(win, "Output folder", "Please set an output directory first.")
            return
        try:
            epochs = int(cls_epochs_edit.text().strip() or "8")
        except Exception:
            QMessageBox.warning(win, "Training", "Epochs must be an integer.")
            return
        if epochs < 1 or epochs > 200:
            QMessageBox.warning(win, "Training", "Epochs must be between 1 and 200.")
            return
        cls_train_btn.setEnabled(False)
        cls_train_bar.setValue(0)
        cls_status.setText("Starting training backend...")
        tw = TrainWorker(out, epochs=epochs, use_gpu=bool(gpu_chk.isChecked()))
        tw.progress.connect(_on_train_progress)
        tw.finished_ok.connect(_on_train_done)
        tw.failed.connect(_on_train_failed)
        train_worker_ref["w"] = tw
        tw.start()

    def _open_ml_folder():
        out = out_edit.text().strip()
        if not out:
            return
        ml_root = Path(out).expanduser().resolve() / "ml_backend"
        ml_root.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(f'explorer "{ml_root}"')

    def _apply_catalog_from_saved_payload(payload: dict) -> None:
        """Load class names/colors from saved classification payload when available."""
        names = payload.get("class_names", [])
        colors = payload.get("class_colors_rgb", [])
        if not isinstance(names, list) or not isinstance(colors, list):
            return
        cleaned: list[dict[str, object]] = []
        for i, raw_name in enumerate(names):
            nm = str(raw_name).strip().lower()
            if not nm:
                continue
            clr = colors[i] if i < len(colors) else [128, 128, 128]
            if isinstance(clr, (list, tuple)) and len(clr) >= 3:
                rgb = (int(clr[0]), int(clr[1]), int(clr[2]))
            else:
                rgb = _next_class_color(len(cleaned) + 1)
            cleaned.append({"name": nm, "color": rgb})
        if cleaned and str(cleaned[0].get("name", "")).strip().lower() != "unlabeled":
            cleaned.insert(0, {"name": "unlabeled", "color": (0, 0, 0)})
        if len(cleaned) >= 2:
            class_catalog.clear()
            class_catalog.extend(cleaned)

    def _infer_output_root_from_ml_path(path: Path) -> Path | None:
        p = Path(path).expanduser().resolve()
        for cand in [p, *p.parents]:
            if cand.name.lower() == "ml_backend":
                return cand.parent
        return None

    def _match_saved_json_for_image(image_path: Path, classification_root: Path) -> Path | None:
        image_path = Path(image_path).expanduser().resolve()
        if not classification_root.exists():
            return None

        def _norm_path_text(p: Path) -> str:
            return str(p).replace("/", "\\").lower()

        def _canon_stem(stem: str) -> str:
            s = str(stem).strip().lower()
            for suf in ("_working", "_work", "_tmp", "_image", "_img"):
                while s.endswith(suf):
                    s = s[: -len(suf)]
            return s.strip("_- ")

        image_stem = image_path.stem.lower()
        image_name = image_path.name.lower()
        image_stem_canon = _canon_stem(image_stem)
        image_text = _norm_path_text(image_path)

        direct = classification_root / image_path.stem / f"{image_path.stem}_classifications.json"
        if direct.exists():
            return direct

        best: Path | None = None
        best_score = -1
        for js in sorted(classification_root.rglob("*_classifications.json")):
            score = 0
            session_stem = js.stem.replace("_classifications", "").strip().lower()
            session_stem_canon = _canon_stem(session_stem)
            if session_stem == image_stem:
                return js
            if session_stem_canon and session_stem_canon == image_stem_canon:
                score = max(score, 90)
            if image_stem and (image_stem in session_stem or session_stem in image_stem):
                score = max(score, 80)
            if js.parent.name.strip().lower() == image_stem:
                score = max(score, 85)

            try:
                payload = json.loads(js.read_text(encoding="utf-8"))
                raw_img = str(payload.get("image", "")).strip()
                if raw_img:
                    candidate = Path(raw_img).expanduser()
                    if not candidate.is_absolute():
                        candidate = (js.parent / candidate).resolve()
                    else:
                        candidate = candidate.resolve()
                    cand_text = _norm_path_text(candidate)
                    if cand_text == image_text:
                        return js
                    if candidate.name.lower() == image_name:
                        score = max(score, 75)
                    if _canon_stem(candidate.stem) == image_stem_canon:
                        score = max(score, 70)
            except Exception:
                pass

            if score > best_score:
                best_score = score
                best = js
        return best if best_score >= 70 else None

    def _infer_output_root_from_finetune_path(path: Path) -> Path | None:
        p = Path(path).expanduser().resolve()
        for cand in [p, *p.parents]:
            if cand.name.lower() in {"04_finetune", "finetune", "fine-tune"}:
                return cand.parent
        return None

    def _open_saved_finetune_session() -> None:
        start_out = Path(out_edit.text().strip() or ".").expanduser().resolve()
        # Default to the canonical finetune folder under the output root.
        finetune_root = start_out / "04_finetune"
        start_dir = finetune_root if finetune_root.exists() else start_out

        selected, _ = QFileDialog.getOpenFileName(
            win,
            "Open Saved Fine-Tune Session",
            str(start_dir),
            (
                "Fine-Tune Sessions (*.json *.tif *.tiff *.png *.jpg *.jpeg);;"
                "Fine-Tune JSON (*_finetuned_counts.json);;"
                "All (*)"
            ),
        )

        session_json: Path | None = None
        if not selected:
            picked_dir = QFileDialog.getExistingDirectory(
                win,
                "Open Saved Fine-Tune Session Folder",
                str(start_dir),
            )
            if not picked_dir:
                return
            chosen_dir = Path(picked_dir).expanduser().resolve()
            direct = sorted(chosen_dir.glob("*_finetuned_counts.json"))
            if direct:
                session_json = direct[0]
            else:
                candidates = sorted(chosen_dir.rglob("*_finetuned_counts.json"))
                if not candidates:
                    QMessageBox.warning(
                        win,
                        "Open Fine-Tune Session",
                        "No *_finetuned_counts.json files were found in that folder.",
                    )
                    return
                session_json = max(candidates, key=lambda p: p.stat().st_mtime)
        else:
            chosen = Path(selected).expanduser().resolve()
            if chosen.suffix.lower() == ".json":
                session_json = chosen
            else:
                # If the user picked an image/mask/overlay, try to locate the matching counts json nearby.
                for parent in [chosen.parent, *chosen.parents]:
                    hits = sorted(parent.glob("*_finetuned_counts.json"))
                    if hits:
                        session_json = max(hits, key=lambda p: p.stat().st_mtime)
                        break
                if session_json is None:
                    QMessageBox.warning(
                        win,
                        "Open Fine-Tune Session",
                        "Could not find a *_finetuned_counts.json near that file.\n"
                        "Tip: open the *_finetuned_counts.json directly (usually under 04_finetune).",
                    )
                    return

        try:
            payload = json.loads(session_json.read_text(encoding="utf-8"))
            raw_image = str(payload.get("image", "")).strip()
            raw_input_mask = str(payload.get("input_mask", "")).strip()
            raw_corrected_mask = str(payload.get("corrected_mask", "")).strip()
            basis = str(payload.get("basis", "raw")).strip().lower() or "raw"
            if not raw_image or not (raw_corrected_mask or raw_input_mask):
                raise ValueError("Saved fine-tune JSON is missing image or mask paths.")

            image_path = Path(raw_image).expanduser()
            if not image_path.is_absolute():
                image_path = (session_json.parent / image_path).resolve()
            else:
                image_path = image_path.resolve()

            # Prefer reopening from corrected mask so you can continue from the saved state.
            mask_path = Path(raw_corrected_mask or raw_input_mask).expanduser()
            if not mask_path.is_absolute():
                mask_path = (session_json.parent / mask_path).resolve()
            else:
                mask_path = mask_path.resolve()

            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Mask not found: {mask_path}")

            output_root = _infer_output_root_from_finetune_path(session_json) or start_out
            out_edit.setText(str(output_root))

            stem = session_json.stem.replace("_finetuned_counts", "")
            finetune_out_dir = session_json.parent
            embedded_editor.load_session(
                image_path=image_path,
                mask_path=mask_path,
                output_dir=finetune_out_dir,
                stem=stem,
                basis=basis,
            )

            # Update previews + state so user can resume from Fine-Tune and proceed to Classify.
            cc = payload.get("corrected_count")
            if cc is not None:
                fine_lbl.setText(str(cc))
            corrected_overlay = payload.get("corrected_overlay")
            corrected_numbered = payload.get("corrected_numbered_overlay")
            if corrected_overlay:
                seg_lbl.set_image_path(str(corrected_overlay))
            if corrected_numbered:
                count_lbl.set_image_path(str(corrected_numbered))

            ml_root = Path(out_edit.text().strip() or ".").expanduser().resolve() / "ml_backend"
            class_out_dir = ml_root / "classification" / stem
            class_out_dir.mkdir(parents=True, exist_ok=True)
            class_session_ctx.clear()
            class_session_ctx.update(
                {
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "class_out_dir": class_out_dir,
                    "stem": stem,
                }
            )

            workflow_state["analysis_done"] = True
            workflow_state["finetune_saved"] = True
            workflow_state["classification_saved"] = False
            _refresh_step_dots()
            tabs.setCurrentIndex(1)
            image_edit.setText(str(image_path))
            status_lbl.setText(f"Loaded saved fine-tune session: {stem}")
            ft_status.setText("Saved fine-tune loaded. Continue editing or re-save to proceed to Classify.")
            cls_status.setText("Fine-tune loaded. Save again to refresh classification inputs if needed.")
            sbar.showMessage(status_lbl.text(), 6000)
        except Exception as exc:
            QMessageBox.critical(win, "Open Fine-Tune Session", f"Could not open saved fine-tune session:\n{exc}")

    def _open_saved_classify_session() -> None:
        start_out = Path(out_edit.text().strip() or ".").expanduser().resolve()
        class_root = start_out / "ml_backend" / "classification"
        start_dir = class_root if class_root.exists() else start_out
        selected, _ = QFileDialog.getOpenFileName(
            win,
            "Open Saved Classification Session",
            str(start_dir),
            (
                "Saved Sessions and Images (*.json *.jpg *.jpeg *.png *.tif *.tiff);;"
                "Classification JSON (*_classifications.json);;Images (*.jpg *.jpeg *.png *.tif *.tiff);;All (*)"
            ),
        )
        if not selected:
            # Many runs store sessions under per-sample subfolders. If the user
            # opens the classification root, it can look empty in a file-only picker.
            picked_dir = QFileDialog.getExistingDirectory(
                win,
                "Open Saved Classification Session Folder",
                str(start_dir),
            )
            if not picked_dir:
                return
            chosen_dir = Path(picked_dir).expanduser().resolve()
            direct = sorted(chosen_dir.glob("*_classifications.json"))
            if direct:
                session_json = direct[0]
            else:
                candidates = sorted(chosen_dir.rglob("*_classifications.json"))
                if not candidates:
                    QMessageBox.warning(
                        win,
                        "Open Saved Session",
                        "No *_classifications.json files were found in that folder.",
                    )
                    return
                session_json = max(candidates, key=lambda p: p.stat().st_mtime)
        else:
            chosen = Path(selected).expanduser().resolve()
            if chosen.suffix.lower() == ".json":
                session_json = chosen
            else:
                search_roots: list[Path] = []
                for rt in [
                    class_root,
                    REPO_ROOT / "rock_outputs" / "ml_backend" / "classification",
                ]:
                    resolved = Path(rt).expanduser().resolve()
                    if resolved not in search_roots:
                        search_roots.append(resolved)
                for parent in [chosen.parent, *chosen.parents]:
                    if parent.name.lower() == "rock_outputs":
                        cand = (parent / "ml_backend" / "classification").resolve()
                        if cand not in search_roots:
                            search_roots.append(cand)

                session_json = None
                for root in search_roots:
                    session_json = _match_saved_json_for_image(chosen, root)
                    if session_json is not None:
                        break
                if session_json is None:
                    QMessageBox.warning(
                        win,
                        "Open Saved Session",
                        "No matching *_classifications.json was found for that image.\n"
                        "Tip: you can open the JSON directly from ml_backend/classification.",
                    )
                    return
        try:
            payload = json.loads(session_json.read_text(encoding="utf-8"))
            raw_image = str(payload.get("image", "")).strip()
            raw_mask = str(payload.get("input_mask", "")).strip()
            if not raw_image or not raw_mask:
                raise ValueError("Saved JSON is missing image or input_mask.")
            image_path = Path(raw_image).expanduser()
            mask_path = Path(raw_mask).expanduser()
            if not image_path.is_absolute():
                image_path = (session_json.parent / image_path).resolve()
            else:
                image_path = image_path.resolve()
            if not mask_path.is_absolute():
                mask_path = (session_json.parent / mask_path).resolve()
            else:
                mask_path = mask_path.resolve()
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Mask not found: {mask_path}")
            output_root = _infer_output_root_from_ml_path(session_json) or start_out
            out_edit.setText(str(output_root))
            _load_class_catalog_from_disk()
            _apply_catalog_from_saved_payload(payload)
            _refresh_class_combo(prefer_id=1)
            _rebuild_class_label_rows(active_id=1)

            stem = session_json.stem.replace("_classifications", "")
            class_out_dir = session_json.parent
            embedded_class_editor.load_session(
                image_path=image_path,
                mask_path=mask_path,
                output_dir=class_out_dir,
                stem=stem,
                class_names=_class_names(),
                class_colors=_class_colors(),
            )
            class_session_ctx.clear()
            class_session_ctx.update(
                {
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "class_out_dir": class_out_dir,
                    "stem": stem,
                }
            )
            workflow_state["analysis_done"] = True
            workflow_state["finetune_saved"] = True
            workflow_state["classification_saved"] = False
            _refresh_step_dots()
            tabs.setCurrentIndex(2)
            image_edit.setText(str(image_path))
            status_lbl.setText(f"Loaded saved classification session: {stem}")
            cls_status.setText("Saved classification loaded. Continue labeling or train from saved data.")
            sbar.showMessage(status_lbl.text(), 6000)
        except Exception as exc:
            QMessageBox.critical(win, "Open Saved Session", f"Could not open saved session:\n{exc}")

    def _train_from_selected_saved_data() -> None:
        start_out = Path(out_edit.text().strip() or ".").expanduser().resolve()
        selected = QFileDialog.getExistingDirectory(
            win,
            "Select Output Folder (contains ml_backend)",
            str(start_out),
        )
        if not selected:
            return
        out_edit.setText(str(Path(selected).expanduser().resolve()))
        _train_model_from_saved_labels()

    def _shared_dataset_registry_path(out_root: Path) -> Path:
        return Path(out_root).expanduser().resolve() / "ml_backend" / "shared_dataset_registry.json"

    def _active_shared_dataset_path(out_root: Path) -> Path | None:
        env_path = os.getenv("ROCK_SHARED_DATASET_PATH", "").strip()
        if env_path:
            p = Path(env_path).expanduser().resolve()
            if p.exists() and p.is_dir():
                return p
        reg_path = _shared_dataset_registry_path(out_root)
        if not reg_path.exists():
            return None
        try:
            payload = json.loads(reg_path.read_text(encoding="utf-8"))
            p = Path(str(payload.get("active_dataset_path", ""))).expanduser().resolve()
            if p.exists() and p.is_dir():
                return p
        except Exception:
            return None
        return None

    def _show_train_progress_dialog(title: str) -> None:
        existing = train_progress_dialog_ref.get("d")
        if existing is not None:
            existing.close()
            existing.deleteLater()
        dlg = QDialog(win)
        dlg.setWindowTitle(title)
        dlg.setModal(False)
        dlg.setMinimumWidth(460)
        dlg.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, True)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(8)
        msg_lbl = QLabel("Starting training...")
        msg_lbl.setWordWrap(True)
        msg_lbl.setStyleSheet("color: #c5cad3; font-size: 12px;")
        pct_lbl = QLabel("0%")
        pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        pct_lbl.setStyleSheet("color: #93c5fd; font-size: 12px; font-weight: 700;")
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        lay.addWidget(msg_lbl)
        lay.addWidget(bar)
        lay.addWidget(pct_lbl)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        stop_btn = QPushButton("Stop Training")
        stop_btn.setObjectName("danger")
        close_btn = QPushButton("Hide")
        close_btn.setObjectName("ghost")
        btn_row.addWidget(close_btn)
        btn_row.addWidget(stop_btn)
        lay.addLayout(btn_row)

        def _hide_dialog() -> None:
            dlg.hide()

        def _stop_training() -> None:
            tw = train_worker_ref.get("w")
            if tw is None or not tw.isRunning():
                dlg.close()
                return
            ans = QMessageBox.question(
                dlg,
                "Stop Training",
                "Stop current training job?\n\nPartial run artifacts may remain on disk.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            try:
                tw.requestInterruption()
            except Exception:
                pass
            # Safety stop for long-running compute when interruption isn't polled.
            tw.terminate()
            tw.wait(2000)
            cls_train_btn.setEnabled(True)
            cls_train_bar.setValue(0)
            cls_status.setText("Training stopped by user.")
            status_lbl.setText("Training stopped by user.")
            sbar.showMessage("Training stopped by user.", 5000)
            dlg.close()

        close_btn.clicked.connect(_hide_dialog)
        stop_btn.clicked.connect(_stop_training)
        train_progress_dialog_ref.update({"d": dlg, "bar": bar, "msg": msg_lbl, "pct": pct_lbl})
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _run_external_training(
        images_root: Path,
        out_root: Path,
        *,
        show_progress_popup: bool = False,
        progress_title: str = "Training Progress",
        require_metadata_csv: bool = False,
    ) -> None:
        if train_worker_ref["w"] is not None and train_worker_ref["w"].isRunning():
            return
        out_edit.setText(str(out_root))
        try:
            epochs = int(cls_epochs_edit.text().strip() or "8")
        except Exception:
            QMessageBox.warning(win, "Training", "Epochs must be an integer.")
            return
        if epochs < 1 or epochs > 200:
            QMessageBox.warning(win, "Training", "Epochs must be between 1 and 200.")
            return
        cls_train_btn.setEnabled(False)
        cls_train_bar.setValue(0)
        cls_status.setText("Starting external dataset training...")
        if show_progress_popup:
            _show_train_progress_dialog(progress_title)
        tw = ExternalDatasetTrainWorker(
            output_root=str(out_root),
            images_root=str(images_root),
            epochs=epochs,
            use_gpu=bool(gpu_chk.isChecked()),
        )
        tw._kw["require_metadata_csv"] = bool(require_metadata_csv)
        tw.progress.connect(_on_train_progress)
        tw.finished_ok.connect(_on_train_done)
        tw.failed.connect(_on_train_failed)
        train_worker_ref["w"] = tw
        tw.start()

    def _train_from_external_dataset_folder() -> None:
        start_ds = Path(out_edit.text().strip() or ".").expanduser().resolve()
        if not start_ds.exists():
            start_ds = Path.home()
        ds_selected = QFileDialog.getExistingDirectory(
            win,
            "Select External Dataset Folder (all images will be used)",
            str(start_ds),
        )
        if not ds_selected:
            return
        out_selected = QFileDialog.getExistingDirectory(
            win,
            "Select App Output Folder (contains ml_backend)",
            str(Path(out_edit.text().strip() or ".").expanduser().resolve()),
        )
        if not out_selected:
            return
        _run_external_training(
            images_root=Path(ds_selected).expanduser().resolve(),
            out_root=Path(out_selected).expanduser().resolve(),
        )

    def _setup_shared_dataset_for_team() -> None:
        if shared_setup_worker_ref["w"] is not None and shared_setup_worker_ref["w"].isRunning():
            return
        out_root = Path(out_edit.text().strip() or ".").expanduser().resolve()
        mode_box = QMessageBox(win)
        mode_box.setWindowTitle("Setup Shared Dataset")
        mode_box.setIcon(QMessageBox.Icon.Question)
        mode_box.setText("Choose how to set up the shared VolcAshDB dataset for this app instance.")
        b_download = mode_box.addButton("Download from Figshare", QMessageBox.ButtonRole.AcceptRole)
        b_local = mode_box.addButton("Use Local Folder", QMessageBox.ButtonRole.ActionRole)
        mode_box.addButton(QMessageBox.StandardButton.Cancel)
        mode_box.exec()
        clicked = mode_box.clickedButton()
        if clicked == b_download:
            url, ok = QInputDialog.getText(
                win,
                "Dataset URL",
                "Direct dataset archive URL:",
                text=_DEFAULT_VOLCASH_FIGSHARE_URL,
            )
            if not ok:
                return
            source_kind = "download"
            source_value = str(url).strip() or _DEFAULT_VOLCASH_FIGSHARE_URL
        elif clicked == b_local:
            start_ds = Path(out_root) if out_root.exists() else Path.home()
            local_dir = QFileDialog.getExistingDirectory(
                win,
                "Select Shared Dataset Folder",
                str(start_ds),
            )
            if not local_dir:
                return
            source_kind = "local"
            source_value = str(Path(local_dir).expanduser().resolve())
        else:
            return

        cls_status.setText("Setting up shared dataset...")
        cls_train_bar.setValue(1)
        sw = SharedDatasetSetupWorker(
            output_root=str(out_root),
            source_kind=source_kind,
            source_value=source_value,
        )

        def _on_shared_setup_progress(pct: int, msg: str) -> None:
            if 0 <= int(pct) <= 100:
                cls_train_bar.setValue(int(pct))
            cls_status.setText(msg)
            sbar.showMessage(msg, 4000)

        def _on_shared_setup_done(payload: dict) -> None:
            ds_path = str(payload.get("dataset_path", ""))
            cls_train_bar.setValue(100)
            cls_status.setText(f"Shared dataset ready: {ds_path}")
            sbar.showMessage("Shared dataset setup complete.", 6000)
            QMessageBox.information(
                win,
                "Shared Dataset Ready",
                f"Shared dataset path:\n{ds_path}\n\nOther users can point to the same path or copy shared_dataset_registry.json.",
            )

        def _on_shared_setup_failed(err_msg: str, _tb: str) -> None:
            cls_train_bar.setValue(0)
            cls_status.setText(f"Shared dataset setup failed: {err_msg}")
            QMessageBox.critical(win, "Shared Dataset Setup Failed", err_msg)

        sw.progress.connect(_on_shared_setup_progress)
        sw.finished_ok.connect(_on_shared_setup_done)
        sw.failed.connect(_on_shared_setup_failed)
        shared_setup_worker_ref["w"] = sw
        sw.start()

    def _train_from_shared_dataset() -> None:
        out_root = Path(out_edit.text().strip() or ".").expanduser().resolve()
        shared_path = _active_shared_dataset_path(out_root)
        if shared_path is None:
            QMessageBox.warning(
                win,
                "Shared Dataset",
                "Shared dataset is not configured yet. Use 'Setup Shared Dataset for Team...' first.",
            )
            return
        _run_external_training(
            images_root=shared_path,
            out_root=out_root,
            show_progress_popup=True,
            progress_title="Train From Shared Dataset",
            require_metadata_csv=True,
        )

    def _open_shared_dataset_folder() -> None:
        out_root = Path(out_edit.text().strip() or ".").expanduser().resolve()
        shared_path = _active_shared_dataset_path(out_root)
        if shared_path is None:
            QMessageBox.warning(
                win,
                "Shared Dataset",
                "Shared dataset is not configured yet. Use 'Setup Shared Dataset for Team...' first.",
            )
            return
        subprocess.Popen(f'explorer "{shared_path}"')

    run_btn.clicked.connect(_run)
    an_next_btn.clicked.connect(_goto_finetune_step)
    ft_next_btn.clicked.connect(_goto_classify_step_from_finetune)
    embedded_editor.status.connect(_on_editor_status)
    embedded_editor.applied.connect(_on_editor_applied)
    embedded_editor.saved.connect(_on_editor_saved)
    embedded_class_editor.status.connect(_on_class_status)
    embedded_class_editor.saved.connect(_on_class_saved)

    def _on_grain_picked(label_id: int) -> None:
        last_picked_grain_ref["label_id"] = int(label_id)

    embedded_class_editor.grain_picked.connect(_on_grain_picked)

    def _start_explain() -> None:
        if not class_session_ctx:
            cls_status.setText("No classification session. Run analysis and load Classify first.")
            return
        label_id = last_picked_grain_ref.get("label_id", 0)
        if label_id <= 0:
            cls_status.setText("Pick a grain first: use the Pick tool [P] and click on a grain.")
            return
        payload = class_session_ctx.get("ai_payload")
        ckpt = Path(str(payload.get("model_checkpoint", ""))) if payload else Path()
        if not ckpt or not ckpt.exists():
            out_root = Path(out_edit.text().strip() or ".").expanduser().resolve()
            latest_path = out_root / "ml_backend" / "training" / "latest_run.json"
            if latest_path.exists():
                try:
                    latest = json.loads(latest_path.read_text(encoding="utf-8"))
                    ckpt = Path(str(latest.get("metrics", {}).get("checkpoint", "")))
                except Exception:
                    pass
        if not ckpt or not ckpt.exists():
            cls_status.setText("Model checkpoint not found. Re-train the model.")
            return
        if explain_worker_ref.get("w") is not None and explain_worker_ref["w"].isRunning():
            return
        out_dir = Path(class_session_ctx["class_out_dir"]) / "explain"
        ew = ExplainWorker(
            image_path=Path(class_session_ctx["image_path"]),
            mask_path=Path(class_session_ctx["mask_path"]),
            label_id=label_id,
            checkpoint_path=ckpt,
            output_dir=out_dir,
            class_names=_class_names(),
            use_gpu=bool(gpu_chk.isChecked()),
        )

        def _on_explain_progress(pct: int, msg: str) -> None:
            cls_status.setText(msg)
            sbar.showMessage(msg, 2000)

        def _on_explain_done(result: dict) -> None:
            if not result:
                cls_status.setText("Explain failed.")
                return
            pred = str(result.get("predicted_class", "?"))
            overlay_path = result.get("gradcam_overlay_path", "")
            saliency_path = result.get("saliency_map_path", "")
            cls_status.setText(f"Grain #{label_id} → {pred}. Grad-CAM saved.")
            dlg = QDialog(win)
            dlg.setWindowTitle(f"Why {pred}? — Grain #{label_id}")
            dlg.setMinimumSize(400, 360)
            lay = QVBoxLayout(dlg)
            lay.addWidget(QLabel(f"Grain #{label_id} predicted as: {pred}"))
            if overlay_path and Path(overlay_path).exists():
                pm = QPixmap(str(overlay_path))
                if not pm.isNull():
                    lbl = QLabel()
                    lbl.setPixmap(pm.scaled(360, 360, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                    lay.addWidget(lbl)
            lay.addWidget(QLabel("Red = high attention (what the model focused on)"))
            ok_btn = QPushButton("OK")
            ok_btn.clicked.connect(dlg.accept)
            lay.addWidget(ok_btn)
            dlg.exec()

        def _on_explain_failed(err_msg: str, _tb: str) -> None:
            cls_status.setText(f"Explain failed: {err_msg}")

        ew.progress.connect(_on_explain_progress)
        ew.finished_ok.connect(_on_explain_done)
        ew.failed.connect(_on_explain_failed)
        explain_worker_ref["w"] = ew
        ew.start()

    cls_explain_btn.clicked.connect(_start_explain)
    cls_train_btn.clicked.connect(_train_model_from_saved_labels)
    cls_open_ml_btn.clicked.connect(_open_ml_folder)
    act_open_saved_session.triggered.connect(_open_saved_classify_session)
    act_open_saved_finetune.triggered.connect(_open_saved_finetune_session)
    act_train_saved_data.triggered.connect(_train_from_selected_saved_data)
    act_train_external_data.triggered.connect(_train_from_external_dataset_folder)
    act_setup_shared_dataset.triggered.connect(_setup_shared_dataset_for_team)
    act_train_shared_dataset.triggered.connect(_train_from_shared_dataset)
    act_open_shared_dataset.triggered.connect(_open_shared_dataset_folder)
    act_open_ml_root.triggered.connect(_open_ml_folder)
    act_exit.triggered.connect(win.close)

    # Wire fine-tune side-panel controls → embedded_editor

    # mode toggle button
    def _toggle_mode_btn(checked: bool) -> None:
        layer = "delete_rocks" if checked else "add_rocks"
        _select_edit_layer(layer)
    ft_mode_btn.toggled.connect(_toggle_mode_btn)

    # add-color combo / wheel
    def _refresh_add_color_combo() -> None:
        palette = embedded_editor.get_add_palette()
        active_id = int(embedded_editor.active_add_color_id)
        ft_add_color_combo.blockSignals(True)
        ft_add_color_combo.clear()
        for i, (r, g, b) in enumerate(palette, start=1):
            ft_add_color_combo.addItem(f"Color {i}", i)
            ft_add_color_combo.setItemData(i - 1, QColor(int(r), int(g), int(b)), Qt.ItemDataRole.DecorationRole)
        if palette:
            target_idx = max(0, min(len(palette) - 1, active_id - 1))
            ft_add_color_combo.setCurrentIndex(target_idx)
            rr, gg, bb = palette[target_idx]
            ft_add_color_preview.setStyleSheet(
                f"QPushButton {{ border: 1px solid #4b5563; border-radius: 4px; background: rgb({rr},{gg},{bb}); }}"
            )
        ft_add_color_combo.blockSignals(False)

    def _on_add_color_combo_changed(index: int) -> None:
        if index < 0:
            return
        color_id = int(ft_add_color_combo.itemData(index))
        embedded_editor.set_active_add_color_id(color_id)

    def _pick_custom_add_color() -> None:
        color_id = int(ft_add_color_combo.currentData() or 1)
        palette = embedded_editor.get_add_palette()
        old = palette[max(0, min(len(palette) - 1, color_id - 1))]
        chosen = QColorDialog.getColor(QColor(old[0], old[1], old[2]), win, f"Pick add color #{color_id}")
        if not chosen.isValid():
            return
        embedded_editor.set_add_palette_color(color_id, (chosen.red(), chosen.green(), chosen.blue()))
        _refresh_add_color_combo()
        embedded_editor.set_active_add_color_id(color_id)

    def _on_add_color_changed(color_id: int, rgb: object) -> None:
        try:
            rr, gg, bb = [int(x) for x in rgb]  # type: ignore[arg-type]
        except Exception:
            return
        idx = max(0, int(color_id) - 1)
        if 0 <= idx < ft_add_color_combo.count():
            ft_add_color_combo.blockSignals(True)
            ft_add_color_combo.setCurrentIndex(idx)
            ft_add_color_combo.blockSignals(False)
        ft_add_color_preview.setStyleSheet(
            f"QPushButton {{ border: 1px solid #4b5563; border-radius: 4px; background: rgb({rr},{gg},{bb}); }}"
        )

    ft_add_color_combo.currentIndexChanged.connect(_on_add_color_combo_changed)
    ft_add_color_wheel_btn.clicked.connect(_pick_custom_add_color)
    _refresh_add_color_combo()

    # brush slider
    def _update_brush(val: int) -> None:
        embedded_editor._set_brush(val)
        ft_brush_lbl.setText(str(val))
    ft_brush_slider.valueChanged.connect(_update_brush)

    # Opacity. slider
    def _update_opacity(val: int) -> None:
        fv = val / 100.0
        ft_opacity_lbl.setText(f"{fv:.2f}")
        embedded_editor.set_opacity(fv)
    ft_opacity_slider.valueChanged.connect(_update_opacity)

    # action buttons
    ft_clear_btn.clicked.connect(embedded_editor._clear_edits)
    ft_apply_btn.clicked.connect(embedded_editor._apply_preview)
    ft_save_btn.clicked.connect(embedded_editor._save)

    # tool buttons
    def _select_ft_tool(tid: str) -> None:
        if tid in ("undo", "redo"):
            if tid == "undo":
                embedded_editor.undo()
            else:
                embedded_editor.redo()
            btn = _tool_btns.get(tid)
            if btn is not None:
                btn.setDown(True)
                QTimer.singleShot(120, lambda b=btn: b.setDown(False))
            return
        for k, b in _tool_btns.items():
            if k in ("undo", "redo"):
                continue
            b.setChecked(k == tid)
        embedded_editor._set_tool(tid)
        _tips = {
            "brush":    "Brush — drag to paint",
            "fill":     "Fill — click inside a rock to flood-fill",
            "pick":     "Pick ADD color — click an existing add region",
            "add_pt":   "Add Point — click to mark a new rock region",
            "deselect": "Deselect — click to clear selection",
        }
        ft_status.setText(_tips.get(tid, f"Tool: {tid}"))

    for tid, b in _tool_btns.items():
        b.clicked.connect(lambda checked, t=tid: _select_ft_tool(t))
    embedded_editor._set_tool("brush")

    # layer visibility toggles
    for layer_name, eye_btn in _layer_eye_btns.items():
        def _mk_toggle(ln: str, btn: QPushButton):
            def _toggle(checked: bool):
                _layer_visibility[ln] = bool(checked)
                btn.setToolTip(f"{'Hide' if checked else 'Show'} {ln}")
                embedded_editor.set_layer_visible(ln, checked)
            return _toggle
        eye_btn.toggled.connect(_mk_toggle(layer_name, eye_btn))

    # Wire classification side-panel controls → embedded_class_editor
    cls_label_btns: dict[int, QPushButton] = {}

    def _refresh_class_combo(prefer_id: int | None = None) -> None:
        keep_id = prefer_id if prefer_id is not None else (
            int(cls_combo.currentData()) if cls_combo.count() else 1
        )
        cls_combo.blockSignals(True)
        cls_combo.clear()
        for i, name in enumerate(_class_names()):
            cls_combo.addItem(str(name).title(), i)
        target_idx = 0
        for i in range(cls_combo.count()):
            if int(cls_combo.itemData(i)) == int(keep_id):
                target_idx = i
                break
        cls_combo.setCurrentIndex(target_idx)
        cls_combo.blockSignals(False)

    _cls_label_visibility: dict[int, bool] = {}

    def _pick_class_color(class_id: int) -> None:
        """Open a color dialog and update the class color in the catalog."""
        if class_id < 0 or class_id >= len(class_catalog):
            return
        old = class_catalog[class_id].get("color", [128, 128, 128])
        initial = QColor(old[0], old[1], old[2])
        chosen = QColorDialog.getColor(initial, win, f"Pick color for class {class_id}")
        if not chosen.isValid():
            return
        class_catalog[class_id]["color"] = [chosen.red(), chosen.green(), chosen.blue()]
        _save_class_catalog_to_disk()
        embedded_class_editor.set_class_catalog(_class_names(), _class_colors())
        _rebuild_class_label_rows(active_id=class_id)

    def _delete_class_by_id(class_id: int) -> None:
        """Delete a specific class by its ID (called from per-row delete button)."""
        if class_id <= 0 or class_id >= len(class_catalog):
            return
        class_name = str(class_catalog[class_id].get("name", f"class_{class_id}"))
        reply = QMessageBox.question(
            win,
            "Delete Class Label",
            f"Delete class '{class_name}'?\n\nAssigned grains will become unlabeled.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        embedded_class_editor.remove_class(class_id)
        class_catalog.pop(class_id)
        _save_class_catalog_to_disk()
        embedded_class_editor.set_class_catalog(_class_names(), _class_colors())
        new_active = min(class_id, len(class_catalog) - 1)
        if new_active <= 0 and len(class_catalog) > 1:
            new_active = 1
        _refresh_class_combo(prefer_id=new_active)
        _rebuild_class_label_rows(active_id=new_active)
        embedded_class_editor.set_active_class(new_active)
        cls_status.setText(f"Deleted class: {class_name}")

    _CLS_ROW_NORMAL = "QFrame { background: transparent; border-radius: 4px; }"
    _CLS_ROW_ACTIVE = "QFrame { background: #1e293b; border: 1px solid #2563eb; border-radius: 4px; }"
    _CLS_DEL_CSS = """
        QPushButton {
            border: none; background: transparent; color: #6b7280;
            font-size: 13px; font-weight: 600; padding: 0px;
        }
        QPushButton:hover { color: #ef4444; }
    """
    _CLS_SWATCH_CSS = """
        QPushButton {{
            background: rgb({r}, {g}, {b}); border-radius: 6px; border: none;
        }}
        QPushButton:hover {{ border: 1px solid #e5e7eb; }}
    """

    def _rebuild_class_label_rows(active_id: int | None = None) -> None:
        nonlocal cls_labels_box
        while cls_labels_box.count():
            item = cls_labels_box.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
        cls_label_btns.clear()
        current_id = int(active_id if active_id is not None else (int(cls_combo.currentData()) if cls_combo.count() else 1))
        for cid, (nm, clr) in enumerate(zip(_class_names(), _class_colors())):
            row = QFrame()
            row.setFixedHeight(30)
            row.setStyleSheet(_CLS_ROW_ACTIVE if cid == current_id else _CLS_ROW_NORMAL)
            row.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            rl = QHBoxLayout(row)
            rl.setContentsMargins(4, 2, 4, 2)
            rl.setSpacing(5)

            # Eye toggle (visibility per class)
            eye = QPushButton()
            eye.setCheckable(True)
            eye.setChecked(_cls_label_visibility.get(cid, True))
            eye.setFixedSize(22, 22)
            eye.setIcon(_eye_toggle_icon)
            eye.setIconSize(QSize(16, 16))
            eye.setStyleSheet(_EYE_BTN_CSS)
            eye.setToolTip(f"Toggle visibility of '{nm}'")
            _cid_eye = cid  # capture
            def _mk_eye_toggle(_cid):
                def _t(checked):
                    _cls_label_visibility[_cid] = checked
                return _t
            eye.toggled.connect(_mk_eye_toggle(cid))

            # Color swatch (clickable → color picker)
            sw = QPushButton()
            sw.setFixedSize(12, 12)
            sw.setStyleSheet(_CLS_SWATCH_CSS.format(r=clr[0], g=clr[1], b=clr[2]))
            sw.setToolTip("Click to change color")
            sw.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            sw.clicked.connect(lambda _=False, _cid=cid: _pick_class_color(_cid))

            # Name label
            lbl = QLabel(str(nm))
            lbl.setStyleSheet("font-size: 11px; color: #c5cad3; background: transparent;")

            rl.addWidget(eye)
            rl.addWidget(sw)
            rl.addWidget(lbl, 1)

            # Delete button (skip for 'unlabeled' — cid 0)
            if cid > 0:
                del_btn = QPushButton("×")
                del_btn.setFixedSize(20, 20)
                del_btn.setStyleSheet(_CLS_DEL_CSS)
                del_btn.setToolTip(f"Delete '{nm}'")
                del_btn.clicked.connect(lambda _=False, _cid=cid: _delete_class_by_id(_cid))
                rl.addWidget(del_btn)

            cls_labels_box.addWidget(row)
            cls_label_btns[cid] = eye  # track by cid

            # Click row → select class (clicking on name area)
            row.mousePressEvent = (lambda _cid: lambda e: embedded_class_editor.set_active_class(_cid))(cid)

    def _add_class_label() -> None:
        text, ok = QInputDialog.getText(win, "Add Class Label", "New class name:")
        if not ok:
            return
        raw = str(text).strip()
        if not raw:
            return
        normalized = raw.lower().replace(" ", "_")
        existing = {str(x).lower() for x in _class_names()}
        if normalized in existing:
            QMessageBox.information(win, "Class exists", f"'{normalized}' already exists.")
            return
        class_catalog.append(
            {"name": normalized, "color": _next_class_color(len(class_catalog))}
        )
        _save_class_catalog_to_disk()
        embedded_class_editor.set_class_catalog(_class_names(), _class_colors())
        _refresh_class_combo(prefer_id=len(class_catalog) - 1)
        _rebuild_class_label_rows(active_id=len(class_catalog) - 1)
        embedded_class_editor.set_active_class(len(class_catalog) - 1)
        cls_status.setText(f"Added class: {normalized}")

    def _delete_class_label() -> None:
        if len(class_catalog) <= 1 or cls_combo.count() <= 0:
            return
        class_id = int(cls_combo.currentData()) if cls_combo.currentData() is not None else -1
        if class_id <= 0 or class_id >= len(class_catalog):
            QMessageBox.information(win, "Delete Class", "Select a non-default class to delete.")
            return
        class_name = str(class_catalog[class_id].get("name", f"class_{class_id}"))
        reply = QMessageBox.question(
            win,
            "Delete Class Label",
            f"Delete class '{class_name}'?\n\nAssigned grains will become unlabeled.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        embedded_class_editor.remove_class(class_id)
        class_catalog.pop(class_id)
        _save_class_catalog_to_disk()
        embedded_class_editor.set_class_catalog(_class_names(), _class_colors())
        new_active = min(class_id, len(class_catalog) - 1)
        if new_active <= 0 and len(class_catalog) > 1:
            new_active = 1
        _refresh_class_combo(prefer_id=new_active)
        _rebuild_class_label_rows(active_id=new_active)
        embedded_class_editor.set_active_class(new_active)
        cls_status.setText(f"Deleted class: {class_name}")

    def _set_class_tool(tid: str) -> None:
        if tid in ("undo", "redo"):
            if tid == "undo":
                embedded_class_editor.undo()
            else:
                embedded_class_editor.redo()
            btn = cls_tool_btns.get(tid)
            if btn is not None:
                btn.setDown(True)
                QTimer.singleShot(120, lambda b=btn: b.setDown(False))
            return
        for k, b in cls_tool_btns.items():
            if k in ("undo", "redo"):
                continue
            b.setChecked(k == tid)
        embedded_class_editor.set_tool(tid)
        cls_status.setText(f"Classify tool: {tid}")

    for tid, b in cls_tool_btns.items():
        b.clicked.connect(lambda checked, t=tid: _set_class_tool(t))

    def _update_active_class_display(class_id: int) -> None:
        names = _class_names()
        colors = _class_colors()
        nm = names[class_id] if 0 <= class_id < len(names) else str(class_id)
        clr = colors[class_id] if 0 <= class_id < len(colors) else (128, 128, 128)
        _cls_active_swatch.setStyleSheet(
            f"background: rgb({clr[0]}, {clr[1]}, {clr[2]}); border-radius: 6px;"
        )
        _cls_active_name.setText(str(nm).title())

    def _on_class_combo_changed(index: int) -> None:
        if index < 0:
            return
        class_id = int(cls_combo.itemData(index))
        embedded_class_editor.set_active_class(class_id)
        _update_active_class_display(class_id)
        cls_status.setText(f"Active class: {_class_names()[class_id] if class_id < len(_class_names()) else class_id}")
    cls_combo.currentIndexChanged.connect(_on_class_combo_changed)

    def _on_editor_class_changed(class_id: int) -> None:
        _update_active_class_display(class_id)
        for i in range(cls_combo.count()):
            if int(cls_combo.itemData(i)) == int(class_id):
                if cls_combo.currentIndex() != i:
                    cls_combo.setCurrentIndex(i)
                _rebuild_class_label_rows(active_id=class_id)
                return
    embedded_class_editor.class_changed.connect(_on_editor_class_changed)
    cls_add_btn_2.clicked.connect(_add_class_label)

    def _on_class_brush(v: int) -> None:
        cls_brush_val.setText(str(v))
        embedded_class_editor.set_brush(v)
    cls_brush_slider.valueChanged.connect(_on_class_brush)

    def _on_class_opacity(v: int) -> None:
        fv = v / 100.0
        cls_opacity_val.setText(f"{fv:.2f}")
        embedded_class_editor.set_opacity(fv)
    cls_opacity_slider.valueChanged.connect(_on_class_opacity)

    cls_clear_btn.clicked.connect(embedded_class_editor.clear_all)
    cls_save_btn.clicked.connect(embedded_class_editor.save)

    for ln, eye in cls_eye_btns.items():
        def _mk_cls_toggle(layer_name: str, btn: QPushButton):
            def _toggle(checked: bool):
                embedded_class_editor.set_layer_visible(layer_name, checked)
            return _toggle
        eye.toggled.connect(_mk_cls_toggle(ln, eye))

    _load_class_catalog_from_disk()
    _refresh_class_combo(prefer_id=1)
    _rebuild_class_label_rows(active_id=1)
    _set_class_tool("brush")
    if cls_combo.count():
        _on_class_combo_changed(cls_combo.currentIndex())

    win.show()
    app.exec()


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment a rock image and create visualization outputs.")
    parser.add_argument("--ui", action="store_true", help="Launch desktop UI (Qt by default).")
    parser.add_argument("--tk-ui", action="store_true", help="Launch legacy Tkinter UI.")
    parser.add_argument("--napari-review", action="store_true", help="Launch only Napari fine-tune editor.")
    parser.add_argument("--builtin-review", action="store_true", help="Launch only built-in fine-tune editor.")
    parser.add_argument("--image", default=None, type=str, help="Path to input image (jpg/png/tif).")
    parser.add_argument("--output-dir", default=None, type=str, help="Directory where outputs are saved.")
    parser.add_argument("--review-image", default=None, type=str, help="Napari review: working image path.")
    parser.add_argument("--review-mask", default=None, type=str, help="Napari review: label mask path.")
    parser.add_argument("--review-output-dir", default=None, type=str, help="Napari review: output directory.")
    parser.add_argument("--review-stem", default=None, type=str, help="Napari review: output stem.")
    parser.add_argument("--review-basis", default="raw", type=str, help="Napari review: raw/diagnostic.")
    parser.add_argument("--model-path", default=None, type=str, help="Path to a Cellpose/ImageGrains model.")
    parser.add_argument("--gpu", default="true", type=str, help="Use GPU (true/false).")
    parser.add_argument("--diameter", default=None, type=float, help="Cellpose diameter. Default: auto.")
    parser.add_argument("--min-size", default=15, type=int, help="Minimum object size for segmentation.")
    parser.add_argument("--edge-filter", default=0.1, type=float, help="Drop grains near image boundary.")
    parser.add_argument("--min-grain-size", default=12, type=float, help="Drop grains below this b-axis size (px).")
    parser.add_argument("--max-dimension", default=3000, type=int, help="Resize large images before segmentation.")
    parser.add_argument(
        "--count-basis",
        default="raw",
        choices=["raw", "diagnostic"],
        help="Which count to treat as selected count: from first image (raw) or second image (diagnostic).",
    )
    parser.add_argument("--debug", action="store_true", help="Print timestamped stage progress in terminal.")
    parser.add_argument(
        "--grid-resample",
        default=None,
        type=int,
        help="Optional Wolman-style resampling grid size in pixels for second output.",
    )
    args = parser.parse_args()
    _bootstrap_minio_runtime()

    if args.napari_review:
        if not args.review_image or not args.review_mask or not args.review_output_dir or not args.review_stem:
            parser.error(
                "--napari-review requires --review-image, --review-mask, --review-output-dir and --review-stem."
            )
        _open_napari_finetune_editor(
            image_path=Path(args.review_image).expanduser().resolve(),
            mask_path=Path(args.review_mask).expanduser().resolve(),
            output_dir=Path(args.review_output_dir).expanduser().resolve(),
            stem=str(args.review_stem),
            basis=str(args.review_basis or "raw"),
        )
        return

    if args.builtin_review:
        if not args.review_image or not args.review_mask or not args.review_output_dir or not args.review_stem:
            parser.error(
                "--builtin-review requires --review-image, --review-mask, --review-output-dir and --review-stem."
            )
        _open_builtin_finetune_editor(
            image_path=Path(args.review_image).expanduser().resolve(),
            mask_path=Path(args.review_mask).expanduser().resolve(),
            output_dir=Path(args.review_output_dir).expanduser().resolve(),
            stem=str(args.review_stem),
            basis=str(args.review_basis or "raw"),
        )
        return

    if args.tk_ui:
        launch_ui()
        return

    if args.ui:
        launch_qt_ui()
        return

    if not args.image or not args.output_dir:
        parser.error("Either use --ui, or provide both --image and --output-dir.")

    start = time.time()

    def _cli_progress(pct: int, msg: str) -> None:
        elapsed = time.time() - start
        print(f"[{elapsed:8.1f}s] {pct:3d}% - {msg}", flush=True)

    results = process_image(
        image=args.image,
        output_dir=args.output_dir,
        model_path=args.model_path,
        gpu=args.gpu,
        diameter=args.diameter,
        min_size=args.min_size,
        edge_filter=args.edge_filter,
        min_grain_size=args.min_grain_size,
        grid_resample=args.grid_resample,
        max_dimension=args.max_dimension,
        count_basis=args.count_basis,
        progress_cb=_cli_progress if args.debug else None,
    )
    print(
        "Done.\n"
        f"- Image folder: {results['image_root_dir']}\n"
        f"- Overlay: {results['overlay_path']}\n"
        f"- Diagnostics: {results['diagnostics_path']}\n"
        f"- Numbered overlay: {results['numbered_overlay_path']}\n"
        f"- Numbered diagnostic overlay: {results['numbered_diagnostic_path']}\n"
        f"- Mask: {results['mask_path']}\n"
        f"- Counts file: {results['counts_path']}\n"
        f"- Count from first image (raw): {results['raw_count']}\n"
        f"- Count from second image (diagnostic): {results['diagnostic_count']}\n"
        f"- Selected count ({results['selected_count_basis']}): {results['selected_count']}"
    )


if __name__ == "__main__":
    main()
