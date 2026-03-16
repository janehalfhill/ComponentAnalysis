"""MinIO storage utilities for segmented rock datasets.

This module provides a small, reusable API for storing image artifacts in MinIO
while preserving local-file workflows. The expected object layout is:

- images/<sample_id>/<filename>
- masks/<sample_id>/<filename>
- crops/<sample_id>/<filename>

Typical usage:
    config = load_minio_config()
    storage = MinIOStorage(config)
    storage.upload_file(
        local_path="C:/tmp/grain_0001.png",
        sample_id="SF1_U1_L6_1_500mic_100xmag",
        category="crops",
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

from minio import Minio
from minio.error import InvalidResponseError, S3Error
from urllib3.exceptions import HTTPError

_VALID_CATEGORIES = {"images", "masks", "crops"}


class MinIOStorageError(RuntimeError):
    """Raised when MinIO operations fail."""


@dataclass(frozen=True, slots=True)
class MinIOConfig:
    """Configuration required to connect to a MinIO server."""

    endpoint: str
    access_key: str
    secret_key: str
    bucket_name: str
    secure: bool = True
    region: str | None = None

    @classmethod
    def from_env(cls, prefix: str = "MINIO_") -> "MinIOConfig":
        """Build config from environment variables.

        Required:
        - {prefix}ENDPOINT
        - {prefix}ACCESS_KEY or {prefix}ACCESS_KEY_FILE
        - {prefix}SECRET_KEY or {prefix}SECRET_KEY_FILE
        - {prefix}BUCKET

        Optional:
        - {prefix}SECURE (default: true)
        - {prefix}REGION
        """

        def _required(name: str) -> str:
            value = os.getenv(name)
            if not value:
                raise MinIOStorageError(
                    f"Missing required MinIO environment variable: {name}"
                )
            return value

        def _read_secret_file(path_var: str) -> str | None:
            raw_path = os.getenv(path_var, "").strip()
            if not raw_path:
                return None
            path = Path(raw_path).expanduser().resolve()
            if not path.exists():
                raise MinIOStorageError(f"Secret file from {path_var} not found: {path}")
            value = path.read_text(encoding="utf-8").strip()
            if not value:
                raise MinIOStorageError(f"Secret file from {path_var} is empty: {path}")
            return value

        secure_value = os.getenv(f"{prefix}SECURE", "true").strip().lower()
        secure = secure_value in {"1", "true", "yes", "y", "on"}
        access_key = os.getenv(f"{prefix}ACCESS_KEY", "").strip() or _read_secret_file(
            f"{prefix}ACCESS_KEY_FILE"
        )
        secret_key = os.getenv(f"{prefix}SECRET_KEY", "").strip() or _read_secret_file(
            f"{prefix}SECRET_KEY_FILE"
        )
        if not access_key:
            raise MinIOStorageError(
                f"Missing required MinIO credentials: {prefix}ACCESS_KEY or {prefix}ACCESS_KEY_FILE"
            )
        if not secret_key:
            raise MinIOStorageError(
                f"Missing required MinIO credentials: {prefix}SECRET_KEY or {prefix}SECRET_KEY_FILE"
            )
        return cls(
            endpoint=_required(f"{prefix}ENDPOINT"),
            access_key=access_key,
            secret_key=secret_key,
            bucket_name=_required(f"{prefix}BUCKET"),
            secure=secure,
            region=os.getenv(f"{prefix}REGION") or None,
        )

    @classmethod
    def from_json_file(cls, config_path: str | Path) -> "MinIOConfig":
        """Build config from a JSON file.

        Expected keys: endpoint, access_key, secret_key, bucket_name
        Optional keys: secure, region
        """

        path = Path(config_path).expanduser().resolve()
        if not path.exists():
            raise MinIOStorageError(f"MinIO config file not found: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MinIOStorageError(f"Invalid JSON in MinIO config file: {path}") from exc

        required_keys = ("endpoint", "access_key", "secret_key", "bucket_name")
        missing = [k for k in required_keys if not payload.get(k)]
        if missing:
            raise MinIOStorageError(
                f"Missing required keys in MinIO config file {path}: {', '.join(missing)}"
            )

        return cls(
            endpoint=str(payload["endpoint"]),
            access_key=str(payload["access_key"]),
            secret_key=str(payload["secret_key"]),
            bucket_name=str(payload["bucket_name"]),
            secure=bool(payload.get("secure", True)),
            region=payload.get("region"),
        )


def _default_config_candidates() -> list[Path]:
    module_root = Path(__file__).resolve().parent
    return [
        Path.cwd() / "config" / "minio.local.json",
        module_root / "config" / "minio.local.json",
        Path.home() / ".rock_classifier" / "minio.local.json",
    ]


def load_minio_config(config_file: str | Path | None = None) -> MinIOConfig:
    """Load MinIO config from JSON file or environment variables.

    Resolution order:
    1) explicit ``config_file`` argument
    2) ``MINIO_CONFIG_FILE`` environment variable
    3) default local config file candidates
    4) environment variables via ``MinIOConfig.from_env()``
    """

    resolved_file = config_file or os.getenv("MINIO_CONFIG_FILE")
    if resolved_file:
        return MinIOConfig.from_json_file(resolved_file)
    for candidate in _default_config_candidates():
        if candidate.exists():
            return MinIOConfig.from_json_file(candidate)
    return MinIOConfig.from_env()


def build_metadata_record(
    *,
    sample_id: str,
    category: str,
    object_path: str,
    segment_id: int | None = None,
    user_label: str | None = None,
    model_version: str | None = None,
    created_at: datetime | None = None,
) -> dict[str, Any]:
    """Return a normalized metadata payload suitable for PostgreSQL insert."""

    return {
        "sample_id": sample_id,
        "category": category,
        "object_path": object_path,
        "segment_id": segment_id,
        "user_label": user_label,
        "model_version": model_version,
        "created_at": (created_at or datetime.now(timezone.utc)).isoformat(),
    }


class MinIOStorage:
    """Wrapper around MinIO SDK with sample-aware object paths."""

    def __init__(self, config: MinIOConfig, create_bucket_if_missing: bool = True):
        """Create a MinIO client and optionally ensure the target bucket exists."""

        self.config = config
        self.client = Minio(
            endpoint=config.endpoint,
            access_key=config.access_key,
            secret_key=config.secret_key,
            secure=config.secure,
            region=config.region,
        )
        if create_bucket_if_missing:
            self.ensure_bucket()

    def ensure_bucket(self) -> None:
        """Create bucket if it does not already exist."""

        try:
            if not self.client.bucket_exists(self.config.bucket_name):
                self.client.make_bucket(self.config.bucket_name)
        except (S3Error, InvalidResponseError, HTTPError, OSError) as exc:
            raise MinIOStorageError(
                f"Failed to ensure bucket '{self.config.bucket_name}': {exc}"
            ) from exc

    def object_path(self, category: str, sample_id: str, filename: str) -> str:
        """Build canonical object path under category/sample folder prefix."""

        safe_category = category.strip().lower()
        if safe_category not in _VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}'. Expected one of: {sorted(_VALID_CATEGORIES)}"
            )
        safe_sample = sample_id.strip().strip("/\\")
        safe_file = Path(filename).name
        if not safe_sample or not safe_file:
            raise ValueError("sample_id and filename must be non-empty.")
        return f"{safe_category}/{safe_sample}/{safe_file}"

    def upload_file(
        self,
        *,
        local_path: str | Path,
        sample_id: str,
        category: str,
        object_name: str | None = None,
        content_type: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Upload a local file and return the final object path."""

        src = Path(local_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"File to upload does not exist: {src}")
        if not src.is_file():
            raise MinIOStorageError(f"Upload source must be a file: {src}")

        object_name = object_name or src.name
        object_path = self.object_path(category, sample_id, object_name)
        guessed_type, _ = mimetypes.guess_type(str(src))
        final_content_type = content_type or guessed_type or "application/octet-stream"

        try:
            self.client.fput_object(
                bucket_name=self.config.bucket_name,
                object_name=object_path,
                file_path=str(src),
                content_type=final_content_type,
                metadata=metadata,
            )
            return object_path
        except (S3Error, InvalidResponseError, HTTPError, OSError) as exc:
            raise MinIOStorageError(f"Failed to upload '{src}' to '{object_path}': {exc}") from exc

    def list_files_per_sample(self, sample_id: str, category: str | None = None) -> list[str]:
        """List object paths for a sample, optionally filtered by category."""

        safe_sample = sample_id.strip().strip("/\\")
        if not safe_sample:
            raise ValueError("sample_id must be non-empty.")

        if category is None:
            prefixes = [f"{cat}/{safe_sample}/" for cat in sorted(_VALID_CATEGORIES)]
        else:
            safe_category = category.strip().lower()
            if safe_category not in _VALID_CATEGORIES:
                raise ValueError(
                    f"Invalid category '{category}'. Expected one of: {sorted(_VALID_CATEGORIES)}"
                )
            prefixes = [f"{safe_category}/{safe_sample}/"]

        results: list[str] = []
        try:
            for prefix in prefixes:
                for obj in self.client.list_objects(
                    bucket_name=self.config.bucket_name,
                    prefix=prefix,
                    recursive=True,
                ):
                    results.append(obj.object_name)
        except (S3Error, InvalidResponseError, HTTPError, OSError) as exc:
            raise MinIOStorageError(
                f"Failed listing objects for sample '{safe_sample}': {exc}"
            ) from exc
        return sorted(results)

    def download_file(
        self,
        *,
        sample_id: str,
        category: str,
        object_name: str,
        destination_path: str | Path,
        overwrite: bool = False,
    ) -> Path:
        """Download one object into local filesystem for review/debug workflows."""

        dest = Path(destination_path).expanduser().resolve()
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Destination file already exists: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        object_path = self.object_path(category, sample_id, object_name)
        try:
            self.client.fget_object(
                bucket_name=self.config.bucket_name,
                object_name=object_path,
                file_path=str(dest),
            )
            return dest
        except (S3Error, InvalidResponseError, HTTPError, OSError) as exc:
            raise MinIOStorageError(
                f"Failed downloading '{object_path}' to '{dest}': {exc}"
            ) from exc

    def delete_file(self, *, sample_id: str, category: str, object_name: str) -> None:
        """Delete one object from MinIO."""

        object_path = self.object_path(category, sample_id, object_name)
        try:
            self.client.remove_object(self.config.bucket_name, object_path)
        except (S3Error, InvalidResponseError, HTTPError, OSError) as exc:
            raise MinIOStorageError(f"Failed deleting '{object_path}': {exc}") from exc

    def replace_file(
        self,
        *,
        local_path: str | Path,
        sample_id: str,
        category: str,
        object_name: str,
        content_type: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Replace an existing object by uploading new content to the same path."""

        return self.upload_file(
            local_path=local_path,
            sample_id=sample_id,
            category=category,
            object_name=object_name,
            content_type=content_type,
            metadata=metadata,
        )
