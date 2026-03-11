#!/usr/bin/env python3
"""Quick MinIO integration smoke test for this project.

Usage:
    python ./minio_smoke_test.py --sample-id TEST_SAMPLE
"""

from __future__ import annotations

import argparse
from pathlib import Path

from minio_storage import MinIOStorage, load_minio_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MinIO upload/list/download/delete smoke test.")
    parser.add_argument("--sample-id", default="SMOKE_TEST", help="Sample ID folder to use.")
    parser.add_argument(
        "--workdir",
        default=str(Path.cwd() / "rock_outputs" / "_minio_smoke"),
        help="Local folder for temporary test files.",
    )
    args = parser.parse_args()

    workdir = Path(args.workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / "smoke_upload.txt"
    dst = workdir / "smoke_download.txt"
    src.write_text("minio smoke test\n", encoding="utf-8")

    storage = MinIOStorage(load_minio_config())
    object_path = storage.upload_file(
        local_path=src,
        sample_id=args.sample_id,
        category="images",
    )
    print(f"Uploaded: {object_path}")

    files = storage.list_files_per_sample(args.sample_id, category="images")
    print(f"List count: {len(files)}")
    for item in files:
        print(f" - {item}")

    storage.download_file(
        sample_id=args.sample_id,
        category="images",
        object_name=src.name,
        destination_path=dst,
        overwrite=True,
    )
    print(f"Downloaded: {dst}")

    storage.delete_file(
        sample_id=args.sample_id,
        category="images",
        object_name=src.name,
    )
    print("Deleted uploaded object.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
