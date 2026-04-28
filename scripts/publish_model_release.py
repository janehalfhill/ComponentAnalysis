r"""Publish a trained classifier checkpoint as a GitHub Release asset.

This is a maintenance helper used by the project owner *once per model
revision*. End users never run this; they only consume the release on
first launch via ``component_analysis.ml.model_fetch.ensure_default_model``.

Usage (PowerShell, from repo root)::

    $env:GITHUB_TOKEN = "ghp_xxx_personal_access_token_with_repo_scope"
    python scripts\publish_model_release.py `
        --tag model-v1 `
        --model rock_outputs\ml_backend\training\runs\external_run_20260317_163012\best_model.pt `
        --catalog rock_outputs\ml_backend\class_catalog.json

What it does:

1. Verifies the files exist and computes their SHA256.
2. Updates ``config/model_release.json`` with the new tag, URLs and hashes.
3. Creates the GitHub release ``--tag`` if it does not already exist.
4. Deletes any pre-existing assets with the same filenames on that release
   (so re-publishing the same tag overwrites cleanly).
5. Uploads ``best_model.pt`` and ``class_catalog.json`` as release assets.
6. Prints the public download URLs so you can sanity-check.

Only the standard library + ``requests``-style usage of ``urllib`` is needed,
so this works on any machine that can ``git push``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "config" / "model_release.json"
DEFAULT_OWNER_REPO = "janehalfhill-gif/ComponentAnalysis"
GITHUB_API = "https://api.github.com"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _api_request(
    url: str,
    *,
    token: str,
    method: str = "GET",
    payload: dict | None = None,
    extra_headers: dict | None = None,
    binary_body: bytes | None = None,
) -> tuple[int, dict | bytes | None, dict]:
    """Tiny HTTP wrapper around the GitHub REST API."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ComponentAnalysis-Publish/1.0",
    }
    if extra_headers:
        headers.update(extra_headers)

    body: bytes | None = None
    if binary_body is not None:
        body = binary_body
    elif payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers.setdefault("Content-Type", "application/json")

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            raw = resp.read()
            content_type = resp.headers.get("Content-Type", "")
            parsed = json.loads(raw) if "application/json" in content_type and raw else raw
            return resp.status, parsed, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw.decode("utf-8", errors="replace")}
        return exc.code, parsed, dict(exc.headers or {})


def _get_or_create_release(owner_repo: str, tag: str, token: str, *, draft: bool, prerelease: bool) -> dict:
    status, data, _ = _api_request(
        f"{GITHUB_API}/repos/{owner_repo}/releases/tags/{tag}", token=token
    )
    if status == 200 and isinstance(data, dict):
        print(f"[publish] Release '{tag}' already exists (id={data.get('id')}).")
        return data
    if status not in (404,):
        raise SystemExit(f"GitHub API error fetching release '{tag}': {status} {data}")

    print(f"[publish] Creating release '{tag}'...")
    status, data, _ = _api_request(
        f"{GITHUB_API}/repos/{owner_repo}/releases",
        token=token,
        method="POST",
        payload={
            "tag_name": tag,
            "name": tag,
            "body": (
                "Auto-generated release for the default classifier checkpoint.\n\n"
                "Files in this release are downloaded automatically by the app on first "
                "launch (see `src/component_analysis/ml/model_fetch.py`)."
            ),
            "draft": bool(draft),
            "prerelease": bool(prerelease),
        },
    )
    if status not in (200, 201) or not isinstance(data, dict):
        raise SystemExit(f"Failed to create release '{tag}': {status} {data}")
    return data


def _delete_existing_asset(owner_repo: str, release: dict, asset_name: str, token: str) -> None:
    for asset in release.get("assets", []) or []:
        if str(asset.get("name")) == asset_name:
            asset_id = asset.get("id")
            print(f"[publish] Deleting old asset '{asset_name}' (id={asset_id})...")
            _api_request(
                f"{GITHUB_API}/repos/{owner_repo}/releases/assets/{asset_id}",
                token=token,
                method="DELETE",
            )


def _upload_asset(release: dict, file_path: Path, token: str) -> dict:
    upload_url_template = str(release.get("upload_url", ""))
    if not upload_url_template:
        raise SystemExit("Release payload did not include an upload_url.")
    upload_url = upload_url_template.split("{", 1)[0]
    name = file_path.name
    content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
    query = urllib.parse.urlencode({"name": name})
    full_url = f"{upload_url}?{query}"
    body = file_path.read_bytes()
    print(f"[publish] Uploading {name} ({len(body):,} bytes)...")
    status, data, _ = _api_request(
        full_url,
        token=token,
        method="POST",
        binary_body=body,
        extra_headers={"Content-Type": content_type},
    )
    if status not in (200, 201) or not isinstance(data, dict):
        raise SystemExit(f"Upload of {name} failed: {status} {data}")
    return data


def _download_url_for(owner_repo: str, tag: str, asset_name: str) -> str:
    return f"https://github.com/{owner_repo}/releases/download/{tag}/{asset_name}"


def _update_manifest(
    *,
    manifest_path: Path,
    tag: str,
    owner_repo: str,
    model_path: Path,
    model_sha: str,
    catalog_path: Path | None,
    catalog_sha: str | None,
) -> None:
    payload = {
        "version": tag,
        "description": (
            "Default ResNet18 + morphology hybrid trained on the VolcAshDB particle dataset "
            "(4-class: altered material / free crystal / juvenile / lithic). "
            "Auto-downloaded on first launch."
        ),
        "model_url": _download_url_for(owner_repo, tag, model_path.name),
        "model_sha256": model_sha,
        "model_size_bytes": model_path.stat().st_size,
    }
    if catalog_path is not None and catalog_sha is not None:
        payload["catalog_url"] = _download_url_for(owner_repo, tag, catalog_path.name)
        payload["catalog_sha256"] = catalog_sha
        payload["catalog_size_bytes"] = catalog_path.stat().st_size
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[publish] Wrote manifest -> {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="Git/release tag, e.g. 'model-v1'.")
    parser.add_argument("--model", required=True, type=Path, help="Path to best_model.pt to upload.")
    parser.add_argument("--catalog", type=Path, default=None, help="Optional path to class_catalog.json.")
    parser.add_argument("--repo", default=DEFAULT_OWNER_REPO, help="GitHub owner/repo (default: %(default)s).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to model_release.json to update.")
    parser.add_argument("--draft", action="store_true", help="Create release as draft.")
    parser.add_argument("--prerelease", action="store_true", help="Mark release as pre-release.")
    parser.add_argument("--no-upload", action="store_true", help="Only update the local manifest; skip API calls.")
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        print(f"[publish] Model not found: {model_path}", file=sys.stderr)
        return 2

    catalog_path = args.catalog.expanduser().resolve() if args.catalog else None
    if catalog_path is not None and not catalog_path.exists():
        print(f"[publish] Catalog not found: {catalog_path}", file=sys.stderr)
        return 2

    print(f"[publish] Hashing {model_path.name}...")
    model_sha = _sha256(model_path)
    catalog_sha = _sha256(catalog_path) if catalog_path else None

    if args.no_upload:
        _update_manifest(
            manifest_path=args.manifest,
            tag=args.tag,
            owner_repo=args.repo,
            model_path=model_path,
            model_sha=model_sha,
            catalog_path=catalog_path,
            catalog_sha=catalog_sha,
        )
        print("[publish] Manifest updated. Skipping upload (--no-upload).")
        return 0

    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if not token:
        print(
            "[publish] GITHUB_TOKEN env var not set.\n"
            "Create a personal access token with 'repo' scope at\n"
            "  https://github.com/settings/tokens\n"
            "and run:\n"
            "  $env:GITHUB_TOKEN = '<token>'   (PowerShell)\n"
            "  export GITHUB_TOKEN=<token>     (bash)",
            file=sys.stderr,
        )
        return 1

    release = _get_or_create_release(args.repo, args.tag, token, draft=args.draft, prerelease=args.prerelease)

    _delete_existing_asset(args.repo, release, model_path.name, token)
    if catalog_path is not None:
        _delete_existing_asset(args.repo, release, catalog_path.name, token)

    _upload_asset(release, model_path, token)
    if catalog_path is not None:
        _upload_asset(release, catalog_path, token)

    _update_manifest(
        manifest_path=args.manifest,
        tag=args.tag,
        owner_repo=args.repo,
        model_path=model_path,
        model_sha=model_sha,
        catalog_path=catalog_path,
        catalog_sha=catalog_sha,
    )

    print()
    print("[publish] Done. Public URLs:")
    print(f"  {_download_url_for(args.repo, args.tag, model_path.name)}")
    if catalog_path is not None:
        print(f"  {_download_url_for(args.repo, args.tag, catalog_path.name)}")
    print()
    print("Now commit the updated config/model_release.json and push:")
    print("  git add config/model_release.json")
    print(f"  git commit -m 'Publish model release {args.tag}'")
    print("  git push")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
