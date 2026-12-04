# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""GitHub and GitLab push webhooks.

Signatures are checked before any path from the payload is trusted. A verified
push re-indexes only the files the commits added, modified, or removed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path


def _eq(left: str, right: str) -> bool:
    a, b = left.encode("utf-8"), right.encode("utf-8")
    if len(a) != len(b):
        return False
    return hmac.compare_digest(a, b)


def sign_github(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_github(secret: str, body: bytes, header: str | None) -> bool:
    if not secret or not header:
        return False
    return _eq(header.strip(), sign_github(secret, body))


def sign_gitlab(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify_gitlab(secret: str, body: bytes, token_header: str | None, signature_header: str | None) -> bool:
    """Accept GitLab's secret token or its HMAC signature header."""
    if not secret:
        return False
    if token_header and _eq(token_header.strip(), secret):
        return True
    if signature_header and _eq(signature_header.strip(), sign_gitlab(secret, body)):
        return True
    return False


def changed_files_from_push(payload: dict) -> list[str]:
    files: list[str] = []
    seen: set[str] = set()
    commits = list(payload.get("commits") or [])
    head = payload.get("head_commit")
    if isinstance(head, dict):
        commits.append(head)
    for commit in commits:
        if not isinstance(commit, dict):
            continue
        for key in ("added", "modified", "removed"):
            for path in commit.get(key) or []:
                if isinstance(path, str) and path not in seen and ".." not in Path(path).parts:
                    seen.add(path)
                    files.append(path)
    return files


def reindex_files(root: Path, files: list[str], *, dry_run: bool = False) -> dict:
    safe = [path for path in files if path and ".." not in Path(path).parts]
    if dry_run:
        return {"ok": True, "dry_run": True, "files": safe, "repository": str(root)}
    from graphify.watch import _rebuild_code

    targets = []
    for rel in safe:
        candidate = (root / rel)
        targets.append(candidate)
    ok = _rebuild_code(root, changed_paths=targets, block_on_lock=False)
    return {"ok": bool(ok), "dry_run": False, "files": safe, "repository": str(root)}


def parse_payload(body: bytes) -> dict:
    try:
        data = json.loads(body.decode("utf-8") or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
