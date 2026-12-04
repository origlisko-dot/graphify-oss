# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Git-history signals Cartograph folds into risk: churn, ownership, co-change.

Derived from ``git log --numstat`` only. No network, no blame of every line.
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path


def _run_log(root: Path, max_commits: int) -> str:
    return subprocess.check_output(
        [
            "git", "-C", str(root), "log", f"-n{max_commits}",
            "--numstat", "--pretty=format:COMMIT %H %aI %an %s",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )


def collect_history(root: Path, *, max_commits: int = 200) -> dict:
    try:
        text = _run_log(root, max_commits)
    except (OSError, subprocess.SubprocessError):
        return {"generated_at": None, "files": {}, "commits": [], "error": "git log failed"}
    commits = []
    files: dict[str, dict] = {}
    current: dict | None = None
    pairs: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def _touch(path: str, author: str, added: int, removed: int) -> None:
        bucket = files.setdefault(path, {"churn": 0, "authors": {}, "owner": None, "co_change": []})
        bucket["churn"] += added + removed
        bucket["authors"][author] = bucket["authors"].get(author, 0) + max(added, 1)

    def _close(current: dict | None) -> None:
        if not current or not current["files"]:
            return
        commits.append(current)
        names = current["files"]
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                pairs[left][right] += 1
                pairs[right][left] += 1

    for line in text.splitlines():
        if line.startswith("COMMIT "):
            _close(current)
            parts = line.split(" ", 4)
            current = {
                "sha": parts[1] if len(parts) > 1 else "",
                "when": parts[2] if len(parts) > 2 else "",
                "author": parts[3] if len(parts) > 3 else "",
                "summary": parts[4] if len(parts) > 4 else "",
                "files": [],
            }
            continue
        if not line.strip() or current is None:
            continue
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        added = int(cols[0]) if cols[0].isdigit() else 0
        removed = int(cols[1]) if cols[1].isdigit() else 0
        path = cols[2].strip()
        if not path or "=>" in path:
            continue
        current["files"].append(path)
        _touch(path, current["author"], added, removed)
    _close(current)

    for path, partners in pairs.items():
        if path not in files:
            continue
        ranked = sorted(partners.items(), key=lambda item: (-item[1], item[0]))[:5]
        files[path]["co_change"] = [{"path": other, "commits": count} for other, count in ranked]
    for bucket in files.values():
        authors = bucket["authors"]
        bucket["owner"] = max(authors, key=authors.get) if authors else None
    return {"files": files, "commits": commits[:80]}


def history_path(root: Path) -> Path:
    return root / ".cartograph" / "history.json"


def write_history(root: Path, *, max_commits: int = 200) -> dict:
    payload = collect_history(root, max_commits=max_commits)
    from graphify.cartograph_schedule import utc_now

    payload["generated_at"] = utc_now()
    path = history_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def read_history(root: Path | None) -> dict | None:
    if root is None:
        return None
    path = history_path(root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def file_signal(history: dict | None, source: str) -> dict:
    if not history:
        return {"churn": 0, "owner": None, "co_change": []}
    files = history.get("files") or {}
    raw = files.get(source)
    if raw is None:
        name = source.replace("\\", "/").split("/")[-1]
        raw = next((row for path, row in files.items() if path.endswith("/" + name) or path == name), None)
    if not raw:
        return {"churn": 0, "owner": None, "co_change": []}
    return {
        "churn": int(raw.get("churn") or 0),
        "owner": raw.get("owner"),
        "co_change": raw.get("co_change") or [],
    }
