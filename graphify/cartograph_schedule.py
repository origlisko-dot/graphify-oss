# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Daily refresh for a self-hosted Cartograph server, and the publish step CI uses.

The scheduler sleeps until the next cron fire, pulls each workspace repo, and
re-indexes incrementally. Nothing here depends on a developer's laptop once
the server (or GitHub Actions) is running.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_field(field: str, minimum: int, maximum: int) -> set[int] | None:
    """Return matching values, or None for ``*`` (match anything)."""
    field = field.strip()
    if field == "*":
        return None
    values: set[int] = set()

    def _add_range(start: int, end: int, step: int) -> None:
        for number in range(start, end + 1, step):
            if minimum <= number <= maximum:
                values.add(number)

    for part in field.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            part, step_text = part.split("/", 1)
            step = int(step_text)
        if part in {"*", ""}:
            _add_range(minimum, maximum, step)
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            _add_range(int(start_text), int(end_text), step)
            continue
        values.add(int(part))
    return values


def _dow(moment: datetime) -> int:
    """Cron day-of-week: Sunday is 0. Python's weekday is Monday 0."""
    return (moment.weekday() + 1) % 7


def cron_matches(expr: str, moment: datetime) -> bool:
    minute, hour, dom, month, dow = expr.split()
    checks = (
        (_parse_field(minute, 0, 59), moment.minute),
        (_parse_field(hour, 0, 23), moment.hour),
        (_parse_field(month, 1, 12), moment.month),
    )
    for allowed, value in checks:
        if allowed is not None and value not in allowed:
            return False
    dom_ok = _parse_field(dom, 1, 31)
    dow_ok = _parse_field(dow, 0, 7)
    if dow_ok is not None and 7 in dow_ok:
        dow_ok.add(0)
    day_match = True if dom_ok is None else moment.day in dom_ok
    week_match = True if dow_ok is None else _dow(moment) in dow_ok
    if dom_ok is not None and dow_ok is not None:
        return day_match or week_match
    return day_match and week_match


def next_fire(expr: str, after: datetime) -> datetime:
    cursor = after.astimezone(timezone.utc).replace(second=0, microsecond=0) + timedelta(minutes=1)
    for _ in range(366 * 24 * 60):
        if cron_matches(expr, cursor):
            return cursor
        cursor += timedelta(minutes=1)
    raise RuntimeError(f"no fire time for cron {expr!r}")


def refresh_stamp_path(root: Path | None) -> Path | None:
    if root is None:
        return None
    return root / ".cartograph" / "refresh.json"


def write_refresh_stamp(root: Path, *, extra: dict | None = None) -> dict:
    payload = {"last_refresh": utc_now(), "repository": str(root)}
    if extra:
        payload.update(extra)
    path = root / ".cartograph" / "refresh.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def read_refresh_stamp(root: Path | None) -> dict | None:
    path = refresh_stamp_path(root)
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )


def refresh_repository(root: Path, *, pull: bool = True, reindex: bool = True, dry_run: bool = False) -> dict:
    """Pull, incremental re-index, history, and a refresh stamp for one repo."""
    steps = []
    if pull:
        steps.append(["git", "-C", str(root), "pull", "--ff-only"])
    if reindex:
        steps.append([sys.executable, "-m", "graphify", "update", str(root)])
    steps.append("history")
    steps.append("ann")
    steps.append("stamp")
    if dry_run:
        return {"dry_run": True, "repository": str(root), "steps": steps}
    notes = []
    if pull:
        pulled = _git(root, "pull", "--ff-only")
        notes.append({"pull": pulled.returncode, "stderr": (pulled.stderr or "")[-400:]})
    if reindex:
        from graphify.watch import _rebuild_code

        ok = _rebuild_code(root, incremental=True, block_on_lock=True)
        notes.append({"reindex": bool(ok)})
    from graphify.cartograph_history import write_history

    history = write_history(root)
    ann = {"skipped": True}
    try:
        from graphify.serve import _load_graph

        graph_path = root / "graphify-out" / "graph.json"
        if graph_path.is_file():
            from graphify.cartograph_ann import sync_index

            ann = sync_index(_load_graph(str(graph_path)), root)
    except Exception as exc:
        ann = {"skipped": True, "error": type(exc).__name__}
    stamp = write_refresh_stamp(root, extra={
        "commits_scanned": len(history.get("commits") or []),
        "ann_backend": ann.get("backend"),
    })
    return {"dry_run": False, "repository": str(root), "last_refresh": stamp["last_refresh"], "notes": notes, "ann": ann}


def refresh_workspace(roots: list[Path], *, pull: bool = True, dry_run: bool = False) -> dict:
    return {
        "repositories": [
            refresh_repository(root, pull=pull, dry_run=dry_run) for root in roots
        ]
    }


class Scheduler:
    """Fire ``job`` once each time ``tick`` crosses a cron boundary."""

    def __init__(self, expr: str, job):
        self.expr = expr
        self.job = job
        self.next_at = next_fire(expr, datetime.now(timezone.utc) - timedelta(minutes=1))

    def tick(self, now: datetime | None = None) -> bool:
        moment = now or datetime.now(timezone.utc)
        if moment < self.next_at:
            return False
        self.job()
        self.next_at = next_fire(self.expr, moment)
        return True


def start_scheduler(expr: str, roots: list[Path]) -> threading.Thread:
    def _loop() -> None:
        clock = Scheduler(expr, lambda: refresh_workspace(roots, pull=True, dry_run=False))
        while True:
            wait = (clock.next_at - datetime.now(timezone.utc)).total_seconds()
            time.sleep(max(1.0, min(wait, 60.0)))
            clock.tick()

    thread = threading.Thread(target=_loop, name="cartograph-refresh", daemon=True)
    thread.start()
    return thread
