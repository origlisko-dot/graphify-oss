# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""What the connected agent is doing, as a local session log and a live stream.

Tool arguments are redacted before they are stored. Set CARTOGRAPH_ACTIVITY=0
to stop recording. The console subscribes to the in-process fan-out.
"""

from __future__ import annotations

import contextvars
import json
import os
import queue
import re
import threading
import time
from pathlib import Path

session_id: contextvars.ContextVar[str] = contextvars.ContextVar("cartograph_session", default="local")

_SECRET_KEY = re.compile(r"(api[_-]?key|token|secret|password|authorization|code_verifier|refresh_token)", re.I)
_SECRET_VALUE = re.compile(
    r"(?i)(sk-[a-z0-9]{8,}|ghp_[a-z0-9]{8,}|github_pat_[a-z0-9_]{8,}|xox[baprs]-[a-z0-9-]{8,}|bearer\s+\S+)"
)

_MEMORY_TOOLS = frozenset({"recall", "remember", "memories_about"})
_IMPACT_TOOLS = frozenset({"graphify_impact", "impact_and_risk", "detect_changes", "affected"})


def tool_kind(name: str) -> str:
    """Color class for the city: cyan memory, amber impact, violet for every other call."""
    if name in _MEMORY_TOOLS:
        return "memory"
    if name in _IMPACT_TOOLS:
        return "impact"
    return "call"


_PHRASES = {
    "graphify_callers": "tracing callers of {symbol}",
    "graphify_callees": "tracing callees of {symbol}",
    "graphify_impact": "computing impact of {target}",
    "impact_and_risk": "computing impact and risk of {target}",
    "recall": "recalling memory about {query}",
    "remember": "writing a memory",
    "memories_about": "reading memories about {symbol}",
    "graphify_trace": "tracing a path from {src} to {tgt}",
    "graphify_find": "searching the map for {name}",
    "search": "searching the map for {query}",
    "detect_changes": "mapping uncommitted edits onto the graph",
    "graphify_node": "opening {symbol}",
    "fetch": "fetching {id}",
    "cartograph_check": "checking architecture rules",
    "query_graph": "asking the graph {question}",
    "graphify_tests_for": "finding tests for {symbol}",
    "graphify_rank_files": "ranking files for {question}",
}


class ActivityHub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: list[queue.Queue] = []

    def publish(self, event: dict) -> None:
        with self._lock:
            subs = list(self._subs)
        for sub in subs:
            try:
                sub.put_nowait(event)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue:
        sub: queue.Queue = queue.Queue(maxsize=200)
        with self._lock:
            self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: queue.Queue) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)


HUB = ActivityHub()


def recording_enabled() -> bool:
    return os.environ.get("CARTOGRAPH_ACTIVITY", "1").strip().lower() not in {"0", "false", "off", "no"}


def redact(value):
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            if _SECRET_KEY.search(str(key)):
                cleaned[key] = "[redacted]"
            else:
                cleaned[key] = redact(item)
        return cleaned
    if isinstance(value, list):
        return [redact(item) for item in value[:30]]
    if isinstance(value, str):
        return _SECRET_VALUE.sub("[redacted]", value)[:500]
    return value


def _phrase(name: str, arguments: dict) -> str:
    template = _PHRASES.get(name, "calling {name}")
    fields = {key: arguments.get(key) or "?" for key in (
        "target", "symbol", "query", "name", "src", "tgt", "question", "id", "path",
    )}
    fields["name"] = arguments.get("name") or arguments.get("query") or name
    try:
        text = template.format(**fields)
    except Exception:
        text = f"calling {name}"
    return text


def _node_ids(payload) -> list[str]:
    found: list[str] = []

    def walk(node) -> None:
        if len(found) >= 40:
            return
        if isinstance(node, dict):
            ident = node.get("id")
            if isinstance(ident, str) and ident not in found and node.get("label"):
                found.append(ident)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node[:40]:
                walk(item)

    walk(payload)
    return found


def _log_path() -> Path:
    from graphify.cartograph import cartograph_home

    return cartograph_home() / "activity" / "sessions.jsonl"


def record_tool_call(name: str, arguments: dict, result_text: str, duration_ms: float) -> dict | None:
    if not recording_enabled():
        return None
    safe_args = redact(arguments or {})
    summary = ""
    payload = None
    try:
        payload = json.loads(result_text) if result_text and result_text.lstrip().startswith("{") else None
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        summary = str(payload.get("summary") or payload.get("error") or "")[:240]
    else:
        summary = (result_text or "").strip().splitlines()[0][:240] if result_text else ""
    summary = redact(summary)
    event = {
        "t": time.time(),
        "session": session_id.get(),
        "tool": name,
        "phrase": _phrase(name, safe_args if isinstance(safe_args, dict) else {}),
        "arguments": safe_args,
        "duration_ms": round(duration_ms, 1),
        "summary": summary,
        "node_ids": _node_ids(payload) if isinstance(payload, dict) else [],
        "kind": tool_kind(name),
        "memory": name in _MEMORY_TOOLS,
        "memory_write": name == "remember",
    }
    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
    HUB.publish(event)
    return event


def read_events(limit: int = 200) -> list[dict]:
    path = _log_path()
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def session_report(limit: int = 400) -> dict:
    if not recording_enabled():
        return {"enabled": False, "sessions": [], "summary": "Activity recording is off."}
    events = read_events(limit)
    grouped: dict[str, list[dict]] = {}
    for event in events:
        grouped.setdefault(str(event.get("session") or "local"), []).append(event)
    sessions = []
    for sid, rows in grouped.items():
        tools: dict[str, int] = {}
        for row in rows:
            tools[row.get("tool") or "?"] = tools.get(row.get("tool") or "?", 0) + 1
        written = sum(1 for row in rows if row.get("memory_write"))
        read = sum(1 for row in rows if row.get("memory") and not row.get("memory_write"))
        top = ", ".join(f"{count} {name}" for name, count in sorted(tools.items(), key=lambda item: -item[1])[:4])
        sessions.append({
            "session": sid,
            "calls": len(rows),
            "tools": tools,
            "memories_read": read,
            "memories_written": written,
            "summary": f"{len(rows)} tool calls ({top}). Memories read {read}, written {written}.",
            "events": rows[-40:],
        })
    sessions.sort(key=lambda item: item["session"])
    return {"enabled": True, "sessions": sessions, "summary": f"{len(events)} recorded tool calls."}
