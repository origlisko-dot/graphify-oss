# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Write MCP client config for Claude Code, Cursor, and Codex.

Project-local files are the default so a repo can carry its own server entry.
Existing Cartograph blocks are replaced; other servers are left in place.
"""

from __future__ import annotations

import json
from pathlib import Path

_CODEX_START = "# cartograph-start"
_CODEX_END = "# cartograph-end"


def _stdio_entry(graph: Path) -> dict:
    return {
        "command": "graphify-mcp",
        "args": ["--graph", str(graph)],
    }


def _merge_mcp_json(path: Path, entry: dict) -> None:
    data = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    servers = data.get("mcpServers") if isinstance(data.get("mcpServers"), dict) else {}
    servers["cartograph"] = entry
    data["mcpServers"] = servers
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _codex_block(graph: Path) -> str:
    return (
        f"{_CODEX_START}\n"
        "[mcp_servers.cartograph]\n"
        'command = "graphify-mcp"\n'
        f'args = ["--graph", "{graph}"]\n'
        f"{_CODEX_END}\n"
    )


def _merge_codex(path: Path, graph: Path) -> None:
    block = _codex_block(graph)
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    if _CODEX_START in existing and _CODEX_END in existing:
        pre, rest = existing.split(_CODEX_START, 1)
        _old, post = rest.split(_CODEX_END, 1)
        text = pre.rstrip() + "\n\n" + block + post.lstrip("\n")
    else:
        text = existing
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\n" + block
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def install_clients(project: Path, graph: Path, clients: list[str]) -> list[str]:
    written = []
    entry = _stdio_entry(graph.resolve())
    for client in clients:
        name = client.strip().lower()
        if name in {"claude", "claude-code"}:
            path = project / ".mcp.json"
            _merge_mcp_json(path, entry)
            written.append(str(path))
        elif name == "cursor":
            path = project / ".cursor" / "mcp.json"
            _merge_mcp_json(path, entry)
            written.append(str(path))
        elif name == "codex":
            path = project / ".codex" / "config.toml"
            _merge_codex(path, graph.resolve())
            written.append(str(path))
        else:
            raise ValueError(f"unknown client {client!r}")
    return written
