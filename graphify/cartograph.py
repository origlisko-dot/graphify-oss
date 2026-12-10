# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Cartograph is a self-hosted MCP surface on the Apache-2.0 graphifyy engine
# (Copyright 2026 Safi Shamsi and the Graphify contributors; see NOTICE).
# Cartograph is not affiliated with Graphify Labs. Tool names match the hosted
# Graphify MCP surface so existing clients can point at a server you run.

"""Cartograph: hosted-style code-graph tools, memory, and workspaces.

The graph itself stays in graphifyy's tree-sitter extractors and NetworkX
``graph.json``. This module adds the tool contract a remote MCP client expects:
symbol lookup, call tracing, risk-ranked impact, linked tests, git-diff change
detection, and a small persistent memory store.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PRODUCT = "Cartograph"
STATIC_NOTE = (
    "Static graph-derived estimate, not a verdict. "
    "An empty caller list does not mean the symbol is unused; "
    "it means no call edge was indexed."
)
INSTRUCTIONS = (
    "Cartograph is a self-hosted code graph (unaffiliated with Graphify Labs) "
    "built on the graphifyy engine. Grep for literal strings; use the graph for "
    "structure. Question map: where is X defined -> graphify_find / graphify_node / "
    "search+fetch; who calls X -> graphify_callers; what does X call -> "
    "graphify_callees; how does A reach B -> graphify_trace or shortest_path; "
    "what breaks if X changes -> graphify_impact (include_risk) or impact_and_risk; "
    "which tests cover X -> graphify_tests_for; what did my uncommitted edit touch "
    "-> detect_changes; which files matter for a question -> graphify_rank_files "
    "or query_graph; notes about this repo -> recall / remember / memories_about. "
    "Pass repository_id when the workspace has more than one repo. Results are "
    "static analysis, not a review verdict."
)

CALL_RELS = frozenset({"calls", "indirect_call", "call"})
IMPORT_RELS = frozenset({
    "imports", "imports_from", "dynamic_import", "re_exports", "exports", "requires",
})
_CONF_WEIGHT = {"EXTRACTED": 1.0, "INFERRED": 0.7, "AMBIGUOUS": 0.4}

# Tools that answer about one repository and must not guess when several are registered.
REPO_SCOPED = frozenset({
    "graphify_find", "search", "fetch", "graphify_node", "graphify_rank_files",
    "graphify_callers", "graphify_callees", "graphify_trace", "graphify_file_neighbors",
    "graphify_imports_exports", "graphify_impact", "impact_and_risk", "graphify_tests_for",
    "graphify_expand", "graphify_find_seeds", "graphify_references", "graphify_render_subgraph",
    "detect_changes", "recall", "remember", "memories_about", "cartograph_check", "graphify_similar",
})
# Tools that still return a useful answer when graph.json is missing.
GRAPH_OPTIONAL = frozenset({
    "setup_status", "list_workspaces", "set_workspace", "list_repositories",
    "graphify_help", "remember", "recall", "memories_about",
})
LOCAL_ONLY_TOOLS = frozenset({
    "affected", "get_node", "get_section", "get_neighbors", "get_community",
    "god_nodes", "import_cycles", "list_prs", "get_pr_impact", "triage_prs",
})

_LINE_RE = re.compile(r"(\d+)")
_TOKEN_RE = re.compile(r"\w+")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _dump(payload: dict) -> str:
    payload.setdefault("product", PRODUCT)
    payload.setdefault("note", STATIC_NOTE)
    payload.setdefault("truncated", False)
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def cartograph_home() -> Path:
    raw = (os.environ.get("CARTOGRAPH_HOME") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cartograph"


def _registry_path() -> Path:
    return cartograph_home() / "registry.db"


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con


def _init_registry(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS workspaces (
            handle TEXT PRIMARY KEY,
            is_default INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS repositories (
            repository_id TEXT PRIMARY KEY,
            workspace TEXT NOT NULL,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            owner_name TEXT
        );
        """
    )


def repo_id_for(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


@functools.lru_cache(maxsize=32)
def git_owner_name(root: Path) -> str | None:
    try:
        url = subprocess.check_output(
            ["git", "-C", str(root), "remote", "get-url", "origin"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"[:/]([^/:]+)/([^/]+?)(?:\.git)?$", url)
    if not match:
        return None
    return f"{match.group(1)}/{match.group(2)}"


def _default_workspace(con: sqlite3.Connection) -> str:
    row = con.execute(
        "SELECT handle FROM workspaces WHERE is_default = 1 ORDER BY handle LIMIT 1"
    ).fetchone()
    if row:
        return str(row["handle"])
    row = con.execute("SELECT handle FROM workspaces ORDER BY handle LIMIT 1").fetchone()
    if row:
        return str(row["handle"])
    con.execute(
        "INSERT INTO workspaces (handle, is_default, created_at) VALUES (?, 1, ?)",
        ("default", _now()),
    )
    return "default"


def _implicit_repo(root: Path) -> dict[str, Any]:
    return {
        "repository_id": repo_id_for(root),
        "name": root.name or str(root),
        "path": str(root.resolve()),
        "owner_name": git_owner_name(root),
        "workspace": "default",
        "kind": "repo",
    }


def registered_repositories() -> list[dict[str, Any]]:
    path = _registry_path()
    if not path.exists():
        return []
    con = _connect(path)
    try:
        _init_registry(con)
        handle = _default_workspace(con)
        con.commit()
        rows = con.execute(
            """
            SELECT repository_id, workspace, name, path, owner_name
            FROM repositories WHERE workspace = ? ORDER BY name, path
            """,
            (handle,),
        ).fetchall()
    finally:
        con.close()
    out = []
    for row in rows:
        out.append({
            "repository_id": row["repository_id"],
            "workspace": row["workspace"],
            "name": row["name"],
            "path": row["path"],
            "owner_name": row["owner_name"],
            "kind": "repo",
        })
    return out


def known_repositories(default_root: Path | None) -> list[dict[str, Any]]:
    rows = registered_repositories()
    if default_root is None:
        return rows
    resolved = default_root.resolve()
    if not any(Path(row["path"]).resolve() == resolved for row in rows):
        rows = [_implicit_repo(resolved)] + rows
    return rows


def repository_required_message(default_root: Path | None) -> str | None:
    known = known_repositories(default_root)
    if len(known) <= 1:
        return None
    brief = [
        {"repository_id": row["repository_id"], "name": row["name"], "path": row["path"]}
        for row in known
    ]
    return _dump({
        "error": "repository_required",
        "resolved": None,
        "repositories": brief,
        "summary": (
            "This workspace has more than one repository. "
            "Pass repository_id (name, owner/name, id, or path)."
        ),
    })


def resolve_repository(
    repository_id: str,
    default_root: Path | None,
) -> tuple[str | None, str | None]:
    """Return ``(project_path, error_json)``.

    ``project_path is None`` with no error means the server's default graph.
    """
    rid = repository_id.strip()
    if not rid:
        return None, _dump({"error": "missing_repository", "summary": "repository_id is empty."})
    known = known_repositories(default_root)

    def _keys(row: dict) -> set[str]:
        path = str(Path(row["path"]).resolve())
        return {
            str(row.get("repository_id") or ""),
            str(row.get("name") or ""),
            str(row.get("owner_name") or ""),
            str(row.get("path") or ""),
            path,
        }

    hits = [row for row in known if rid in _keys(row)]
    if not hits and Path(rid).expanduser().is_dir():
        return str(Path(rid).expanduser().resolve()), None
    if len(hits) == 1:
        path = str(Path(hits[0]["path"]).resolve())
        if default_root is not None and Path(path) == default_root.resolve():
            return None, None
        return path, None
    if len(hits) > 1:
        return None, _dump({
            "error": "ambiguous",
            "resolved": None,
            "candidates": [
                {"repository_id": row["repository_id"], "name": row["name"], "path": row["path"]}
                for row in hits
            ],
            "summary": f"repository_id {rid!r} matches more than one repository.",
        })
    return None, _dump({
        "error": "unknown_repository",
        "resolved": None,
        "repository_id": rid,
        "known": [row["name"] for row in known],
        "summary": f"No repository matches {rid!r}.",
    })


def register_repositories(paths: list[str], workspace: str | None = None) -> list[dict]:
    saved = []
    con = _connect(_registry_path())
    try:
        _init_registry(con)
        handle = (workspace or "").strip() or _default_workspace(con)
        if not con.execute("SELECT 1 FROM workspaces WHERE handle = ?", (handle,)).fetchone():
            con.execute(
                "INSERT INTO workspaces (handle, is_default, created_at) VALUES (?, 0, ?)",
                (handle, _now()),
            )
        for raw in paths:
            root = Path(raw).expanduser().resolve()
            if not root.is_dir():
                continue
            con.execute(
                """
                INSERT INTO repositories (repository_id, workspace, name, path, owner_name)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name = excluded.name,
                    owner_name = excluded.owner_name,
                    workspace = excluded.workspace
                """,
                (repo_id_for(root), handle, root.name or str(root), str(root), git_owner_name(root)),
            )
            saved.append({"repository_id": repo_id_for(root), "name": root.name, "path": str(root)})
        con.commit()
    finally:
        con.close()
    return saved


def remove_repository(path_or_id: str) -> bool:
    path = _registry_path()
    if not path.exists():
        return False
    con = _connect(path)
    try:
        _init_registry(con)
        cur = con.execute(
            "DELETE FROM repositories WHERE repository_id = ? OR path = ? OR name = ?",
            (path_or_id, path_or_id, path_or_id),
        )
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def set_workspace(handle: str, make_default: bool = True) -> dict:
    handle = (handle or "").strip()
    if not handle or any(ch in handle for ch in "/\\\n") or len(handle) > 80:
        return {"error": "invalid_workspace", "summary": "Workspace handle must be a short name."}
    con = _connect(_registry_path())
    try:
        _init_registry(con)
        if make_default:
            con.execute("UPDATE workspaces SET is_default = 0")
        con.execute(
            """
            INSERT INTO workspaces (handle, is_default, created_at) VALUES (?, ?, ?)
            ON CONFLICT(handle) DO UPDATE SET is_default = excluded.is_default
            """,
            (handle, 1 if make_default else 0, _now()),
        )
        con.commit()
    finally:
        con.close()
    return {"workspace": handle, "make_default": bool(make_default), "summary": f"Active workspace is {handle}."}


def list_workspaces() -> dict:
    path = _registry_path()
    if not path.exists():
        return {
            "workspaces": [{"handle": "default", "is_default": True, "kind": "workspace"}],
            "active": "default",
            "summary": "No workspace has been saved yet. The implicit workspace is default.",
        }
    con = _connect(path)
    try:
        _init_registry(con)
        rows = con.execute(
            "SELECT handle, is_default FROM workspaces ORDER BY handle"
        ).fetchall()
    finally:
        con.close()
    if not rows:
        workspaces = [{"handle": "default", "is_default": True, "kind": "workspace"}]
        active = "default"
    else:
        workspaces = [
            {"handle": row["handle"], "is_default": bool(row["is_default"]), "kind": "workspace"}
            for row in rows
        ]
        active = next((item["handle"] for item in workspaces if item["is_default"]), workspaces[0]["handle"])
    return {
        "workspaces": workspaces,
        "active": active,
        "summary": f"Active workspace: {active}.",
    }


def _index_status(path: str, *, root: Path | None, graph_path: str | None, loaded: bool) -> str:
    resolved = Path(path).resolve()
    if loaded and root is not None and resolved == root.resolve() and graph_path and Path(graph_path).exists():
        return "ready"
    if (resolved / "graphify-out" / "graph.json").is_file():
        return "ready"
    return "missing"


def list_repositories_payload(
    *,
    root: Path | None,
    graph_path: str | None,
    loaded: bool,
) -> dict:
    rows = known_repositories(root)
    repos = []
    for row in rows:
        item = dict(row)
        item["index_status"] = _index_status(
            row["path"], root=root, graph_path=graph_path, loaded=loaded
        )
        repos.append(item)
    if len(repos) > 1:
        active = list_workspaces().get("active", "default")
        repos.append({
            "repository_id": active,
            "name": active,
            "path": None,
            "kind": "workspace",
            "index_status": "virtual",
            "summary": "Combined workspace graph. Omit repository_id to query every repo; pass one to stay inside a single graph.",
        })
    summary = f"{len([r for r in repos if r.get('kind') == 'repo'])} repository(ies)."
    return {"repositories": repos, "summary": summary}


# --- memory -----------------------------------------------------------------


def _memory_path(root: Path | None) -> Path:
    if root is not None:
        return root / ".cartograph" / "memory.db"
    return cartograph_home() / "memory.db"


def _init_memory(con: sqlite3.Connection) -> bool:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            status TEXT NOT NULL,
            tags TEXT NOT NULL,
            repo_id TEXT,
            session_id TEXT,
            occurred_at TEXT,
            created_at TEXT NOT NULL,
            kept_by TEXT,
            text_hash TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memory_anchors (
            memory_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            value TEXT NOT NULL,
            file_sha TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_memory_anchors_id ON memory_anchors(memory_id);
        """
    )
    try:
        version = int(con.execute("PRAGMA user_version").fetchone()[0])
    except (sqlite3.OperationalError, TypeError, ValueError):
        version = 0
    if version < 1:
        # Rebuild so camelCase and snake_case in older notes are split the same way as new ones.
        try:
            con.execute("DROP TABLE IF EXISTS memories_fts")
            con.execute(
                "CREATE VIRTUAL TABLE memories_fts USING fts5(memory_id UNINDEXED, text, tags, tokenize = 'porter unicode61')"
            )
        except sqlite3.OperationalError:
            return False
        from graphify.cartograph_text import expand_identifiers

        for row in con.execute("SELECT id, text, tags FROM memories"):
            try:
                tag_list = json.loads(row["tags"] or "[]")
            except json.JSONDecodeError:
                tag_list = []
            tag_text = " ".join(tag_list) if isinstance(tag_list, list) else ""
            con.execute(
                "INSERT INTO memories_fts (memory_id, text, tags) VALUES (?, ?, ?)",
                (row["id"], expand_identifiers(row["text"] or ""), tag_text),
            )
        con.execute("PRAGMA user_version = 1")
        con.commit()
        return True
    try:
        con.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(memory_id UNINDEXED, text, tags)"
        )
    except sqlite3.OperationalError:
        return False
    return True


def _file_sha(root: Path | None, rel: str) -> str | None:
    if root is None or not rel:
        return None
    path = (root / rel).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        digest.update(path.read_bytes())
    except OSError:
        return None
    return digest.hexdigest()


def _auto_anchors(text: str, graph) -> tuple[list[str], list[str]]:
    if graph is None or not text:
        return [], []
    files: set[str] = set()
    labels: set[str] = set()
    for _nid, data in graph.nodes(data=True):
        source = data.get("source_file")
        if source:
            files.add(str(source))
        label = str(data.get("label") or "").removesuffix("()")
        if len(label) >= 3:
            labels.add(label)
    paths = [path for path in sorted(files) if path in text][:20]
    symbols = []
    for label in sorted(labels):
        if re.search(rf"\b{re.escape(label)}\b", text):
            symbols.append(label)
        if len(symbols) >= 20:
            break
    return paths, symbols


def _parse_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, list):
        return [str(part).strip() for part in raw if str(part).strip()]
    return []


def remember(
    text: str,
    *,
    root: Path | None,
    graph=None,
    tags: Any = None,
    session_id: str | None = None,
    occurred_at: str | None = None,
    paths: list[str] | None = None,
    symbols: list[str] | None = None,
) -> dict:
    body = (text or "").strip()
    if not body:
        return {"error": "missing_text", "summary": "remember needs text."}
    auto_paths, auto_symbols = _auto_anchors(body, graph)
    path_vals = list(dict.fromkeys([*(paths or []), *auto_paths]))
    symbol_vals = list(dict.fromkeys([*(symbols or []), *auto_symbols]))
    memory_id = uuid.uuid4().hex
    tag_list = _parse_tags(tags)
    when = occurred_at or _now()
    con = _connect(_memory_path(root))
    try:
        has_fts = _init_memory(con)
        con.execute(
            """
            INSERT INTO memories (
                id, text, status, tags, repo_id, session_id, occurred_at, created_at, kept_by, text_hash
            ) VALUES (?, ?, 'suggested', ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                memory_id,
                body,
                json.dumps(tag_list),
                repo_id_for(root) if root is not None else None,
                session_id,
                when,
                _now(),
                hashlib.sha256(body.encode("utf-8")).hexdigest(),
            ),
        )
        for kind, values in (("path", path_vals), ("symbol", symbol_vals)):
            for value in values:
                sha = _file_sha(root, value) if kind == "path" else None
                con.execute(
                    "INSERT INTO memory_anchors (memory_id, kind, value, file_sha) VALUES (?, ?, ?, ?)",
                    (memory_id, kind, value, sha),
                )
        if has_fts:
            from graphify.cartograph_text import expand_identifiers

            con.execute(
                "INSERT INTO memories_fts (memory_id, text, tags) VALUES (?, ?, ?)",
                (memory_id, expand_identifiers(body), " ".join(tag_list)),
            )
        con.commit()
    finally:
        con.close()
    return {
        "id": memory_id,
        "status": "suggested",
        "anchors": {"paths": path_vals, "symbols": symbol_vals},
        "summary": (
            f"Saved memory {memory_id} as a suggestion. "
            f"Keep it with `cartograph memory keep {memory_id}`."
        ),
    }


def _set_status(memory_id: str, status: str, *, root: Path | None, kept_by: str | None = None) -> dict:
    path = _memory_path(root)
    if not path.exists():
        return {"error": "not_found", "summary": f"No memory store at {path}."}
    con = _connect(path)
    try:
        _init_memory(con)
        cur = con.execute(
            "UPDATE memories SET status = ?, kept_by = COALESCE(?, kept_by) WHERE id = ?",
            (status, kept_by, memory_id),
        )
        con.commit()
        if cur.rowcount == 0:
            return {"error": "not_found", "summary": f"No memory with id {memory_id}."}
    finally:
        con.close()
    return {"id": memory_id, "status": status, "summary": f"Memory {memory_id} is {status}."}


def keep_memory(memory_id: str, *, root: Path | None, kept_by: str | None = None) -> dict:
    return _set_status(memory_id, "kept", root=root, kept_by=kept_by or os.environ.get("USER") or "local")


def discard_memory(memory_id: str, *, root: Path | None) -> dict:
    return _set_status(memory_id, "discarded", root=root)


def _load_memories(con: sqlite3.Connection, ids: list[str] | None = None) -> list[dict]:
    if ids is None:
        rows = con.execute(
            "SELECT * FROM memories WHERE status != 'discarded' ORDER BY created_at DESC, id"
        ).fetchall()
    elif not ids:
        return []
    else:
        marks = ",".join("?" for _ in ids)
        rows = con.execute(
            f"SELECT * FROM memories WHERE id IN ({marks}) AND status != 'discarded'",
            ids,
        ).fetchall()
    out = []
    for row in rows:
        anchors = con.execute(
            "SELECT kind, value, file_sha FROM memory_anchors WHERE memory_id = ?",
            (row["id"],),
        ).fetchall()
        out.append({
            "id": row["id"],
            "text": row["text"],
            "status": row["status"],
            "tags": json.loads(row["tags"] or "[]"),
            "session_id": row["session_id"],
            "occurred_at": row["occurred_at"],
            "created_at": row["created_at"],
            "anchors": [
                {"kind": a["kind"], "value": a["value"], "file_sha": a["file_sha"]}
                for a in anchors
            ],
        })
    return out


def _stale(root: Path | None, anchors: list[dict]) -> bool:
    for anchor in anchors:
        if anchor["kind"] != "path" or not anchor.get("file_sha"):
            continue
        current = _file_sha(root, anchor["value"])
        if current and current != anchor["file_sha"]:
            return True
    return False


def _score_memory(memory: dict, query: str, paths: list[str], symbols: list[str]) -> float:
    from graphify.cartograph_text import query_tokens

    query_set = set(query_tokens(query))
    text_set = set(query_tokens(memory["text"]))
    overlap = (len(query_set & text_set) / len(query_set)) if query_set else 0.0
    anchor_paths = {a["value"] for a in memory["anchors"] if a["kind"] == "path"}
    anchor_symbols = {a["value"] for a in memory["anchors"] if a["kind"] == "symbol"}
    if paths and anchor_paths.intersection(paths):
        overlap += 0.35
    if symbols and anchor_symbols.intersection(symbols):
        overlap += 0.35
    if memory["status"] == "suggested":
        overlap *= 0.85
    return overlap


def _memory_ann_ids(con: sqlite3.Connection, memories: list[dict], query: str) -> list[str]:
    """Cosine order of memory texts. Empty when no embedding model is installed."""
    if not memories or not (query or "").strip():
        return []
    try:
        import numpy as np

        from graphify.cartograph_ann import _backend_name, load_embedder

        embedder = load_embedder()
        if embedder is None:
            return []
        model = _backend_name(embedder)
        existing = con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'memory_vec'"
        ).fetchone()
        if existing:
            columns = [row[1] for row in con.execute("PRAGMA table_info(memory_vec)")]
            if "model" not in columns:
                con.execute("DROP TABLE memory_vec")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_vec (
                id TEXT PRIMARY KEY,
                text_hash TEXT NOT NULL,
                dim INTEGER NOT NULL,
                model TEXT NOT NULL,
                vector BLOB NOT NULL
            )
            """
        )
        query_vec = np.asarray(embedder.embed([query])[0], dtype=np.float32)
        dim = int(query_vec.shape[0])
        vectors: list[np.ndarray | None] = []
        missing: list[tuple[int, dict, str]] = []
        for index, memory in enumerate(memories):
            digest = hashlib.sha256(memory["text"].encode("utf-8")).hexdigest()
            cached = con.execute(
                "SELECT text_hash, dim, model, vector FROM memory_vec WHERE id = ?",
                (memory["id"],),
            ).fetchone()
            if (
                cached
                and cached["text_hash"] == digest
                and int(cached["dim"]) == dim
                and cached["model"] == model
            ):
                vec = np.frombuffer(bytes(cached["vector"]), dtype=np.float32).copy()
                if vec.shape[0] == dim:
                    vectors.append(vec)
                    continue
            vectors.append(None)
            missing.append((index, memory, digest))
        if missing:
            embedded = embedder.embed([item[1]["text"] for item in missing])
            for cursor, (index, memory, digest) in enumerate(missing):
                vec = np.asarray(embedded[cursor], dtype=np.float32)
                vectors[index] = vec
                con.execute("DELETE FROM memory_vec WHERE id = ?", (memory["id"],))
                con.execute(
                    "INSERT INTO memory_vec (id, text_hash, dim, model, vector) VALUES (?, ?, ?, ?, ?)",
                    (memory["id"], digest, dim, model, vec.tobytes()),
                )
            con.commit()
        if any(vec is None for vec in vectors):
            return []
        matrix = np.vstack(vectors)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms
        query_norm = float(np.linalg.norm(query_vec) or 1.0)
        scores = matrix @ (query_vec / query_norm)
        order = np.argsort(-scores)
        return [memories[int(index)]["id"] for index in order[:50]]
    except Exception:
        return []


def recall(
    query: str,
    *,
    root: Path | None,
    paths: list[str] | None = None,
    symbols: list[str] | None = None,
    limit: int = 10,
) -> dict:
    path = _memory_path(root)
    if not path.exists():
        return {
            "memories": [],
            "summary": "Nothing remembered yet.",
            "resolved": None,
        }
    paths = paths or []
    symbols = symbols or []
    con = _connect(path)
    try:
        has_fts = _init_memory(con)
        ids: list[str] | None = None
        from graphify.cartograph_text import query_tokens

        tokens = query_tokens(query or "")
        if tokens and has_fts:
            match = " OR ".join(f'"{token}"' for token in tokens)
            try:
                ids = [
                    row["memory_id"]
                    for row in con.execute(
                        "SELECT memory_id FROM memories_fts WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT 50",
                        (match,),
                    ).fetchall()
                ]
            except sqlite3.OperationalError:
                ids = None
        # ANN ranks every kept note, not only the BM25 shortlist, then the two lists are fused.
        pool = _load_memories(con, None)
        ann_ids = _memory_ann_ids(con, pool, query or "")
        if ids is None:
            memories = pool
        else:
            wanted = set(ids) | set(ann_ids)
            memories = [memory for memory in pool if memory["id"] in wanted]
    finally:
        con.close()
    from graphify.cartograph_ann import rrf_fuse

    overlap_ids = [
        memory["id"]
        for memory in sorted(memories, key=lambda item: (-_score_memory(item, query or "", [], []), item["id"]))
    ]
    fused = dict(rrf_fuse(ids or [], overlap_ids, ann_ids, limit=max(limit, len(memories) or 1)))
    ranked = []
    for memory in memories:
        lexical = _score_memory(memory, query or "", paths, symbols)
        score = fused.get(memory["id"], 0.0) + max(0.0, lexical)
        if query and score <= 0 and ids is None:
            continue
        if query and ids is not None and score <= 0 and memory["id"] not in (ids or []):
            continue
        stale = _stale(root, memory["anchors"])
        ranked.append({
            "id": memory["id"],
            "text": memory["text"],
            "status": memory["status"],
            "unverified": memory["status"] == "suggested",
            "tags": memory["tags"],
            "score": round(score, 4),
            "stale": stale,
            "anchors": {
                "paths": [a["value"] for a in memory["anchors"] if a["kind"] == "path"],
                "symbols": [a["value"] for a in memory["anchors"] if a["kind"] == "symbol"],
            },
            "occurred_at": memory["occurred_at"],
        })
    ranked.sort(key=lambda item: (-item["score"], item["id"]))
    truncated = len(ranked) > limit
    chosen = ranked[:limit]
    if not chosen:
        summary = "Nothing remembered matches that query."
    else:
        summary = f"{len(chosen)} memory note(s)."
    return {"memories": chosen, "summary": summary, "truncated": truncated, "resolved": "exact" if chosen else None}


def memories_about(
    *,
    root: Path | None,
    path: str | None = None,
    symbol: str | None = None,
    limit: int = 20,
) -> dict:
    store = _memory_path(root)
    if not store.exists():
        return {"memories": [], "summary": "Nothing remembered yet.", "resolved": None}
    con = _connect(store)
    try:
        _init_memory(con)
        memories = _load_memories(con)
    finally:
        con.close()
    wanted_path = (path or "").strip()
    wanted_symbol = (symbol or "").strip().removesuffix("()")
    chosen = []
    for memory in memories:
        paths = [a["value"] for a in memory["anchors"] if a["kind"] == "path"]
        symbols = [a["value"].removesuffix("()") for a in memory["anchors"] if a["kind"] == "symbol"]
        path_hit = bool(wanted_path) and (
            wanted_path in paths or any(item.endswith(wanted_path) for item in paths)
        )
        symbol_hit = bool(wanted_symbol) and wanted_symbol in symbols
        text_hit = wanted_symbol and wanted_symbol in memory["text"]
        path_text = wanted_path and wanted_path in memory["text"]
        if path_hit or symbol_hit or text_hit or path_text:
            chosen.append({
                "id": memory["id"],
                "text": memory["text"],
                "status": memory["status"],
                "unverified": memory["status"] == "suggested",
                "stale": _stale(root, memory["anchors"]),
                "anchors": {"paths": paths, "symbols": symbols},
            })
    chosen = chosen[:limit]
    return {
        "memories": chosen,
        "summary": f"{len(chosen)} memory note(s) about this code." if chosen else "No memories anchored here.",
        "resolved": "exact" if chosen else None,
        "truncated": False,
    }


def list_memories(*, root: Path | None) -> list[dict]:
    path = _memory_path(root)
    if not path.exists():
        return []
    con = _connect(path)
    try:
        _init_memory(con)
        return _load_memories(con)
    finally:
        con.close()


# --- graph queries ----------------------------------------------------------


def _line(loc: Any) -> int | None:
    if loc is None:
        return None
    match = _LINE_RE.search(str(loc))
    return int(match.group(1)) if match else None


def _is_file_node(graph, nid: str) -> bool:
    data = graph.nodes[nid]
    if str(data.get("source_location") or "") != "L1":
        return False
    source = str(data.get("source_file") or "")
    if not source:
        return False
    label = str(data.get("label") or "")
    base = Path(source).name
    return label in {base, source} or label.endswith("/" + base)


def _node_brief(graph, nid: str) -> dict[str, Any]:
    data = graph.nodes[nid]
    return {
        "id": nid,
        "label": data.get("label", nid),
        "source_file": data.get("source_file") or "",
        "source_location": data.get("source_location") or "",
        "community": data.get("community"),
    }


def _confidence(data: dict) -> str:
    return str(data.get("confidence") or "EXTRACTED")


def _weight(data: dict) -> float:
    score = data.get("confidence_score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        return float(score)
    return _CONF_WEIGHT.get(_confidence(data), 0.5)


def _edge_dicts(graph, src: str, dst: str) -> list[dict]:
    from graphify.build import edge_datas

    return [dict(item) for item in edge_datas(graph, src, dst)]


def _incoming(graph, nid: str):
    sources = graph.predecessors(nid) if graph.is_directed() else graph.neighbors(nid)
    for src in sources:
        for data in _edge_dicts(graph, src, nid):
            yield src, data


def _outgoing(graph, nid: str):
    targets = graph.successors(nid) if graph.is_directed() else graph.neighbors(nid)
    for dst in targets:
        for data in _edge_dicts(graph, nid, dst):
            yield dst, data


def _call_ok(data: dict, include_unresolved: bool) -> bool:
    if str(data.get("relation") or "") not in CALL_RELS:
        return False
    if not include_unresolved and (_confidence(data) == "AMBIGUOUS" or data.get("unresolved")):
        return False
    return True


def _candidates(graph, ids: list[str]) -> list[dict]:
    return [_node_brief(graph, nid) for nid in ids]


def resolve_symbol(graph, symbol: str) -> dict:
    """Resolve a symbol the way the hosted tools do: exact, then refuse ties, then fuzzy."""
    raw = (symbol or "").strip()
    if not raw:
        return {"error": "missing_symbol", "resolved": None, "summary": "Provide a symbol, id, or path."}
    if raw in graph:
        return {"nid": raw, "resolved": "exact"}
    from graphify.serve import _find_node_tiers, _tier_refusal

    source_exact, exact, prefix, substring = _find_node_tiers(graph, raw)
    tier = source_exact or exact or prefix
    if tier:
        refusal = _tier_refusal(
            graph, raw, tier, file_query=bool(source_exact) and "::" not in raw
        )
        if refusal:
            return {
                "error": "ambiguous",
                "resolved": None,
                "candidates": _candidates(graph, tier),
                "summary": "That name matches more than one node. Pass a node id.",
            }
        kind = "exact" if (source_exact or exact) else "fuzzy"
        return {"nid": tier[0], "resolved": kind}
    fuzzy = _fuzzy_symbol(graph, raw)
    if fuzzy is not None:
        return fuzzy
    near = _candidates(graph, substring[:8])
    return {
        "error": "not_found",
        "resolved": None,
        "candidates": near,
        "summary": f"No node matching {raw!r}.",
    }


def _fuzzy_symbol(graph, symbol: str) -> dict | None:
    try:
        from rapidfuzz import fuzz
    except ImportError:
        return None
    scored: list[tuple[float, str, str]] = []
    folded = symbol.casefold()
    for nid, data in graph.nodes(data=True):
        label = str(data.get("label") or "")
        if not label or _is_file_node(graph, nid):
            continue
        bare = label.removesuffix("()")
        label_score = float(fuzz.WRatio(folded, bare.casefold()))
        doc = str(data.get("doc") or data.get("rationale") or "")
        doc_score = float(fuzz.WRatio(folded, doc.casefold())) if doc else 0.0
        if label_score >= doc_score:
            scored.append((label_score, nid, "fuzzy"))
        elif doc_score >= 80:
            scored.append((doc_score, nid, "semantic"))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    best, runner = scored[0], scored[1] if len(scored) > 1 else None
    if best[0] < 80:
        return None
    if runner is not None and runner[0] >= 80 and best[0] - runner[0] < 8:
        rivals = [nid for score, nid, _kind in scored if score >= best[0] - 8][:8]
        return {
            "error": "ambiguous",
            "resolved": None,
            "candidates": _candidates(graph, rivals),
            "summary": "Fuzzy match is ambiguous. Pass a node id.",
        }
    return {"nid": best[1], "resolved": best[2]}


def _read_body(root: Path | None, rel: str, line: int | None, *, max_lines: int = 40) -> str | None:
    if root is None or not rel or line is None:
        return None
    path = (root / rel).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > 1_000_000:
            return None
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    start = max(1, line)
    end = min(len(lines), start + max_lines - 1)
    return "\n".join(f"{start + offset}|{lines[start + offset - 1]}" for offset in range(end - start + 1))


def _symbol_from(arguments: dict) -> str:
    for key in ("symbol", "id", "node_id", "label", "target", "name", "query", "path", "node"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _bool_arg(arguments: dict, key: str, default: bool = False) -> bool:
    raw = arguments.get(key, default)
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _relation_filter(arguments: dict) -> set[str] | None:
    raw = arguments.get("relations") or arguments.get("relation_filter")
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    return {str(item).lower() for item in raw if str(item).strip()}


def _allows(relation: str, wanted: set[str] | None) -> bool:
    if not wanted:
        return True
    folded = relation.lower()
    return any(item in folded or folded in item for item in wanted)


def _is_test_node(graph, nid: str) -> bool:
    from graphify.paths import _is_test_path

    data = graph.nodes[nid]
    if data.get("is_test"):
        return True
    source = str(data.get("source_file") or "")
    if source and _is_test_path(source):
        return True
    label = str(data.get("label") or "")
    bare = label.removesuffix("()")
    return bare.startswith("test_") or bare.endswith("Test") or bare.endswith("Tests")


def _call_record(graph, other: str, data: dict, direction: str) -> dict:
    brief = _node_brief(graph, other)
    brief.update({
        "rel": data.get("relation") or "",
        "dir": direction,
        "confidence": _confidence(data),
        "confidence_score": _weight(data),
        "call_site": _call_site(data),
        "loc": brief.get("source_location") or "",
    })
    return brief


def _call_site(data: dict) -> str:
    source = str(data.get("source_file") or "")
    loc = str(data.get("source_location") or "")
    if source and loc:
        return f"{source}:{loc}"
    return loc or source


def _callers(graph, nid: str, *, include_unresolved: bool) -> list[dict]:
    rows = []
    for src, data in _incoming(graph, nid):
        if _call_ok(data, include_unresolved):
            rows.append(_call_record(graph, src, data, "in"))
    rows.sort(key=lambda item: (item.get("source_file") or "", item.get("label") or "", item["id"]))
    return rows


def _callees(graph, nid: str, *, include_unresolved: bool) -> list[dict]:
    rows = []
    for dst, data in _outgoing(graph, nid):
        if _call_ok(data, include_unresolved):
            rows.append(_call_record(graph, dst, data, "out"))
    rows.sort(key=lambda item: (item.get("source_file") or "", item.get("label") or "", item["id"]))
    return rows


def _tests_for_node(graph, nid: str) -> list[dict]:
    target = _node_brief(graph, nid)
    bare = str(target["label"]).removesuffix("()").casefold()
    found: dict[str, dict] = {}

    def _add(test_id: str, via: str) -> None:
        if test_id == nid or test_id in found:
            return
        if not _is_test_node(graph, test_id):
            return
        row = _node_brief(graph, test_id)
        row["via"] = via
        found[test_id] = row

    for src, data in _incoming(graph, nid):
        relation = str(data.get("relation") or "")
        if relation in CALL_RELS | IMPORT_RELS | {"references", "tests"}:
            _add(src, relation)
    source_file = str(target.get("source_file") or "")
    if source_file:
        for node_id, data in graph.nodes(data=True):
            if str(data.get("source_file") or "") == source_file and _is_file_node(graph, node_id):
                for src, edge in _incoming(graph, node_id):
                    if str(edge.get("relation") or "") in IMPORT_RELS | {"references"}:
                        _add(src, str(edge.get("relation") or "imports"))
    if bare:
        for node_id, data in graph.nodes(data=True):
            if not _is_test_node(graph, node_id):
                continue
            label = str(data.get("label") or "").removesuffix("()").casefold()
            if bare in label:
                _add(node_id, "name")
    rows = list(found.values())
    rows.sort(key=lambda item: (item.get("source_file") or "", item.get("label") or "", item["id"]))
    return rows


def _group_impact(records: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record.get("source_file") or "", []).append({
            "id": record["id"],
            "label": record.get("label"),
            "loc": record.get("loc") or record.get("source_location") or "",
            "call_site": record.get("call_site") or "",
            "rel": record.get("rel") or "",
            "dir": record.get("dir") or "",
            "confidence": record.get("confidence"),
        })
    files = []
    for src in sorted(grouped):
        nodes = sorted(grouped[src], key=lambda item: (item["loc"], item["label"] or "", item["id"]))
        files.append({"src": src, "nodes": nodes})
    return files


def _coverage_index(graph) -> dict:
    cached = graph.graph.get("_cartograph_coverage")
    if cached and cached[0] == graph.number_of_nodes():
        return cached[1]
    from graphify.paths import _is_test_path

    covered: set[str] = set()
    names: dict[str, list[str]] = {}
    labels: list[str] = []
    for nid, data in graph.nodes(data=True):
        source = str(data.get("source_file") or "")
        bare = str(data.get("label") or "").removesuffix("()").casefold()
        if source and not _is_file_node(graph, nid) and len(bare) >= 4:
            names.setdefault(source, []).append(bare)
        if _is_test_path(source) or _is_test_node(graph, nid):
            if bare:
                labels.append(bare)
            if source:
                covered.add(source)
            if graph.is_directed():
                for dst in graph.successors(nid):
                    other = graph.nodes[dst].get("source_file")
                    if other:
                        covered.add(str(other))
    blob = "\n".join(labels)
    payload = {"covered": covered, "names": names, "blob": blob}
    graph.graph["_cartograph_coverage"] = (graph.number_of_nodes(), payload)
    return payload


def _file_has_tests(graph, source_file: str) -> bool:
    if not source_file:
        return False
    from graphify.paths import _is_test_path

    if _is_test_path(source_file):
        return True
    index = _coverage_index(graph)
    if source_file in index["covered"]:
        return True
    blob = index["blob"]
    return any(name in blob for name in index["names"].get(source_file, ()))


def _risk(graph, inbound: list[dict]) -> dict:
    buckets: dict[str, dict] = {}
    for record in inbound:
        src = record.get("source_file") or ""
        bucket = buckets.setdefault(src, {"src": src, "score": 0.0, "n_nodes": 0, "ids": set()})
        bucket["score"] += float(record.get("confidence_score") or 0)
        bucket["ids"].add(record["id"])
    hotspots = []
    for src, bucket in buckets.items():
        if not src:
            continue
        from graphify.paths import _is_test_path

        has_tests = _is_test_path(src) or _file_has_tests(graph, src)
        hotspots.append({
            "src": src,
            "score": round(bucket["score"], 4),
            "n_nodes": len(bucket["ids"]),
            "has_tests": has_tests,
        })
    hotspots.sort(key=lambda item: (-item["score"], item["src"]))
    untested = [item["src"] for item in hotspots if not item["has_tests"]]
    return {"hotspot_files": hotspots, "untested_hotspots": untested}


def impact_for(
    graph,
    nid: str,
    *,
    include_risk: bool,
    include_unresolved: bool,
    depth: int,
) -> dict:
    inbound = _callers(graph, nid, include_unresolved=include_unresolved)
    outbound = _callees(graph, nid, include_unresolved=include_unresolved)
    seen = {nid}
    frontier = [item["id"] for item in inbound]
    for _level in range(1, depth):
        nxt = []
        for node_id in frontier:
            if node_id in seen:
                continue
            seen.add(node_id)
            more = _callers(graph, node_id, include_unresolved=include_unresolved)
            inbound.extend(more)
            nxt.extend(item["id"] for item in more)
        frontier = nxt
    # De-duplicate after the walk. Direct edges stay first.
    deduped: dict[tuple, dict] = {}
    for record in inbound:
        deduped.setdefault((record["id"], record.get("dir"), record.get("rel")), record)
    inbound = list(deduped.values())
    files = _group_impact(inbound + outbound)
    tests = _tests_for_node(graph, nid)
    payload: dict[str, Any] = {
        "resolved": "exact",
        "target": _node_brief(graph, nid),
        "files": files,
        "tests": tests,
        "summary": (
            f"{len(inbound)} direct caller(s), {len(outbound)} callee(s), {len(tests)} linked test(s)."
        ),
    }
    if include_risk:
        payload.update(_risk(graph, inbound))
        payload["summary"] += (
            f" {len(payload['untested_hotspots'])} untested hotspot file(s)."
        )
    return payload


def _file_matches(stored: str, query: str, root: Path | None = None) -> bool:
    """True when a graph ``source_file`` and a repo-relative path name the same file.

    Full extracts store repo-relative paths. A direct extractor call can leave
    them absolute. Both should hit the same git diff entry.
    """
    if not stored or not query:
        return False
    left = stored.replace("\\", "/")
    right = query.replace("\\", "/")
    if left == right or left.endswith("/" + right) or right.endswith("/" + left):
        return True
    if root is None:
        return False
    try:
        stored_path = Path(stored)
        query_path = Path(query)
        if not stored_path.is_absolute():
            stored_path = root / stored_path
        if not query_path.is_absolute():
            query_path = root / query_path
        return stored_path.resolve() == query_path.resolve()
    except OSError:
        return False


def _spans(graph, source_file: str, root: Path | None = None) -> list[tuple[int, int, str]]:
    points = []
    for nid, data in graph.nodes(data=True):
        if not _file_matches(str(data.get("source_file") or ""), source_file, root) or _is_file_node(graph, nid):
            continue
        line = _line(data.get("source_location"))
        if line is not None:
            points.append((line, nid))
    points.sort(key=lambda item: (item[0], item[1]))
    spans = []
    for index, (line, nid) in enumerate(points):
        end = points[index + 1][0] - 1 if index + 1 < len(points) else line + 10000
        if end < line:
            end = line
        spans.append((line, end, nid))
    return spans


def _changed_lines(root: Path, base: str | None) -> tuple[dict[str, set[int] | None], str | None]:
    """Map repo-relative paths to changed line numbers. ``None`` means the whole file."""
    try:
        if base:
            diff = subprocess.check_output(
                ["git", "-C", str(root), "diff", "-U0", "--no-color", base],
                text=True,
                stderr=subprocess.PIPE,
                timeout=30,
            )
        else:
            diff = subprocess.check_output(
                ["git", "-C", str(root), "diff", "-U0", "--no-color", "HEAD"],
                text=True,
                stderr=subprocess.PIPE,
                timeout=30,
            )
        untracked = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
            text=True,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except FileNotFoundError:
        return {}, "git is not installed."
    except subprocess.CalledProcessError as exc:
        message = (exc.stderr or "").strip() or "git diff failed."
        return {}, message
    changed: dict[str, set[int] | None] = {}
    current: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
            if current == "/dev/null":
                current = None
            else:
                changed.setdefault(current, set())
            continue
        if line.startswith("@@") and current:
            match = re.search(r"\+(\d+)(?:,(\d+))?", line)
            if not match:
                continue
            start = int(match.group(1))
            count = int(match.group(2) or "1")
            bucket = changed.setdefault(current, set())
            if bucket is None:
                continue
            if count == 0:
                bucket.add(start)
            else:
                bucket.update(range(start, start + count))
    for rel in untracked.splitlines():
        rel = rel.strip()
        if rel:
            changed[rel] = None
    return changed, None


def detect_changes(graph, root: Path | None, *, base: str | None, include_risk: bool) -> dict:
    if root is None:
        return {"error": "no_repository", "summary": "No repository root is available for git diff."}
    changed, error = _changed_lines(root, base)
    if error:
        return {"error": "git_failed", "summary": error}
    symbols = []
    seen: set[str] = set()
    for rel, lines in sorted(changed.items()):
        for start, end, nid in _spans(graph, rel, root):
            if lines is None or any(start <= line <= end for line in lines):
                if nid in seen:
                    continue
                seen.add(nid)
                brief = _node_brief(graph, nid)
                brief["span"] = [start, end]
                symbols.append(brief)
    impacts = []
    for brief in symbols:
        piece = impact_for(
            graph, brief["id"], include_risk=False, include_unresolved=False, depth=1
        )
        impacts.append({"symbol": brief, "files": piece["files"]})
    payload: dict[str, Any] = {
        "changed_files": sorted(changed),
        "changed_symbols": symbols,
        "impact": impacts,
        "resolved": "exact",
        "summary": (
            f"{len(changed)} changed file(s), {len(symbols)} symbol(s) overlapping the diff."
        ),
    }
    if include_risk:
        caller_rows: list[dict] = []
        for brief in symbols:
            caller_rows.extend(_callers(graph, brief["id"], include_unresolved=False))
        payload.update(_risk(graph, caller_rows))
    return payload


def _fragment_hits(graph, fragment: str) -> list[dict]:
    needle = fragment.casefold()
    hits = []
    for nid, data in graph.nodes(data=True):
        label = str(data.get("label") or "")
        source = str(data.get("source_file") or "")
        if needle in label.casefold() or needle in source.casefold() or needle in nid.casefold():
            row = _node_brief(graph, nid)
            row["match"] = "exact" if label.casefold().removesuffix("()") == needle else "fragment"
            hits.append(row)
    hits.sort(key=lambda item: (item["match"] != "exact", item.get("source_file") or "", item["id"]))
    return hits


def _neighbors_payload(graph, nid: str, wanted: set[str] | None) -> dict:
    inbound = []
    outbound = []
    for src, data in _incoming(graph, nid):
        if _allows(str(data.get("relation") or ""), wanted):
            inbound.append(_call_record(graph, src, data, "in"))
    for dst, data in _outgoing(graph, nid):
        if _allows(str(data.get("relation") or ""), wanted):
            outbound.append(_call_record(graph, dst, data, "out"))
    return {"inbound": inbound, "outbound": outbound}


def _expand(graph, nid: str, depth: int, wanted: set[str] | None) -> dict:
    seen = {nid}
    edges = []
    frontier = [nid]
    for _level in range(max(0, depth)):
        nxt = []
        for node_id in frontier:
            for src, data in list(_incoming(graph, node_id)):
                relation = str(data.get("relation") or "")
                if not _allows(relation, wanted):
                    continue
                edges.append({"source": src, "target": node_id, "relation": relation, "dir": "in"})
                if src not in seen:
                    seen.add(src)
                    nxt.append(src)
            for dst, data in list(_outgoing(graph, node_id)):
                relation = str(data.get("relation") or "")
                if not _allows(relation, wanted):
                    continue
                edges.append({"source": node_id, "target": dst, "relation": relation, "dir": "out"})
                if dst not in seen:
                    seen.add(dst)
                    nxt.append(dst)
        frontier = nxt
    nodes = [_node_brief(graph, node_id) for node_id in sorted(seen)]
    return {"nodes": nodes, "edges": edges}


def _mermaid(graph, node_ids: list[str], edges: list[dict]) -> str:
    def mid(nid: str) -> str:
        token = re.sub(r"[^0-9A-Za-z_]", "_", nid)
        if not token or token[0].isdigit():
            token = "n_" + token
        return token[:48]

    lines = ["graph LR"]
    for nid in node_ids:
        label = str(graph.nodes[nid].get("label") or nid).replace('"', "'")
        lines.append(f'  {mid(nid)}["{label}"]')
    seen = set()
    for edge in edges:
        key = (edge["source"], edge["target"], edge.get("relation"))
        if key in seen:
            continue
        seen.add(key)
        rel = str(edge.get("relation") or "").replace('"', "'")
        lines.append(f"  {mid(edge['source'])} -->|{rel}| {mid(edge['target'])}")
    return "\n".join(lines)


def _rank_files(graph, question: str) -> list[dict]:
    from graphify.serve import _query_terms, _score_nodes

    terms = _query_terms(question)
    scored = _score_nodes(graph, terms) if terms else []
    by_file: dict[str, dict] = {}
    degrees = dict(graph.degree())
    for score, nid in scored:
        if score <= 0:
            continue
        source = str(graph.nodes[nid].get("source_file") or "")
        if not source:
            continue
        bucket = by_file.setdefault(source, {"src": source, "score": 0.0, "symbols": []})
        bucket["score"] += float(score)
        bucket["score"] += min(degrees.get(nid, 0), 50) * 0.01
        if len(bucket["symbols"]) < 8:
            bucket["symbols"].append(graph.nodes[nid].get("label", nid))
    folded = question.casefold()
    for source, bucket in by_file.items():
        if Path(source).name.casefold() in folded or source.casefold() in folded:
            bucket["score"] += 1.0
    ranked = sorted(by_file.values(), key=lambda item: (-item["score"], item["src"]))
    for index, item in enumerate(ranked, start=1):
        item["rank"] = index
        item["score"] = round(item["score"], 4)
    return ranked


def _seeds(graph, question: str, limit: int = 8) -> list[dict]:
    from graphify.serve import _query_terms, _score_nodes

    terms = _query_terms(question)
    if not terms:
        return []
    rows = []
    for score, nid in _score_nodes(graph, terms)[:limit]:
        if score <= 0:
            break
        brief = _node_brief(graph, nid)
        brief["score"] = round(float(score), 4)
        rows.append(brief)
    return rows


def _help(topic: str) -> dict:
    topic = (topic or "tools").strip().lower()
    pages = {
        "setup": (
            "Index a repo with `graphify extract .` (writes graphify-out/graph.json), "
            "then run `cartograph serve` or `graphify-mcp`. "
            "For a shared server: `cartograph serve --transport http --api-key \"$KEY\"`. "
            "Bind past localhost only with an API key. OAuth is not implemented; use the bearer key."
        ),
        "plan": (
            "Cartograph answers structural questions from the indexed graph. "
            "It does not review pull requests or prove correctness. "
            "Use graphify_impact for a static blast radius and detect_changes for uncommitted edits."
        ),
        "repositories": (
            "One server graph is the default repository. "
            "Register more with `cartograph repos add <path>` or `cartograph serve --repo <path>`. "
            "Group them with set_workspace. When more than one repo is registered, pass repository_id "
            "(directory name, owner/name, id, or path). Graphs live at <repo>/graphify-out/graph.json."
        ),
        "tools": (
            "graphify_find and search locate symbols by name fragment; fetch and graphify_node return "
            "the definition and neighbors. graphify_callers / graphify_callees / graphify_trace follow "
            "call edges. shortest_path connects any two nodes. graphify_impact and impact_and_risk "
            "list direct callers and callees; include_risk ranks hotspot files by those edges and "
            "marks files with no linked test. graphify_tests_for uses call, import, and name links. "
            "detect_changes maps `git diff` onto symbols. recall / remember / memories_about are the "
            "repo memory. query_graph, graph_stats, get_node, and affected keep working."
        ),
        "troubleshooting": (
            "If a tool says the graph is missing, run `graphify extract .` in the repo. "
            "If a name is ambiguous, call again with the node id from candidates. "
            "Empty callers means no indexed call edge, not that the symbol is unused. "
            "Memory notes start as suggestions until `cartograph memory keep <id>`. "
            "HTTP 401 means the bearer key or X-API-Key does not match --api-key."
        ),
    }
    if topic not in pages:
        return {
            "error": "unknown_topic",
            "topics": sorted(pages),
            "summary": "topic must be setup, plan, repositories, tools, or troubleshooting.",
        }
    return {"topic": topic, "help": pages[topic], "summary": pages[topic]}


def graph_stats_json(graph, n_communities: int, root: Path | None = None) -> str:
    from graphify.cartograph_schedule import read_refresh_stamp

    confs = [_confidence(data) for _s, _t, data in graph.edges(data=True)]
    total = len(confs) or 1
    files: set[str] = set()
    for _nid, data in graph.nodes(data=True):
        source = data.get("source_file")
        if source:
            files.add(str(source))
    languages: dict[str, int] = {}
    for source in files:
        ext = Path(source).suffix.lower() or "(none)"
        languages[ext] = languages.get(ext, 0) + 1
    return _dump({
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "communities": n_communities,
        "languages": languages,
        "index_status": "ready",
        "confidence": {
            "EXTRACTED": confs.count("EXTRACTED"),
            "INFERRED": confs.count("INFERRED"),
            "AMBIGUOUS": confs.count("AMBIGUOUS"),
        },
        "confidence_pct": {
            "EXTRACTED": round(confs.count("EXTRACTED") / total * 100),
            "INFERRED": round(confs.count("INFERRED") / total * 100),
            "AMBIGUOUS": round(confs.count("AMBIGUOUS") / total * 100),
        },
        "summary": f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges.",
        "last_refresh": (read_refresh_stamp(root) or {}).get("last_refresh"),
    })


def _require_graph(graph) -> dict | None:
    if graph is None:
        return {
            "error": "graph_missing",
            "ready": False,
            "resolved": None,
            "summary": "No graph is loaded. Run `graphify extract .` in the repository.",
            "next_step": "graphify extract .",
        }
    return None


def _limit_arg(arguments: dict) -> int:
    try:
        return max(1, min(int(arguments.get("limit") or 10), 50))
    except (TypeError, ValueError):
        return 10


def _budget(arguments: dict, default: int = 2000) -> int:
    raw = arguments.get("token_budget", arguments.get("budget", default))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, min(value, 20000))


def _cap(payload: dict, arguments: dict) -> dict:
    raw = json.dumps(payload)
    # Rough token ceiling: 4 characters per token.
    if len(raw) <= _budget(arguments) * 4:
        return payload
    for key in ("body", "edges", "files", "memories", "nodes"):
        if isinstance(payload.get(key), list) and len(payload[key]) > 5:
            payload[key] = payload[key][:5]
    if isinstance(payload.get("mermaid"), str) and len(payload["mermaid"]) > 2000:
        payload["mermaid"] = payload["mermaid"][:2000]
    payload["truncated"] = True
    payload["summary"] = (payload.get("summary") or "") + " Output truncated to the token budget."
    return payload


def _dispatch_impl(
    name: str,
    arguments: dict,
    graph,
    *,
    graph_path: str | None,
    root: Path | None,
    loaded: bool,
) -> str:
    arguments = arguments or {}
    if name == "setup_status":
        ready = bool(loaded and graph is not None)
        nodes = graph.number_of_nodes() if ready else 0
        edges = graph.number_of_edges() if ready else 0
        from graphify.cartograph_schedule import read_refresh_stamp

        stamp = read_refresh_stamp(root)
        return _dump({
            "ready": ready,
            "graph_path": graph_path,
            "repository": str(root) if root else None,
            "nodes": nodes,
            "edges": edges,
            "last_refresh": None if stamp is None else stamp.get("last_refresh"),
            "next_step": None if ready else "graphify extract .",
            "summary": "Graph is loaded." if ready else "Graph is not loaded yet.",
            "auth": "API key, or OAuth 2.1 with PKCE when the server is started with --oauth.",
        })
    if name == "graphify_help":
        return _dump(_help(str(arguments.get("topic") or "tools")))
    if name == "list_workspaces":
        return _dump(list_workspaces())
    if name == "set_workspace":
        make_default = True if "make_default" not in arguments else _bool_arg(arguments, "make_default", True)
        return _dump(set_workspace(str(arguments.get("handle") or ""), make_default))
    if name == "list_repositories":
        return _dump(list_repositories_payload(root=root, graph_path=graph_path, loaded=loaded))
    if name == "remember":
        return _dump(_cap(remember(
            str(arguments.get("text") or ""),
            root=root,
            graph=graph,
            tags=arguments.get("tags"),
            session_id=arguments.get("session_id"),
            occurred_at=arguments.get("occurred_at"),
            paths=_as_str_list(arguments.get("paths")),
            symbols=_as_str_list(arguments.get("symbols")),
        ), arguments))
    if name == "recall":
        return _dump(_cap(recall(
            str(arguments.get("query") or ""),
            root=root,
            paths=_as_str_list(arguments.get("paths")),
            symbols=_as_str_list(arguments.get("symbols")),
            limit=_limit_arg(arguments),
        ), arguments))
    if name == "memories_about":
        return _dump(memories_about(
            root=root,
            path=arguments.get("path") or arguments.get("source_file"),
            symbol=arguments.get("symbol") or arguments.get("name"),
        ))

    missing = _require_graph(graph)
    if missing:
        return _dump(missing)

    if name == "graphify_find" or name == "search":
        fragment = str(arguments.get("query") or arguments.get("name") or arguments.get("fragment") or "").strip()
        if not fragment:
            return _dump({"error": "missing_query", "summary": "Provide a name fragment."})
        mode = arguments.get("mode")
        if mode not in {"ann", "bm25", "hybrid", "hybrid_rerank"}:
            mode = None
        if _bool_arg(arguments, "semantic", False) or mode:
            from graphify.cartograph_ann import semantic_hits

            hits, backend = semantic_hits(graph, fragment, root=root, mode=mode)
            resolved = "semantic" if hits else None
            for hit in hits:
                hit["backend"] = backend
        else:
            hits = _fragment_hits(graph, fragment)
            resolved = "exact" if any(hit["match"] == "exact" for hit in hits) else ("fuzzy" if hits else None)
            if not hits:
                fuzzy = _fuzzy_symbol(graph, fragment)
                if fuzzy and fuzzy.get("nid"):
                    hits = [_node_brief(graph, fuzzy["nid"])]
                    hits[0]["match"] = fuzzy["resolved"]
                    resolved = fuzzy["resolved"]
                elif fuzzy and fuzzy.get("error") == "ambiguous":
                    return _dump(fuzzy)
        payload = {
            "matches": hits[:50],
            "ids": [hit["id"] for hit in hits[:50]],
            "resolved": resolved,
            "truncated": len(hits) > 50,
            "summary": f"{min(len(hits), 50)} match(es) for {fragment!r}.",
        }
        if not hits:
            payload["error"] = "not_found"
            payload["summary"] = f"No symbol contains {fragment!r}."
        return _dump(_cap(payload, arguments))

    if name == "fetch" or name == "graphify_node":
        resolved = resolve_symbol(graph, _symbol_from(arguments))
        if resolved.get("error"):
            return _dump(resolved)
        nid = resolved["nid"]
        brief = _node_brief(graph, nid)
        body = _read_body(root, str(brief.get("source_file") or ""), _line(brief.get("source_location")))
        neighbors = _neighbors_payload(graph, nid, None)
        return _dump(_cap({
            "resolved": resolved["resolved"],
            "node": brief,
            "body": body,
            "neighbors": neighbors,
            "summary": f"{brief.get('label')} ({brief.get('source_file')} {brief.get('source_location')})",
        }, arguments))

    if name == "graphify_rank_files":
        question = str(arguments.get("question") or arguments.get("query") or "").strip()
        if not question:
            return _dump({"error": "missing_question", "summary": "Provide a question."})
        ranked = _rank_files(graph, question)
        return _dump(_cap({
            "files": [{"src": item["src"], "score": item["score"], "rank": item["rank"], "symbols": item["symbols"]} for item in ranked[:30]],
            "resolved": "exact" if ranked else None,
            "summary": f"{min(len(ranked), 30)} file(s) ranked for the question.",
            "truncated": len(ranked) > 30,
        }, arguments))

    if name == "graphify_find_seeds":
        question = str(arguments.get("question") or "").strip()
        seeds = _seeds(graph, question)
        return _dump({
            "seeds": seeds,
            "resolved": "exact" if seeds else None,
            "summary": f"{len(seeds)} seed node(s).",
        })

    if name in {"graphify_callers", "graphify_callees", "graphify_references", "graphify_tests_for", "graphify_impact", "impact_and_risk", "graphify_expand"}:
        resolved = resolve_symbol(graph, _symbol_from(arguments))
        if resolved.get("error"):
            return _dump(resolved)
        nid = resolved["nid"]
        include_unresolved = _bool_arg(arguments, "include_unresolved", False)
        if name == "graphify_callers":
            rows = _callers(graph, nid, include_unresolved=include_unresolved)
            return _dump(_cap({
                "resolved": resolved["resolved"],
                "target": _node_brief(graph, nid),
                "callers": rows,
                "summary": f"{len(rows)} caller(s).",
            }, arguments))
        if name == "graphify_callees":
            rows = _callees(graph, nid, include_unresolved=include_unresolved)
            return _dump(_cap({
                "resolved": resolved["resolved"],
                "target": _node_brief(graph, nid),
                "callees": rows,
                "summary": f"{len(rows)} callee(s).",
            }, arguments))
        if name == "graphify_references":
            rows = []
            for src, data in _incoming(graph, nid):
                rows.append(_call_record(graph, src, data, "in"))
            rows.sort(key=lambda item: (item.get("rel") or "", item["id"]))
            return _dump(_cap({
                "resolved": resolved["resolved"],
                "target": _node_brief(graph, nid),
                "references": rows,
                "summary": f"{len(rows)} inbound edge(s).",
            }, arguments))
        if name == "graphify_tests_for":
            rows = _tests_for_node(graph, nid)
            return _dump({
                "resolved": resolved["resolved"],
                "target": _node_brief(graph, nid),
                "tests": rows,
                "summary": f"{len(rows)} linked test(s).",
            })
        if name == "graphify_expand":
            try:
                depth = int(arguments.get("depth") or 1)
            except (TypeError, ValueError):
                return _dump({"error": "bad_depth", "summary": "depth must be an integer."})
            depth = max(1, min(depth, 6))
            expanded = _expand(graph, nid, depth, _relation_filter(arguments))
            return _dump(_cap({
                "resolved": resolved["resolved"],
                "root": _node_brief(graph, nid),
                **expanded,
                "summary": f"{len(expanded['nodes'])} node(s) within depth {depth}.",
            }, arguments))
        include_risk = name == "impact_and_risk" or _bool_arg(arguments, "include_risk", False)
        try:
            depth = int(arguments.get("depth") or 1)
        except (TypeError, ValueError):
            return _dump({"error": "bad_depth", "summary": "depth must be an integer."})
        depth = max(1, min(depth, 3))
        payload = impact_for(
            graph, nid,
            include_risk=include_risk,
            include_unresolved=include_unresolved,
            depth=depth,
        )
        payload["resolved"] = resolved["resolved"]
        if include_risk:
            _apply_history_risk(payload, root)
        return _dump(_cap(payload, arguments))

    if name == "graphify_trace":
        src_raw = str(arguments.get("src") or arguments.get("source") or "").strip()
        tgt_raw = str(arguments.get("tgt") or arguments.get("target") or "").strip()
        src = resolve_symbol(graph, src_raw)
        tgt = resolve_symbol(graph, tgt_raw)
        if src.get("error"):
            src["summary"] = "Source: " + str(src.get("summary") or src["error"])
            return _dump(src)
        if tgt.get("error"):
            tgt["summary"] = "Target: " + str(tgt.get("summary") or tgt["error"])
            return _dump(tgt)
        import networkx as nx

        view = nx.DiGraph()
        for u, v, data in graph.edges(data=True):
            if _call_ok(data, _bool_arg(arguments, "include_unresolved", False)):
                view.add_edge(u, v, relation=data.get("relation") or "calls")
        paths = []
        if src["nid"] in view and tgt["nid"] in view:
            try:
                for path in nx.all_simple_paths(view, src["nid"], tgt["nid"], cutoff=6):
                    paths.append([_node_brief(graph, nid) for nid in path])
                    if len(paths) >= 8:
                        break
            except nx.NetworkXError:
                paths = []
        return _dump({
            "resolved": {"src": src["resolved"], "tgt": tgt["resolved"]},
            "paths": paths,
            "truncated": len(paths) >= 8,
            "summary": f"{len(paths)} directed call path(s).",
        })

    if name == "graphify_file_neighbors":
        rel = str(arguments.get("path") or arguments.get("file") or "").strip()
        if not rel:
            return _dump({"error": "missing_path", "summary": "Provide a file path."})
        symbols = [
            _node_brief(graph, nid)
            for nid, data in graph.nodes(data=True)
            if _file_matches(str(data.get("source_file") or ""), rel, root) and not _is_file_node(graph, nid)
        ]
        symbols.sort(key=lambda item: (str(item.get("source_location") or ""), item["id"]))
        neighbor_files: dict[str, dict] = {}
        file_nodes = [
            nid for nid, data in graph.nodes(data=True)
            if _file_matches(str(data.get("source_file") or ""), rel, root)
        ]
        for nid in file_nodes:
            for src, data in _incoming(graph, nid):
                other = str(graph.nodes[src].get("source_file") or "")
                if other and not _file_matches(other, rel, root):
                    neighbor_files.setdefault(other, {"src": other, "dir": "in", "relations": set()})
                    neighbor_files[other]["relations"].add(str(data.get("relation") or ""))
            for dst, data in _outgoing(graph, nid):
                other = str(graph.nodes[dst].get("source_file") or "")
                if other and not _file_matches(other, rel, root):
                    bucket = neighbor_files.setdefault(other, {"src": other, "dir": "out", "relations": set()})
                    if bucket["dir"] == "in":
                        bucket["dir"] = "both"
                    bucket["relations"].add(str(data.get("relation") or ""))
        neighbors = []
        for item in sorted(neighbor_files.values(), key=lambda row: row["src"]):
            neighbors.append({
                "src": item["src"],
                "dir": item["dir"],
                "relations": sorted(rel_name for rel_name in item["relations"] if rel_name),
            })
        return _dump({
            "path": rel,
            "symbols": symbols,
            "neighbor_files": neighbors,
            "resolved": "exact" if symbols or neighbors else None,
            "summary": f"{len(symbols)} symbol(s) in {rel}, {len(neighbors)} neighbor file(s).",
        })

    if name == "graphify_imports_exports":
        rel = str(arguments.get("path") or arguments.get("file") or "").strip()
        if not rel:
            return _dump({"error": "missing_path", "summary": "Provide a file path."})
        rows = []
        for u, v, data in graph.edges(data=True):
            relation = str(data.get("relation") or "")
            if relation not in IMPORT_RELS:
                continue
            src_file = str(graph.nodes[u].get("source_file") or "")
            dst_file = str(graph.nodes[v].get("source_file") or "")
            src_hit = _file_matches(src_file, rel, root)
            dst_hit = _file_matches(dst_file, rel, root)
            if not src_hit and not dst_hit:
                continue
            direction = "out" if src_hit else "in"
            rows.append({
                "source": u,
                "target": v,
                "source_file": src_file,
                "target_file": dst_file,
                "relation": relation,
                "dir": direction,
                "confidence": _confidence(data),
                "call_site": _call_site(data),
            })
        rows.sort(key=lambda item: (item["dir"], item["relation"], item["source"], item["target"]))
        return _dump({
            "path": rel,
            "edges": rows,
            "resolved": "exact" if rows else None,
            "summary": f"{len(rows)} import/export edge(s) for {rel}.",
        })

    if name == "graphify_render_subgraph":
        fmt = str(arguments.get("format") or "mermaid").lower()
        node_ids: list[str] = []
        raw_nodes = arguments.get("nodes")
        if isinstance(raw_nodes, list) and raw_nodes:
            for item in raw_nodes:
                resolved = resolve_symbol(graph, str(item))
                if resolved.get("nid"):
                    node_ids.append(resolved["nid"])
        else:
            question = str(arguments.get("query") or arguments.get("question") or "").strip()
            if not question:
                return _dump({"error": "missing_query", "summary": "Provide nodes or a query."})
            seeds = _seeds(graph, question, limit=6)
            node_ids = [row["id"] for row in seeds]
        if not node_ids:
            return _dump({"error": "not_found", "resolved": None, "summary": "Nothing to render."})
        expanded_ids = set(node_ids)
        edges = []
        for nid in list(node_ids):
            piece = _expand(graph, nid, 1, _relation_filter(arguments))
            for edge in piece["edges"]:
                if edge["source"] in expanded_ids or edge["target"] in expanded_ids:
                    edges.append(edge)
                    expanded_ids.add(edge["source"])
                    expanded_ids.add(edge["target"])
        ordered = sorted(expanded_ids)
        if fmt == "json":
            return _dump(_cap({
                "nodes": [_node_brief(graph, nid) for nid in ordered],
                "edges": edges,
                "format": "json",
                "resolved": "exact",
                "summary": f"Subgraph with {len(ordered)} node(s).",
            }, arguments))
        diagram = _mermaid(graph, ordered, edges)
        return _dump({
            "format": "mermaid",
            "mermaid": diagram,
            "resolved": "exact",
            "summary": f"Mermaid subgraph with {len(ordered)} node(s).",
        })

    if name == "detect_changes":
        include_risk = _bool_arg(arguments, "include_risk", True)
        base = arguments.get("base")
        base = str(base).strip() if isinstance(base, str) and base.strip() else None
        return _dump(_cap(detect_changes(graph, root, base=base, include_risk=include_risk), arguments))

    if name == "graphify_similar":
        from graphify.cartograph_ann import similar_nodes

        resolved = resolve_symbol(graph, _symbol_from(arguments))
        if resolved.get("error"):
            return _dump(resolved)
        hits, backend = similar_nodes(graph, resolved["nid"], root=root)
        return _dump({
            "resolved": resolved["resolved"],
            "target": _node_brief(graph, resolved["nid"]),
            "similar": hits,
            "backend": backend,
            "summary": f"{len(hits)} similar node(s) via {backend}.",
        })

    if name == "cartograph_check":
        from graphify.cartograph_rules import check_graph

        return _dump(check_graph(graph, root))

    return _dump({"error": "unknown_tool", "summary": f"Unknown tool {name}."})


def dispatch(
    name: str,
    arguments: dict,
    graph,
    *,
    graph_path: str | None,
    root: Path | None,
    loaded: bool,
) -> str:
    import time as _time

    started = _time.perf_counter()
    text = _dispatch_impl(
        name, arguments, graph, graph_path=graph_path, root=root, loaded=loaded,
    )
    try:
        from graphify.cartograph_activity import record_tool_call

        record_tool_call(name, arguments, text, (_time.perf_counter() - started) * 1000)
    except Exception:
        pass
    return text


def _apply_history_risk(payload: dict, root: Path | None) -> None:
    from graphify.cartograph_history import file_signal, read_history

    history = read_history(root)
    if not history:
        return
    for item in payload.get("hotspot_files") or []:
        signal = file_signal(history, str(item.get("src") or ""))
        item["churn"] = signal["churn"]
        item["owner"] = signal["owner"]
        item["co_change"] = signal["co_change"]
        if signal["churn"]:
            item["score"] = round(float(item.get("score") or 0) * (1 + signal["churn"] / 40.0), 4)


def _as_str_list(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    return None


def hosted_tool_specs() -> list[dict]:
    def spec(name: str, description: str, properties: dict, required: list[str] | None = None, *, read_only: bool = True) -> dict:
        return {
            "name": name,
            "description": description,
            "read_only": read_only,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        }

    symbol = {"type": "string", "description": "Symbol label, qualified name, or node id."}
    path = {"type": "string", "description": "Repository-relative source path."}
    repo = {"type": "string", "description": "Repository name, owner/name, id, or path. Optional when only one repo is registered."}
    budget = {"type": "integer", "description": "Approximate output token budget."}
    return [
        spec("setup_status", "Report whether a code graph is loaded and the next setup command.", {}),
        spec("list_workspaces", "List Cartograph workspaces and which one is active.", {}),
        spec(
            "set_workspace",
            "Switch the active workspace. Creates the workspace if needed.",
            {"handle": {"type": "string"}, "make_default": {"type": "boolean", "default": True}},
            ["handle"],
            read_only=False,
        ),
        spec("list_repositories", "List repositories in the active workspace and whether each is indexed.", {}),
        spec(
            "graphify_help",
            "Explain Cartograph setup, repositories, tools, or troubleshooting.",
            {"topic": {"type": "string", "enum": ["setup", "plan", "repositories", "tools", "troubleshooting"], "default": "tools"}},
        ),
        spec("graphify_find", "Find symbols by name. semantic=true fuses BM25 over the indexed symbol text with an ANN embedding index.", {"name": symbol, "query": {"type": "string"}, "semantic": {"type": "boolean", "default": False}, "repository_id": repo, "token_budget": budget}),
        spec("search", "Search symbols and return their ids. Pair with fetch.", {"query": {"type": "string"}, "repository_id": repo}, ["query"]),
        spec("fetch", "Return one symbol's definition and immediate neighbors by id.", {"id": {"type": "string"}, "repository_id": repo}, ["id"]),
        spec("graphify_node", "Return a symbol's definition, source snippet, and immediate neighbors. Refuses ambiguous names.", {"symbol": symbol, "repository_id": repo, "token_budget": budget}, ["symbol"]),
        spec("graphify_rank_files", "Rank source files for a question. Does not return file bodies.", {"question": {"type": "string"}, "repository_id": repo}, ["question"]),
        spec("graphify_callers", "List resolved callers of a symbol (incoming call edges).", {"symbol": symbol, "include_unresolved": {"type": "boolean", "default": False}, "repository_id": repo}, ["symbol"]),
        spec("graphify_callees", "List symbols a symbol calls (outgoing call edges).", {"symbol": symbol, "include_unresolved": {"type": "boolean", "default": False}, "repository_id": repo}, ["symbol"]),
        spec("graphify_trace", "Directed call paths from src to tgt.", {"src": {"type": "string"}, "tgt": {"type": "string"}, "include_unresolved": {"type": "boolean"}, "repository_id": repo}, ["src", "tgt"]),
        spec("graphify_file_neighbors", "Symbols defined in a file and the files linked to it.", {"path": path, "repository_id": repo}, ["path"]),
        spec("graphify_imports_exports", "Import and export edges touching a file.", {"path": path, "repository_id": repo}, ["path"]),
        spec(
            "graphify_impact",
            "Direct callers and callees of a symbol, grouped by file. include_risk ranks hotspot files and untested hotspots.",
            {
                "target": symbol,
                "include_risk": {"type": "boolean", "default": False},
                "include_unresolved": {"type": "boolean", "default": False},
                "depth": {"type": "integer", "default": 1, "description": "1 is direct callers only; 2 or 3 walks further callers."},
                "repository_id": repo,
                "token_budget": budget,
            },
            ["target"],
        ),
        spec("impact_and_risk", "graphify_impact with risk ranking always on.", {"target": symbol, "repository_id": repo, "depth": {"type": "integer", "default": 1}}, ["target"]),
        spec("graphify_tests_for", "Tests linked to a symbol by call, import, or test-name convention.", {"symbol": symbol, "repository_id": repo}, ["symbol"]),
        spec("graphify_expand", "Neighborhood around a node.", {"node": symbol, "depth": {"type": "integer", "default": 1}, "relations": {"type": "array", "items": {"type": "string"}}, "repository_id": repo}, ["node"]),
        spec("graphify_find_seeds", "Seed nodes for a natural-language question.", {"question": {"type": "string"}, "repository_id": repo}, ["question"]),
        spec("graphify_references", "Every inbound edge to a symbol, any relation.", {"symbol": symbol, "repository_id": repo}, ["symbol"]),
        spec(
            "graphify_render_subgraph",
            "Render a subgraph as mermaid or JSON.",
            {
                "nodes": {"type": "array", "items": {"type": "string"}},
                "query": {"type": "string"},
                "format": {"type": "string", "enum": ["mermaid", "json"], "default": "mermaid"},
                "repository_id": repo,
            },
        ),
        spec("recall", "Rank kept and suggested repository memories for a query. Suggested notes are unverified.", {"query": {"type": "string"}, "paths": {"type": "array", "items": {"type": "string"}}, "symbols": {"type": "array", "items": {"type": "string"}}, "repository_id": repo}),
        spec("memories_about", "Memories anchored to a file path or symbol.", {"path": path, "symbol": symbol, "repository_id": repo}),
        spec(
            "remember",
            "Store a repository note as a suggestion until someone keeps it.",
            {
                "text": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "session_id": {"type": "string"},
                "occurred_at": {"type": "string"},
                "repository_id": repo,
            },
            ["text"],
            read_only=False,
        ),
        spec(
            "detect_changes",
            "Map uncommitted git changes (or a base ref) to symbols and their callers.",
            {"base": {"type": "string", "description": "Git ref to diff against. Omit for uncommitted changes versus HEAD."}, "include_risk": {"type": "boolean", "default": True}, "repository_id": repo},
        ),
        spec(
            "graphify_similar",
            "Find nodes with similar embeddings to a symbol. Uses the ANN index when a model is installed, otherwise trigram vectors.",
            {"symbol": symbol, "repository_id": repo},
            ["symbol"],
        ),
        spec(
            "cartograph_check",
            "Check architecture boundary rules, import cycles, and dead-code candidates.",
            {"repository_id": repo},
        ),
    ]


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(_cli_help())
        return
    command, rest = argv[0], argv[1:]
    if command == "serve":
        rest = list(rest)
        if "--from-remote" in rest:
            index = rest.index("--from-remote")
            spec = rest[index + 1]
            rest = rest[:index] + rest[index + 2:]
            from graphify.cartograph_remote import fetch_remote_graph

            graph = fetch_remote_graph(spec)
            rest = ["--graph", str(graph), *rest]
        from graphify.serve import _main
        _main(rest)
        return
    if command == "help":
        print(_dump(_help(rest[0] if rest else "tools")))
        return
    if command == "repos":
        _cli_repos(rest)
        return
    if command == "workspace":
        _cli_workspace(rest)
        return
    if command == "memory":
        _cli_memory(rest)
        return
    if command == "install":
        _cli_install(rest)
        return
    if command == "refresh":
        _cli_refresh(rest)
        return
    if command == "check":
        _cli_check(rest)
        return
    if command == "pr-impact":
        _cli_pr(rest)
        return
    if command == "benchmark":
        from graphify.cartograph_search import benchmark

        size = int(rest[0]) if rest else 2000
        print(json.dumps(benchmark(size), indent=2))
        return
    if command == "watch":
        from graphify.watch import watch

        watch(Path(rest[0] if rest else "."))
        return
    print(_cli_help())
    raise SystemExit(2)


def _cli_help() -> str:
    return """\
Cartograph — self-hosted code graph for MCP clients.
Unaffiliated with Graphify Labs. Engine: graphifyy (Apache-2.0).

  cartograph serve [--transport stdio|http] [--api-key KEY] [--oauth] [--schedule] [--from-remote SPEC]
  cartograph install claude|cursor|codex|all [--repo PATH]
  cartograph refresh [--dry-run] [--out DIR] [--repo PATH]
  cartograph check [--repo PATH]
  cartograph pr-impact FILE [FILE ...] [--repo PATH]
  cartograph benchmark [N]
  cartograph watch [PATH]
  cartograph repos list|add PATH|remove PATH
  cartograph workspace list|use HANDLE
  cartograph memory add TEXT [--repo PATH]
  cartograph memory list|keep ID|discard ID|recall QUERY [--repo PATH]
  cartograph help [setup|plan|repositories|tools|troubleshooting]

The graphify and graphify-mcp commands keep working.
Index first: graphify extract .
"""


def _cli_repo(rest: list[str]) -> tuple[Path, list[str]]:
    if "--repo" in rest:
        index = rest.index("--repo")
        root = Path(rest[index + 1]).resolve()
        rest = rest[:index] + rest[index + 2:]
        return root, rest
    return Path.cwd(), rest


def _cli_repos(rest: list[str]) -> None:
    if not rest or rest[0] == "list":
        print(json.dumps(registered_repositories(), indent=2))
        return
    if rest[0] == "add" and len(rest) >= 2:
        print(json.dumps(register_repositories(rest[1:]), indent=2))
        return
    if rest[0] == "remove" and len(rest) == 2:
        print(json.dumps({"removed": remove_repository(rest[1])}))
        return
    print(_cli_help())
    raise SystemExit(2)


def _cli_workspace(rest: list[str]) -> None:
    if not rest or rest[0] == "list":
        print(json.dumps(list_workspaces(), indent=2))
        return
    if rest[0] == "use" and len(rest) == 2:
        print(json.dumps(set_workspace(rest[1], True), indent=2))
        return
    print(_cli_help())
    raise SystemExit(2)


def _cli_install(rest: list[str]) -> None:
    from graphify.cartograph_install import install_clients

    root, rest = _cli_repo(rest)
    clients = rest or ["all"]
    if clients == ["all"]:
        clients = ["claude", "cursor", "codex"]
    graph = root / "graphify-out" / "graph.json"
    print(json.dumps({"wrote": install_clients(root, graph, clients)}, indent=2))


def _cli_refresh(rest: list[str]) -> None:
    from graphify.cartograph_console import export_static
    from graphify.cartograph_schedule import refresh_repository

    root, rest = _cli_repo(rest)
    dry = "--dry-run" in rest
    out = None
    if "--out" in rest:
        out = Path(rest[rest.index("--out") + 1])
    result = refresh_repository(root, pull="--no-pull" not in rest, reindex=True, dry_run=dry)
    if not dry and out is not None:
        from graphify.serve import _load_graph

        graph_path = root / "graphify-out" / "graph.json"
        graph = _load_graph(str(graph_path)) if graph_path.is_file() else None
        if graph is not None:
            from graphify.cartograph_history import read_history

            export_static(graph, root, out, history=read_history(root))
            result["exported"] = str(out)
    print(json.dumps(result, indent=2))


def _cli_check(rest: list[str]) -> None:
    from graphify.cartograph_rules import check_graph
    from graphify.serve import _load_graph

    root, _rest = _cli_repo(rest)
    graph_path = root / "graphify-out" / "graph.json"
    graph = _load_graph(str(graph_path)) if graph_path.is_file() else None
    report = check_graph(graph, root)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


def _cli_pr(rest: list[str]) -> None:
    from graphify.cartograph_ci import impact_markdown
    from graphify.serve import _load_graph

    root, files = _cli_repo(rest)
    graph_path = root / "graphify-out" / "graph.json"
    graph = _load_graph(str(graph_path)) if graph_path.is_file() else None
    print(impact_markdown(graph, [item for item in files if not item.startswith("-")], root=root))


def _cli_memory(rest: list[str]) -> None:
    root, rest = _cli_repo(rest)
    if not rest:
        print(_cli_help())
        raise SystemExit(2)
    action = rest[0]
    if action == "add" and len(rest) >= 2:
        print(json.dumps(remember(" ".join(rest[1:]), root=root), indent=2))
        return
    if action == "list":
        print(json.dumps(list_memories(root=root), indent=2))
        return
    if action == "keep" and len(rest) == 2:
        print(json.dumps(keep_memory(rest[1], root=root), indent=2))
        return
    if action == "discard" and len(rest) == 2:
        print(json.dumps(discard_memory(rest[1], root=root), indent=2))
        return
    if action == "recall" and len(rest) >= 2:
        print(json.dumps(recall(" ".join(rest[1:]), root=root), indent=2))
        return
    print(_cli_help())
    raise SystemExit(2)


if __name__ == "__main__":
    main()
