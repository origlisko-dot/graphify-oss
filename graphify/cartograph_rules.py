# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Architecture rules, import cycles, and dead-code candidates.

Rules live in ``.cartograph/rules.json``:

    {"forbid": [{"name": "app-not-legacy", "source_glob": "app/**", "target_glob": "legacy/**"}]}

A forbid rule matches an import-like edge whose endpoints match those globs.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

IMPORT_RELS = {"imports", "imports_from", "dynamic_import", "re_exports", "exports", "requires"}
CALL_RELS = {"calls", "indirect_call", "call"}


def load_rules(root: Path | None) -> dict:
    if root is None:
        return {"forbid": []}
    path = root / ".cartograph" / "rules.json"
    if not path.is_file():
        return {"forbid": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"forbid": []}
    if not isinstance(data, dict):
        return {"forbid": []}
    data.setdefault("forbid", [])
    return data


def _match(pattern: str, path: str) -> bool:
    path = path.replace("\\", "/")
    pattern = pattern.replace("\\", "/")
    return fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path.split("/")[-1], pattern)


def _edge_attr_list(graph, src: str, dst: str) -> list[dict]:
    raw = graph[src][dst]
    if isinstance(raw, dict) and "relation" not in raw and raw and all(isinstance(v, dict) for v in raw.values()):
        return [dict(item) for item in raw.values()]
    if isinstance(raw, dict):
        return [raw]
    return []


def layer_violations(graph, rules: dict) -> list[dict]:
    found = []
    if graph is None:
        return found
    for src, dst, data in graph.edges(data=True):
        if str(data.get("relation") or "") not in IMPORT_RELS:
            continue
        src_file = str(graph.nodes[src].get("source_file") or "")
        dst_file = str(graph.nodes[dst].get("source_file") or "")
        for rule in rules.get("forbid") or []:
            source_glob = str(rule.get("source_glob") or "")
            target_glob = str(rule.get("target_glob") or "")
            if source_glob and target_glob and _match(source_glob, src_file) and _match(target_glob, dst_file):
                found.append({
                    "rule": rule.get("name") or f"{source_glob} -> {target_glob}",
                    "source": src_file,
                    "target": dst_file,
                    "relation": data.get("relation"),
                    "source_id": src,
                    "target_id": dst,
                })
    return found


def dead_code_candidates(graph, *, limit: int = 30) -> list[dict]:
    from graphify.cartograph import _is_file_node, _is_test_node

    rows = []
    if graph is None:
        return rows
    for nid, data in graph.nodes(data=True):
        label = str(data.get("label") or "")
        if not label.endswith("()"):
            continue
        if _is_file_node(graph, nid) or _is_test_node(graph, nid):
            continue
        if label.lower().removesuffix("()") in {"main", "cli", "app"}:
            continue
        callers = False
        preds = graph.predecessors(nid) if graph.is_directed() else graph.neighbors(nid)
        for pred in preds:
            for item in _edge_attr_list(graph, pred, nid):
                if str(item.get("relation") or "") in CALL_RELS:
                    callers = True
                    break
            if callers:
                break
        if callers:
            continue
        rows.append({
            "id": nid,
            "label": label,
            "source_file": data.get("source_file") or "",
            "why": "No indexed caller. An empty caller list is not proof the symbol is unused.",
        })
    rows.sort(key=lambda item: (item["source_file"], item["label"], item["id"]))
    return rows[:limit]


def violation_files(graph, root: Path | None) -> set[str]:
    return {row["source"] for row in layer_violations(graph, load_rules(root)) if row.get("source")}


def check_graph(graph, root: Path | None) -> dict:
    from graphify.analyze import find_import_cycles

    rules = load_rules(root)
    cycles = find_import_cycles(graph, max_cycle_length=6, top_n=20) if graph is not None else []
    violations = layer_violations(graph, rules)
    dead = dead_code_candidates(graph)
    return {
        "ok": not violations and not cycles,
        "violations": violations,
        "cycles": cycles,
        "dead_code": dead,
        "rules": len(rules.get("forbid") or []),
        "summary": (
            f"{len(violations)} boundary violation(s), {len(cycles)} import cycle(s), "
            f"{len(dead)} dead-code candidate(s)."
        ),
    }
