# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Merge every graph in the active workspace into one queryable graph.

Node ids are prefixed with the repository name so two repos can define the
same symbol. When a label is unique in each of two repos, callers of either
copy gain an INFERRED cross-repo call edge. Queries can then omit
repository_id and still see callers, impact, and traces that span repos.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import networkx as nx

_MIN_LABEL = 8


def _bare(label: str) -> str:
    return str(label or "").strip().removesuffix("()").casefold()


def merge_graphs(parts: list[tuple[str, nx.Graph]]) -> tuple[nx.Graph, dict[int, list[str]]]:
    merged = nx.DiGraph()
    merged.graph["workspace_merge"] = True
    communities: dict[int, list[str]] = {}
    for index, (repo, graph) in enumerate(parts):
        offset = index * 100_000
        for nid, data in graph.nodes(data=True):
            new_id = f"{repo}::{nid}"
            attrs = dict(data)
            attrs["repository"] = repo
            attrs["origin_id"] = nid
            cid = attrs.get("community")
            if isinstance(cid, int) and not isinstance(cid, bool):
                attrs["community"] = offset + cid
                communities.setdefault(attrs["community"], []).append(new_id)
            merged.add_node(new_id, **attrs)
        for src, dst, data in graph.edges(data=True):
            merged.add_edge(f"{repo}::{src}", f"{repo}::{dst}", **dict(data))
    _link_unique_symbols(merged)
    return merged, communities


def _link_unique_symbols(graph: nx.Graph) -> None:
    by_label: dict[str, list[str]] = defaultdict(list)
    for nid, data in graph.nodes(data=True):
        label = str(data.get("label") or "")
        if len(_bare(label)) < _MIN_LABEL:
            continue
        if str(data.get("source_location") or "") == "L1" and label.endswith(".py"):
            continue
        by_label[label].append(nid)
    aliases: list[tuple[str, str]] = []
    for label, nids in by_label.items():
        repos = {str(graph.nodes[nid].get("repository") or "") for nid in nids}
        if len(nids) == len(repos) == 2:
            aliases.append((nids[0], nids[1]))
    for left, right in aliases:
        _bridge(graph, left, right)
        _bridge(graph, right, left)


def _bridge(graph: nx.Graph, source: str, target: str) -> None:
    """Copy incoming call edges onto the symbol in the other repository."""
    preds = list(graph.predecessors(source)) if graph.is_directed() else list(graph.neighbors(source))
    for pred in preds:
        if str(graph.nodes[pred].get("repository") or "") == str(graph.nodes[target].get("repository") or ""):
            continue
        for data in _edge_datas(graph, pred, source):
            if str(data.get("relation") or "") not in {"calls", "indirect_call", "call"}:
                continue
            if graph.has_edge(pred, target):
                continue
            graph.add_edge(
                pred,
                target,
                relation="calls",
                confidence="INFERRED",
                confidence_score=0.65,
                cross_repo=True,
                source_file=data.get("source_file") or "",
                source_location=data.get("source_location") or "",
            )


def _edge_datas(graph: nx.Graph, src: str, dst: str) -> list[dict]:
    raw = graph[src][dst]
    if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
        return [dict(item) for item in raw.values()]
    return [dict(raw)]


def _graph_file(repo: dict, default_root: Path | None, default_graph: str | None) -> Path | None:
    root = Path(repo["path"]).resolve()
    if default_root is not None and default_graph and root == Path(default_root).resolve():
        candidate = Path(default_graph)
        if candidate.is_file():
            return candidate
    standard = root / "graphify-out" / "graph.json"
    if standard.is_file():
        return standard
    return None


def load_workspace_graph(default_root: Path | None, default_graph: str | None):
    """Return ``(graph, communities)`` when two or more repo graphs are available."""
    from graphify.cartograph import known_repositories

    repos = known_repositories(default_root)
    if len(repos) < 2:
        return None
    parts: list[tuple[str, nx.Graph]] = []
    for repo in repos:
        path = _graph_file(repo, default_root, default_graph)
        if path is None:
            continue
        try:
            from graphify.serve import _load_graph
            graph = _load_graph(str(path))
        except (OSError, SystemExit, RuntimeError, ValueError):
            continue
        parts.append((str(repo.get("name") or path.parent.name), graph))
    if len(parts) < 2:
        return None
    return merge_graphs(parts)
