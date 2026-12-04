# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Local hybrid search: character n-gram hashing vectors fused with lexical hits.

No model download and no network. Vectors are a hashing trick over character
trigrams, which is enough to recover a symbol from a reworded question when
the exact fragment is absent. Scores are combined with reciprocal rank fusion.
"""

from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z0-9]+")
DIM = 64


def _grams(text: str) -> list[str]:
    folded = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    compact = folded.replace(" ", "")
    if len(compact) < 3:
        return [compact] if compact else []
    return [compact[i:i + 3] for i in range(len(compact) - 2)]


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    for gram in _grams(text):
        vec[hash(gram) % DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in vec)) or 1.0
    return [value / norm for value in vec]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def hybrid_hits(graph, query: str, *, limit: int = 20) -> list[dict]:
    """Rank symbols by fused lexical fragment rank and local vector rank."""
    from graphify.cartograph import _fragment_hits, _node_brief

    lexical = _fragment_hits(graph, query)
    lex_rank = {hit["id"]: index for index, hit in enumerate(lexical)}
    query_vec = embed(query)
    vector_scored = []
    for nid, data in graph.nodes(data=True):
        label = str(data.get("label") or "")
        if not label:
            continue
        score = cosine(query_vec, embed(label))
        if score <= 0:
            continue
        vector_scored.append((score, nid))
    vector_scored.sort(key=lambda item: (-item[0], item[1]))
    vec_rank = {nid: index for index, (_score, nid) in enumerate(vector_scored[:200])}
    ids = list(dict.fromkeys([hit["id"] for hit in lexical] + [nid for _s, nid in vector_scored[:80]]))
    fused = []
    for nid in ids:
        # Reciprocal rank fusion. A miss on one list contributes nothing.
        score = 0.0
        if nid in lex_rank:
            score += 1.0 / (60 + lex_rank[nid])
        if nid in vec_rank:
            score += 1.0 / (60 + vec_rank[nid])
        if score <= 0:
            continue
        row = _node_brief(graph, nid)
        row["score"] = round(score, 6)
        row["match"] = "exact" if any(hit["id"] == nid and hit.get("match") == "exact" for hit in lexical) else "semantic"
        fused.append(row)
    fused.sort(key=lambda item: (-item["score"], item["id"]))
    return fused[:limit]


def benchmark(n: int = 2000) -> dict:
    """Time find / callers / impact / city layout on a synthetic graph."""
    import time

    import networkx as nx

    from graphify.cartograph import dispatch
    from graphify.cartograph_city import build_city

    graph = nx.DiGraph()
    graph.add_node("root", label="root()", source_file="app.py", source_location="L1", community=0)
    for index in range(n):
        nid = f"n{index}"
        graph.add_node(
            nid,
            label=f"symbol_{index}()",
            source_file=f"pkg/mod_{index % 50}.py",
            source_location=f"L{index % 400 + 1}",
            community=index % 12,
        )
        target = "root" if index % 17 == 0 else f"n{index - 1}" if index else "root"
        if target in graph:
            graph.add_edge(nid, target, relation="calls", confidence="EXTRACTED", source_file=f"pkg/mod_{index % 50}.py")

    def _ms(fn) -> float:
        start = time.perf_counter()
        fn()
        return round((time.perf_counter() - start) * 1000, 2)

    find_ms = _ms(lambda: dispatch("graphify_find", {"name": "symbol_10"}, graph, graph_path=None, root=None, loaded=True))
    callers_ms = _ms(lambda: dispatch("graphify_callers", {"symbol": "root"}, graph, graph_path=None, root=None, loaded=True))
    impact_ms = _ms(lambda: dispatch("graphify_impact", {"target": "root", "include_risk": True}, graph, graph_path=None, root=None, loaded=True))
    city_ms = _ms(lambda: build_city(graph, max_buildings=800))
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "find_ms": find_ms,
        "callers_ms": callers_ms,
        "impact_ms": impact_ms,
        "city_ms": city_ms,
    }
