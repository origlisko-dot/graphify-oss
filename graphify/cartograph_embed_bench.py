# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Compare embedding models on a code graph.

Recall@10 is HNSW against a brute-force cosine scan of the same vectors.
Task quality is 20 hand-written questions. A hit means the expected symbol
in the expected file is inside the brute-force top 10. Queries do not contain
the symbol's name. Nothing here downloads a model unless you run it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from graphify.cartograph_ann import CODE_EMBED_MODEL, DEFAULT_EMBED_MODEL, NumpyHNSW, node_text

# Questions a person would ask about this repository. `file` is a suffix of
# source_file. `labels` are bare symbol names (no trailing parentheses).
QUERIES: list[dict] = [
    {"query": "append a redacted JSON line every time an agent invokes a tool", "file": "graphify/cartograph_activity.py", "labels": ["record_tool_call"]},
    {"query": "remove API keys, bearer tokens, and passwords from values before they are saved", "file": "graphify/cartograph_activity.py", "labels": ["redact"]},
    {"query": "summarize a session as counts of tools, memories read, and memories written", "file": "graphify/cartograph_activity.py", "labels": ["session_report"]},
    {"query": "load the ONNX embedding model, or skip it when the package is absent", "file": "graphify/cartograph_ann.py", "labels": ["load_embedder"]},
    {"query": "fuse lexical hits, degree, and approximate nearest neighbors for a question", "file": "graphify/cartograph_ann.py", "labels": ["semantic_hits"]},
    {"query": "map an uncommitted git diff onto the symbols those lines overlap", "file": "graphify/cartograph.py", "labels": ["detect_changes"]},
    {"query": "list the hosted tool names and their JSON schemas", "file": "graphify/cartograph.py", "labels": ["hosted_tool_specs"]},
    {"query": "add a repository path to the active workspace registry", "file": "graphify/cartograph.py", "labels": ["register_repositories"]},
    {"query": "lay communities out as districts and symbols as towers", "file": "graphify/cartograph_city.py", "labels": ["build_city"]},
    {"query": "build the WebGL scene with rounded district polygons", "file": "graphify/cartograph_city.py", "labels": ["build_scene"]},
    {"query": "write the static console HTML that GitHub Pages can host", "file": "graphify/cartograph_console.py", "labels": ["export_static"]},
    {"query": "download a graph.json published on another git branch", "file": "graphify/cartograph_remote.py", "labels": ["fetch_remote_graph"]},
    {"query": "flag an import that breaks an architecture boundary rule", "file": "graphify/cartograph_rules.py", "labels": ["check_graph"]},
    {"query": "pull and re-index a repository on the daily schedule", "file": "graphify/cartograph_schedule.py", "labels": ["refresh_repository"]},
    {"query": "write MCP client config for Claude, Cursor, and Codex", "file": "graphify/cartograph_install.py", "labels": ["install_clients"]},
    {"query": "issue an OAuth authorization code after the operator approves the client", "file": "graphify/cartograph_oauth.py", "labels": ["issue_code"]},
    {"query": "start the in-process cron that refreshes registered repositories", "file": "graphify/cartograph_schedule.py", "labels": ["start_scheduler"]},
    {"query": "rank symbols with character trigrams fused with lexical matches", "file": "graphify/cartograph_search.py", "labels": ["hybrid_hits"]},
    {"query": "read git churn and the last owner of a source file", "file": "graphify/cartograph_history.py", "labels": ["file_signal"]},
    {"query": "attach the console, activity stream, and webhook routes to the HTTP server", "file": "graphify/cartograph_http.py", "labels": ["make_routes"]},
]


def bare_label(label: str) -> str:
    text = str(label or "").strip()
    if text.endswith("()"):
        text = text[:-2]
    return text.lstrip(".")


def corpus(graph) -> tuple[list[str], list[str], list[str]]:
    """Node ids, source files, and the text the ANN index actually embeds."""
    ids: list[str] = []
    files: list[str] = []
    texts: list[str] = []
    for nid, data in graph.nodes(data=True):
        text = node_text(data)
        if not text:
            continue
        ids.append(str(nid))
        files.append(str(data.get("source_file") or ""))
        texts.append(text)
    return ids, files, texts


def corpus_from_nodelink(payload: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    ids: list[str] = []
    files: list[str] = []
    texts: list[str] = []
    labels: list[str] = []
    for node in payload.get("nodes") or []:
        text = node_text(node)
        if not text:
            continue
        ids.append(str(node.get("id")))
        files.append(str(node.get("source_file") or ""))
        texts.append(text)
        labels.append(bare_label(node.get("label") or ""))
    return ids, files, texts, labels


def missing_targets(files: list[str], labels: list[str]) -> list[str]:
    missing = []
    for query in QUERIES:
        ok = any(
            query["file"] in files[i] and labels[i] in query["labels"]
            for i in range(len(labels))
        )
        if not ok:
            missing.append(query["labels"][0])
    return missing


def hits_at_k(order: list[int], files: list[str], labels: list[str], query: dict) -> bool:
    for index in order:
        if query["file"] in files[index] and labels[index] in query["labels"]:
            return True
    return False


def reciprocal_rank(order: list[int], files: list[str], labels: list[str], query: dict) -> float:
    for rank, index in enumerate(order, start=1):
        if query["file"] in files[index] and labels[index] in query["labels"]:
            return 1.0 / rank
    return 0.0


def top_k(vectors: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    scores = vectors @ query
    k = min(k, len(scores))
    picked = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in picked[np.argsort(-scores[picked])]]


def recall_at_k(vectors: np.ndarray, *, k: int = 10, sample: int = 1500, queries: int = 60, seed: int = 0) -> dict:
    """Mean overlap of HNSW's top k with brute force, on a fixed sample."""
    rng = np.random.default_rng(seed)
    count = len(vectors)
    take = min(sample, count)
    chosen = np.sort(rng.choice(count, size=take, replace=False))
    sample_vectors = np.ascontiguousarray(vectors[chosen])
    started = time.perf_counter()
    index = NumpyHNSW(sample_vectors.shape[1])
    index.build(sample_vectors)
    build_s = time.perf_counter() - started
    query_ids = rng.choice(take, size=min(queries, take), replace=False)
    recalls = []
    for local in query_ids:
        approx = {i for i, _dist in index.search(sample_vectors[local], k)}
        exact = {i for i, _dist in index.brute(sample_vectors[local], k)}
        recalls.append(len(approx & exact) / k)
    return {
        "recall_at_10": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "hnsw_nodes": int(take),
        "hnsw_build_s": round(build_s, 2),
        "queries": int(len(recalls)),
    }


def score_model(vectors: np.ndarray, files: list[str], labels: list[str], embed_query) -> dict:
    hit = 0
    mrr = 0.0
    misses = []
    for query in QUERIES:
        query_vec = np.asarray(embed_query(query["query"]), dtype=np.float32)
        query_vec = query_vec / (np.linalg.norm(query_vec) or 1.0)
        order = top_k(vectors, query_vec, 10)
        if hits_at_k(order, files, labels, query):
            hit += 1
        else:
            misses.append(query["labels"][0])
        mrr += reciprocal_rank(order, files, labels, query)
    return {
        "hit_at_10": hit,
        "queries": len(QUERIES),
        "mrr": round(mrr / len(QUERIES), 4),
        "misses": misses,
    }


def embed_corpus(name: str, texts: list[str]) -> tuple[np.ndarray, float]:
    from graphify.cartograph_ann import open_embedder

    embedder = open_embedder(name)
    if embedder is None:
        raise RuntimeError(f"could not load {name}; pip install fastembed")
    started = time.perf_counter()
    vectors = embedder.embed(texts)
    elapsed = time.perf_counter() - started
    return vectors, elapsed


def evaluate(files: list[str], labels: list[str], texts: list[str], models: list[str] | None = None) -> dict:
    from graphify.cartograph_ann import open_embedder

    missing = missing_targets(files, labels)
    if missing:
        raise RuntimeError(f"graph is missing benchmark targets: {missing}")
    models = models or [DEFAULT_EMBED_MODEL, CODE_EMBED_MODEL]
    out = []
    for name in models:
        embedder = open_embedder(name)
        if embedder is None:
            raise RuntimeError(f"could not load {name}; pip install fastembed")
        print(f"embedding {len(texts)} nodes with {name}", flush=True)
        started = time.perf_counter()
        vectors = embedder.embed(texts)
        embed_s = time.perf_counter() - started
        query_vecs = embedder.embed([item["query"] for item in QUERIES])
        hit = 0
        mrr = 0.0
        misses = []
        for row, query in enumerate(QUERIES):
            order = top_k(vectors, query_vecs[row], 10)
            if hits_at_k(order, files, labels, query):
                hit += 1
            else:
                misses.append(query["labels"][0])
            mrr += reciprocal_rank(order, files, labels, query)
        print(f"{name} hit@{hit}/20 in {embed_s:.1f}s, building HNSW sample", flush=True)
        ann = recall_at_k(vectors)
        ann["hnsw_queries"] = ann.pop("queries")
        out.append({
            "model": name,
            "nodes": len(texts),
            "dim": int(vectors.shape[1]),
            "embed_s": round(embed_s, 2),
            "hit_at_10": hit,
            "queries": len(QUERIES),
            "mrr": round(mrr / len(QUERIES), 4),
            "misses": misses,
            **ann,
        })
    return {"models": out}


def main() -> None:
    import json
    import sys

    path = Path(sys.argv[1] if len(sys.argv) > 1 else "graphify-out/graph.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids, files, texts, labels = corpus_from_nodelink(payload)
    print(f"corpus {len(ids)} nodes from {path}", flush=True)
    report = evaluate(files, labels, texts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
