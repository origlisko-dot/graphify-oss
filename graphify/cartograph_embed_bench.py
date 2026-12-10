# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Compare embedding models on a code graph.

Recall@10 is HNSW against a brute-force cosine scan of the same vectors.
Task quality is 20 hand-written questions. A hit means the expected symbol
in the expected file is inside the brute-force top 10. Queries do not contain
the symbol's name. Nothing here downloads a model unless you run it.
"""

from __future__ import annotations

import math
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


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[min(rank, len(ordered) - 1)]


def _is_hit(graph, nid: str, query: dict) -> bool:
    if nid not in graph:
        return False
    data = graph.nodes[nid]
    source = str(data.get("source_file") or "")
    label = bare_label(data.get("label"))
    return query["file"] in source and label in query["labels"]


def _score_orders(graph, orders: list[list[str]]) -> dict:
    hit = 0
    mrr = 0.0
    misses = []
    for order, query in zip(orders, QUERIES):
        found = False
        for rank, nid in enumerate(order, start=1):
            if _is_hit(graph, nid, query):
                hit += 1
                mrr += 1.0 / rank
                found = True
                break
        if not found:
            misses.append(query["labels"][0])
    return {
        "hit_at_10": hit,
        "queries": len(QUERIES),
        "mrr": round(mrr / len(QUERIES), 4) if QUERIES else 0.0,
        "misses": misses,
    }


def _time_queries(fn) -> dict:
    for query in QUERIES[:3]:
        fn(query["query"])
    samples = []
    orders = []
    for _round in range(5):
        round_orders = []
        for query in QUERIES:
            started = time.perf_counter()
            order = fn(query["query"])
            samples.append((time.perf_counter() - started) * 1000)
            round_orders.append(order)
        orders = round_orders
    return {
        "orders": orders,
        "p50_ms": round(_percentile(samples, 50), 3),
        "p95_ms": round(_percentile(samples, 95), 3),
    }


def _legacy_rows(graph) -> tuple[list[str], list[str]]:
    ids: list[str] = []
    texts: list[str] = []
    for nid, data in graph.nodes(data=True):
        text = node_text(data)
        if not text:
            continue
        ids.append(str(nid))
        texts.append(text)
    return ids, texts


def run_retrieval(graph, root: Path, *, repeats_note: str = "5 passes over the 20 questions after 3 warmups") -> dict:
    """Score the published questions on legacy text, rich ANN, BM25, hybrid, and rerank.

    Hit@10 for the ANN rows is brute-force cosine, matching the earlier
    comparison. Latency is the production path (usearch or brute fallback,
    plus FTS). The index is written under ``root/.cartograph/ann``.
    """
    import os

    os.environ.pop("CARTOGRAPH_RERANK", None)
    from graphify.cartograph_ann import (
        POOL,
        AnnStore,
        load_reranker,
        load_store,
        open_embedder,
        rank_nodes,
        sync_index,
    )
    from graphify.cartograph_lexical import LexicalIndex

    missing = []
    files = []
    labels = []
    for _nid, data in graph.nodes(data=True):
        files.append(str(data.get("source_file") or ""))
        labels.append(bare_label(data.get("label")))
    missing = missing_targets(files, labels)
    if missing:
        raise RuntimeError(f"graph is missing benchmark targets: {missing}")

    embedder = open_embedder(DEFAULT_EMBED_MODEL)
    if embedder is None:
        raise RuntimeError(f"could not load {DEFAULT_EMBED_MODEL}; pip install fastembed")
    # Reuse this session for query vectors so latency is not a second model load.
    import graphify.cartograph_ann as _ann
    _ann._EMBEDDER = embedder
    _ann._EMBEDDER_TRIED = True

    legacy_ids, legacy_texts = _legacy_rows(graph)
    print(f"embedding {len(legacy_texts)} legacy documents", flush=True)
    started = time.perf_counter()
    legacy_vectors = embedder.embed(legacy_texts)
    legacy_embed_s = time.perf_counter() - started
    index_started = time.perf_counter()
    legacy_store = AnnStore(legacy_ids, legacy_vectors, f"fastembed:{DEFAULT_EMBED_MODEL}", {})
    legacy_index_s = time.perf_counter() - index_started
    query_vecs = embedder.embed([item["query"] for item in QUERIES])
    brute_orders = []
    for row, _query in enumerate(QUERIES):
        picked = top_k(legacy_vectors, query_vecs[row], 10)
        brute_orders.append([legacy_ids[index] for index in picked])
    legacy_brute = _score_orders(graph, brute_orders)

    def _legacy_search(query: str) -> list[str]:
        vector = embedder.embed([query])[0]
        return [nid for nid, _dist in legacy_store.search(vector, 10)]

    legacy_timed = _time_queries(_legacy_search)
    legacy_scored = _score_orders(graph, legacy_timed.pop("orders"))

    ann_dir = root / ".cartograph" / "ann"
    if ann_dir.exists():
        import shutil
        shutil.rmtree(ann_dir)
    print("building the rich index", flush=True)
    full = sync_index(graph, root, embedder=embedder)
    store = load_store(root)
    lexical = LexicalIndex(ann_dir / "lexical.db")
    if store is None:
        raise RuntimeError("rich index was not written")

    def _ids(mode: str, query: str, *, rerank: bool = False) -> list[str]:
        ranked, _backend = rank_nodes(
            graph,
            query,
            root=root,
            store=store,
            lexical=lexical,
            mode=mode,
            limit=10,
            pool=POOL,
            rerank=rerank,
        )
        return [nid for nid, _score in ranked]

    print("timing rich ANN", flush=True)
    rich_timed = _time_queries(lambda query: _ids("ann", query))
    rich_scored = _score_orders(graph, rich_timed.pop("orders"))
    # Brute-force rich ANN, same hit rule as the legacy comparison.
    rich_queries = embedder.embed([item["query"] for item in QUERIES])
    rich_brute_orders = []
    for row, _query in enumerate(QUERIES):
        found = store.brute(rich_queries[row], 10)
        rich_brute_orders.append([nid for nid, _dist in found])
    rich_brute = _score_orders(graph, rich_brute_orders)

    print("timing BM25", flush=True)
    bm25_timed = _time_queries(lambda query: _ids("bm25", query))
    bm25_scored = _score_orders(graph, bm25_timed.pop("orders"))

    print("timing hybrid", flush=True)
    hybrid_timed = _time_queries(lambda query: _ids("hybrid", query))
    hybrid_scored = _score_orders(graph, hybrid_timed.pop("orders"))

    print("timing hybrid+rerank", flush=True)
    rerank_ready = load_reranker() is not None
    if rerank_ready:
        rerank_timed = _time_queries(lambda query: _ids("hybrid_rerank", query, rerank=True))
        rerank_scored = _score_orders(graph, rerank_timed.pop("orders"))
    else:
        rerank_timed = {"p50_ms": None, "p95_ms": None}
        rerank_scored = {"hit_at_10": None, "mrr": None, "misses": ["reranker_unavailable"]}

    print("timing refresh", flush=True)
    quiet = sync_index(graph, root, embedder=embedder)
    probe = _touch_one_symbol(graph, root)
    try:
        changed = sync_index(graph, root, embedder=embedder)
    finally:
        if probe.get("path"):
            Path(probe["path"]).write_text(probe["original"], encoding="utf-8")
    probe = {key: value for key, value in probe.items() if key != "original"}

    def _row(name: str, scored: dict, timed: dict, build_s: float | None) -> dict:
        return {
            "system": name,
            "hit_at_10": scored["hit_at_10"],
            "mrr": scored["mrr"],
            "p50_ms": timed["p50_ms"],
            "p95_ms": timed["p95_ms"],
            "index_build_s": None if build_s is None else round(build_s, 2),
            "misses": scored["misses"],
        }

    rich_build = full["documents_s"] + full["embed_s"] + full["index_s"]
    return {
        "graph_nodes": graph.number_of_nodes(),
        "indexed_documents": full["documents"],
        "latency": repeats_note,
        "legacy_brute": legacy_brute,
        "rich_brute": rich_brute,
        "rows": [
            _row("old bge-small", legacy_scored, {"p50_ms": legacy_timed["p50_ms"], "p95_ms": legacy_timed["p95_ms"]}, legacy_embed_s + legacy_index_s),
            _row("rich ANN", rich_scored, rich_timed, rich_build),
            _row("BM25", bm25_scored, bm25_timed, full["documents_s"] + full["lexical_s"]),
            _row("hybrid", hybrid_scored, hybrid_timed, full["elapsed_s"]),
            _row("hybrid+rerank", rerank_scored, rerank_timed, full["elapsed_s"]),
        ],
        "legacy_brute_hit_at_10": legacy_brute["hit_at_10"],
        "legacy_brute_mrr": legacy_brute["mrr"],
        "rich_brute_hit_at_10": rich_brute["hit_at_10"],
        "rich_brute_mrr": rich_brute["mrr"],
        "full_rebuild": full,
        "no_change": quiet,
        "one_file": {"probe": probe, "sync": changed},
    }


def _touch_one_symbol(graph, root: Path) -> dict:
    """Insert one comment into a symbol excerpt, so a single hash changes."""
    from graphify.cartograph_text import is_file_node

    for nid, data in graph.nodes(data=True):
        if is_file_node(data) or str(data.get("file_type") or "") != "code":
            continue
        source = str(data.get("source_file") or "")
        if not source.endswith("cartograph_ann.py"):
            continue
        path = root / source
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8")
        needle = "def node_text("
        if needle not in original:
            continue
        updated = original.replace(needle, needle + "\n    # refresh-probe\n", 1)
        path.write_text(updated, encoding="utf-8")
        return {"path": str(path), "original": original, "node": str(nid)}
    return {"path": None}


def main() -> None:
    import json
    import sys

    args = sys.argv[1:]
    if "--hybrid" in args:
        from graphify.serve import _read_graph

        root = Path.cwd()
        positional: list[str] = []
        skip_next = False
        for item in args:
            if skip_next:
                skip_next = False
                continue
            if item == "--root":
                skip_next = True
                root = Path(args[args.index("--root") + 1])
                continue
            if item.startswith("--"):
                continue
            positional.append(item)
        path = Path(positional[0] if positional else "graphify-out/graph.json")
        graph = _read_graph(str(path))
        print(f"retrieval benchmark on {path} ({graph.number_of_nodes()} nodes), source {root}", flush=True)
        report = run_retrieval(graph, root)
        print(json.dumps(report, indent=2))
        return
    path = Path(args[0] if args else "graphify-out/graph.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids, files, texts, labels = corpus_from_nodelink(payload)
    print(f"corpus {len(ids)} nodes from {path}", flush=True)
    report = evaluate(files, labels, texts)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
