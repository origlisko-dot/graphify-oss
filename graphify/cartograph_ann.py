# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Approximate nearest-neighbor search over code embeddings.

Preferred stack, when installed: fastembed ONNX embeddings and a usearch HNSW
index. Without those packages, or when no model can be loaded, search falls
back to the in-repo trigram vectors and a small NumPy HNSW so semantic calls
still return neighbors. Indexes persist under ``.cartograph/ann`` and only
re-embed nodes whose text changed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from graphify.cartograph_search import embed as trigram_embed


def _norm(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def node_text(data: dict) -> str:
    label = str(data.get("label") or "")
    source = str(data.get("source_file") or "")
    signature = str(data.get("signature") or data.get("doc") or "")
    return f"{label}\n{source}\n{signature[:240]}".strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class Embedder:
    """A real embedding model, or None when only trigrams are available."""

    def __init__(self, name: str, kind: str, encode):
        self.name = name
        self.kind = kind
        self._encode = encode

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return _norm(self._encode(texts))


# bge-small is the default: 384 dimensions and about 67 MB. The code model
# jina-embeddings-v2-base-code is the supported alternative (see
# docs/cartograph-embeddings.md). CARTOGRAPH_EMBED_MODEL selects either one.
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CODE_EMBED_MODEL = "jinaai/jina-embeddings-v2-base-code"

_EMBEDDER: Embedder | None = None
_EMBEDDER_TRIED = False


def open_embedder(name: str) -> Embedder | None:
    """Load one fastembed model by name, ignoring the process-wide cache."""
    try:
        from fastembed import TextEmbedding
    except ImportError:
        return None
    try:
        engine = TextEmbedding(name)
    except Exception:
        return None

    def _encode(texts: list[str]) -> np.ndarray:
        rows = [np.asarray(row, dtype=np.float32) for row in engine.embed(texts, batch_size=64)]
        return np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32)

    return Embedder(name, "fastembed", _encode)


def load_embedder() -> Embedder | None:
    global _EMBEDDER, _EMBEDDER_TRIED
    if _EMBEDDER_TRIED:
        return _EMBEDDER
    _EMBEDDER_TRIED = True
    url = (os.environ.get("CARTOGRAPH_EMBED_URL") or "").strip()
    model = (os.environ.get("CARTOGRAPH_EMBED_MODEL") or "").strip()
    if url:
        _EMBEDDER = Embedder(model or "openai-compatible", "http", lambda texts: _embed_http(url, model, texts))
        return _EMBEDDER
    chosen = model or DEFAULT_EMBED_MODEL
    _EMBEDDER = open_embedder(chosen)
    return _EMBEDDER


def _embed_http(url: str, model: str, texts: list[str]) -> np.ndarray:
    import json as _json
    from urllib.request import Request, urlopen

    payload = {"input": texts, "model": model or "text-embedding-3-small"}
    request = Request(
        url.rstrip("/") + "/v1/embeddings" if not url.rstrip("/").endswith("embeddings") else url,
        data=_json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    key = os.environ.get("CARTOGRAPH_EMBED_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urlopen(request, timeout=60) as response:  # noqa: S310 - operator-configured endpoint
        body = _json.loads(response.read().decode())
    rows = [item["embedding"] for item in body["data"]]
    return np.asarray(rows, dtype=np.float32)


class NumpyHNSW:
    """Small HNSW (Malkov & Yashunin) over normalized vectors. Cosine distance."""

    def __init__(self, dim: int, m: int = 12, ef_construction: int = 64, ef_search: int = 64):
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.levels: list[int] = []
        self.neighbors: list[list[list[int]]] = []
        self.entry = -1
        self._level_mult = 1.0 / np.log(m)

    def build(self, vectors: np.ndarray) -> None:
        self.vectors = _norm(vectors)
        count = len(self.vectors)
        self.levels = [0] * count
        self.neighbors = [[[] for _ in range(1)] for _ in range(count)]
        self.entry = -1
        for index in range(count):
            self._insert(index)

    def _insert(self, index: int) -> None:
        vector = self.vectors[index]
        level = int(-np.log(max(np.random.random(), 1e-9)) * self._level_mult)
        level = min(level, 8)
        self.levels[index] = level
        self.neighbors[index] = [list() for _ in range(level + 1)]
        if self.entry < 0:
            self.entry = index
            return
        entry = self.entry
        for layer in range(self.levels[entry], level, -1):
            nearest = self._search_layer(vector, entry, 1, layer)
            entry = nearest[0][1]
        for layer in range(min(level, self.levels[self.entry]), -1, -1):
            nearest = self._search_layer(vector, entry, self.ef_construction, layer)
            chosen = self._select(nearest)
            self.neighbors[index][layer] = chosen
            for other in chosen:
                while len(self.neighbors[other]) <= layer:
                    self.neighbors[other].append([])
                self.neighbors[other][layer].append(index)
                if len(self.neighbors[other][layer]) > self.m * 2:
                    dists = [(self._dist_one(self.vectors[other], node), node) for node in self.neighbors[other][layer]]
                    self.neighbors[other][layer] = self._select(dists)
            if nearest:
                entry = nearest[0][1]
        if level > self.levels[self.entry]:
            self.entry = index

    def _dist_one(self, query: np.ndarray, index: int) -> float:
        return float(1.0 - np.dot(query, self.vectors[index]))

    def _dist_all(self, query: np.ndarray, indexes: list[int]) -> np.ndarray:
        if not indexes:
            return np.zeros((0,), dtype=np.float32)
        return 1.0 - self.vectors[indexes] @ query

    def _search_layer(self, query: np.ndarray, entry: int, ef: int, level: int) -> list[tuple[float, int]]:
        import heapq

        visited = {entry}
        best_dist = self._dist_one(query, entry)
        candidates = [(best_dist, entry)]
        found = [(-best_dist, entry)]
        while candidates:
            dist, node = heapq.heappop(candidates)
            furthest = -found[0][0]
            if dist > furthest and len(found) >= ef:
                break
            layer_neighbors = self.neighbors[node]
            if level >= len(layer_neighbors):
                continue
            for other in layer_neighbors[level]:
                if other in visited:
                    continue
                visited.add(other)
                other_dist = self._dist_one(query, other)
                furthest = -found[0][0]
                if other_dist < furthest or len(found) < ef:
                    heapq.heappush(candidates, (other_dist, other))
                    heapq.heappush(found, (-other_dist, other))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted(((-neg), node) for neg, node in found)

    def _select(self, candidates: list[tuple[float, int]]) -> list[int]:
        candidates.sort()
        return [node for _dist, node in candidates[: self.m]]

    def add(self, vector: np.ndarray) -> int:
        vector = _norm(vector)[0]
        if len(self.vectors) == 0:
            self.vectors = vector.reshape(1, -1)
        else:
            self.vectors = np.vstack([self.vectors, vector])
        index = len(self.vectors) - 1
        self.levels.append(0)
        self.neighbors.append([[]])
        self._insert(index)
        return index

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.entry < 0:
            return []
        vector = _norm(vector)[0]
        entry = self.entry
        for layer in range(self.levels[entry], 0, -1):
            nearest = self._search_layer(vector, entry, 1, layer)
            entry = nearest[0][1]
        found = self._search_layer(vector, entry, max(self.ef_search, k), 0)
        return [(node, dist) for dist, node in found[:k]]

    def brute(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        vector = _norm(vector)[0]
        if not len(self.vectors):
            return []
        dists = 1.0 - self.vectors @ vector
        order = np.argsort(dists)[:k]
        return [(int(i), float(dists[i])) for i in order]


class AnnStore:
    def __init__(self, ids: list[str], vectors: np.ndarray, backend: str, hashes: dict[str, str]):
        self.ids = list(ids)
        self.vectors = _norm(vectors)
        self.backend = backend
        self.hashes = dict(hashes)
        self._pos = {nid: i for i, nid in enumerate(self.ids)}
        self._hnsw = NumpyHNSW(self.vectors.shape[1] if len(self.vectors) else 1)
        self._usearch = None
        if len(self.vectors):
            self._hnsw.build(self.vectors)
            self._try_usearch()

    def _try_usearch(self) -> None:
        try:
            from usearch.index import Index
        except ImportError:
            return
        index = Index(ndim=self.vectors.shape[1], metric="cos", dtype="f32")
        keys = np.arange(len(self.ids), dtype=np.uint64)
        index.add(keys, np.ascontiguousarray(self.vectors, dtype=np.float32))
        self._usearch = index

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        vector = _norm(vector)[0]
        if self._usearch is not None:
            matches = self._usearch.search(vector, min(k, len(self.ids)))
            out = []
            for key, dist in zip(matches.keys, matches.distances):
                pos = int(key)
                if 0 <= pos < len(self.ids):
                    out.append((self.ids[pos], float(dist)))
            return out
        return [(self.ids[pos], dist) for pos, dist in self._hnsw.search(vector, k) if pos < len(self.ids)]

    def brute(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        return [(self.ids[pos], dist) for pos, dist in self._hnsw.brute(vector, k)]

    def vector_for(self, nid: str) -> np.ndarray | None:
        pos = self._pos.get(nid)
        if pos is None:
            return None
        return self.vectors[pos]


def _ann_dir(root: Path) -> Path:
    return root / ".cartograph" / "ann"


def save_store(root: Path, store: AnnStore) -> None:
    folder = _ann_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", store.vectors)
    (folder / "meta.json").write_text(json.dumps({
        "ids": store.ids,
        "backend": store.backend,
        "hashes": store.hashes,
        "dim": int(store.vectors.shape[1]) if len(store.vectors) else 0,
    }), encoding="utf-8")


def load_store(root: Path) -> AnnStore | None:
    folder = _ann_dir(root)
    meta_path = folder / "meta.json"
    vec_path = folder / "vectors.npy"
    if not meta_path.is_file() or not vec_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vectors = np.load(vec_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return AnnStore(meta.get("ids") or [], vectors, meta.get("backend") or "unknown", meta.get("hashes") or {})


def build_store(graph, *, embedder: Embedder | None = None) -> AnnStore:
    ids: list[str] = []
    texts: list[str] = []
    hashes: dict[str, str] = {}
    for nid, data in graph.nodes(data=True):
        text = node_text(data)
        if not text:
            continue
        ids.append(str(nid))
        texts.append(text)
        hashes[str(nid)] = text_hash(text)
    if embedder is not None and texts:
        vectors = embedder.embed(texts)
        backend = f"{embedder.kind}:{embedder.name}"
    else:
        vectors = np.vstack([np.asarray(trigram_embed(text), dtype=np.float32) for text in texts]) if texts else np.zeros((0, 64), dtype=np.float32)
        backend = "trigram"
    return AnnStore(ids, vectors, backend, hashes)


def sync_index(graph, root: Path | None, *, embedder: Embedder | None = None) -> dict:
    """Build or incrementally refresh the persisted index. Returns a small report."""
    embedder = load_embedder() if embedder is None else embedder
    if embedder is None or root is None:
        return {"backend": "trigram", "persisted": False, "updated": 0, "skipped": True}
    existing = load_store(root)
    wanted: dict[str, str] = {}
    texts: dict[str, str] = {}
    for nid, data in graph.nodes(data=True):
        text = node_text(data)
        if not text:
            continue
        texts[str(nid)] = text
        wanted[str(nid)] = text_hash(text)
    if existing is None or not existing.backend.startswith(embedder.kind):
        store = build_store(graph, embedder=embedder)
        save_store(root, store)
        return {"backend": store.backend, "persisted": True, "updated": len(store.ids), "skipped": False}
    changed = [nid for nid, digest in wanted.items() if existing.hashes.get(nid) != digest]
    removed = [nid for nid in existing.hashes if nid not in wanted]
    if not changed and not removed:
        return {"backend": existing.backend, "persisted": True, "updated": 0, "skipped": False}
    # Rebuild when the edit set is large; usearch removal plus a full re-embed of
    # the remainder is slower than one batched encode of the changed rows plus
    # the vectors we already stored for the rest.
    if len(changed) + len(removed) > max(500, len(wanted) // 5):
        store = build_store(graph, embedder=embedder)
        save_store(root, store)
        return {"backend": store.backend, "persisted": True, "updated": len(changed), "skipped": False}
    keep_ids = [nid for nid in existing.ids if nid in wanted and nid not in changed]
    keep_vecs = [existing.vector_for(nid) for nid in keep_ids]
    new_vecs = embedder.embed([texts[nid] for nid in changed]) if changed else np.zeros((0, existing.vectors.shape[1]), dtype=np.float32)
    ids = keep_ids + changed
    vectors = np.vstack(keep_vecs + [new_vecs]) if ids else np.zeros((0, existing.vectors.shape[1]), dtype=np.float32)
    store = AnnStore(ids, vectors, existing.backend, wanted)
    save_store(root, store)
    return {"backend": store.backend, "persisted": True, "updated": len(changed), "removed": len(removed), "skipped": False}


def rrf_fuse(*ranked: list[str], k: int = 60, limit: int = 20) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for row in ranked:
        for index, nid in enumerate(row):
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + index)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:limit]


def semantic_hits(graph, query: str, *, root: Path | None = None, limit: int = 20) -> tuple[list[dict], str]:
    """Fuse ANN, lexical fragment rank, and degree. Backend name is returned."""
    from graphify.cartograph import _fragment_hits, _node_brief

    lexical = _fragment_hits(graph, query)
    degree = sorted(graph.degree, key=lambda item: (-item[1], str(item[0])))
    degree_ids = [str(nid) for nid, _deg in degree[:80]]
    store = load_store(root) if root is not None else None
    backend = store.backend if store is not None else "trigram"
    if store is None or store.backend == "trigram":
        embedder = load_embedder() if store is None else None
        if embedder is not None and root is not None:
            report = sync_index(graph, root, embedder=embedder)
            store = load_store(root)
            backend = report["backend"]
        elif embedder is not None:
            store = build_store(graph, embedder=embedder)
            backend = store.backend
    if store is not None and len(store.ids):
        if store.backend == "trigram":
            query_vec = np.asarray(trigram_embed(query), dtype=np.float32)
        else:
            embedder = load_embedder()
            if embedder is None:
                query_vec = None
            else:
                query_vec = embedder.embed([query])[0]
        ann_ids = [nid for nid, _dist in store.search(query_vec, limit * 2)] if query_vec is not None else []
    else:
        ann_ids = []
        backend = "trigram"
        # In-memory trigram HNSW so the fusion shape stays the same with no model.
        trigram_store = build_store(graph, embedder=None)
        if len(trigram_store.ids):
            ann_ids = [nid for nid, _d in trigram_store.search(np.asarray(trigram_embed(query), dtype=np.float32), limit * 2)]
    fused = rrf_fuse([hit["id"] for hit in lexical], ann_ids, degree_ids, limit=limit)
    rows = []
    lex_exact = {hit["id"] for hit in lexical if hit.get("match") == "exact"}
    for nid, score in fused:
        if nid not in graph:
            continue
        row = _node_brief(graph, nid)
        row["score"] = round(score, 6)
        row["match"] = "exact" if nid in lex_exact else "semantic"
        row["backend"] = backend
        rows.append(row)
    return rows, backend


def similar_nodes(graph, nid: str, *, root: Path | None = None, limit: int = 8) -> tuple[list[dict], str]:
    from graphify.cartograph import _node_brief

    store = load_store(root) if root is not None else None
    backend = store.backend if store is not None else "trigram"
    if store is None or nid not in (store._pos if store else {}):
        embedder = load_embedder() if root is not None else None
        if embedder is not None and root is not None:
            sync_index(graph, root, embedder=embedder)
            store = load_store(root)
            backend = store.backend if store else "trigram"
        else:
            store = build_store(graph, embedder=None)
            backend = "trigram"
    vector = store.vector_for(nid) if store is not None else None
    if vector is None or store is None:
        return [], backend
    hits = []
    for other, dist in store.search(vector, limit + 4):
        if other == nid or other not in graph:
            continue
        row = _node_brief(graph, other)
        row["distance"] = round(dist, 6)
        row["match"] = "semantic"
        hits.append(row)
        if len(hits) >= limit:
            break
    return hits, backend
