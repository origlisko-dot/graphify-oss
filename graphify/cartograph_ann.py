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
import time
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


# Bump when the indexed document changes shape, so an on-disk index is rebuilt
# instead of mixing old vectors with new text.
TEXT_VERSION = 3


def node_text(data: dict) -> str:
    """Legacy index text: label, path, and a short signature.

    The live index embeds :func:`graphify.cartograph_text.build_documents`
    instead. This form is the baseline the embedding comparison measured.
    """
    label = str(data.get("label") or "")
    source = str(data.get("source_file") or "")
    signature = str(data.get("signature") or data.get("doc") or "")
    return f"{label}\n{source}\n{signature[:240]}".strip()


def text_hash(text: str) -> str:
    payload = f"{TEXT_VERSION}\n{text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def diff_hashes(old: dict[str, str], new: dict[str, str]) -> dict[str, list[str]]:
    """Partition node ids into added, modified, and removed by content hash."""
    added: list[str] = []
    modified: list[str] = []
    removed: list[str] = []
    for nid in sorted(new):
        previous = old.get(nid)
        if previous is None:
            added.append(nid)
        elif previous != new[nid]:
            modified.append(nid)
    for nid in sorted(old):
        if nid not in new:
            removed.append(nid)
    return {"added": added, "modified": modified, "removed": removed}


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


class TrigramEmbedder:
    """The in-repo hashing embedder, with the same ``embed`` shape as fastembed."""

    name = "trigram"
    kind = "trigram"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 64), dtype=np.float32)
        return np.vstack([np.asarray(trigram_embed(text), dtype=np.float32) for text in texts])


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


def stable_key(nid: str, salt: int = 0) -> int:
    material = nid if not salt else f"{nid}:{salt}"
    digest = hashlib.blake2s(material.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _assign_keys(ids: list[str], previous: dict[str, int] | None = None) -> list[int]:
    reused = dict(previous or {})
    used = set(reused.values())
    assigned: list[int] = []
    for nid in ids:
        if nid in reused:
            assigned.append(reused[nid])
            continue
        salt = 0
        key = stable_key(nid, salt)
        while key in used:
            salt += 1
            key = stable_key(nid, salt)
        used.add(key)
        assigned.append(key)
    return assigned


def _import_usearch_index():
    # onnxruntime segfaults if usearch was loaded first. Import fastembed first
    # whenever both native libraries will share a process.
    try:
        import fastembed  # noqa: F401
    except ImportError:
        pass
    from usearch.index import Index

    return Index


def _new_usearch(dim: int):
    Index = _import_usearch_index()

    base = {"ndim": int(dim), "metric": "cos", "dtype": "f32"}
    try:
        index = Index(connectivity=16, expansion_add=128, expansion_search=64, **base)
    except TypeError:
        index = Index(**base)
    for attr in ("expansion_search", "ef_search"):
        if hasattr(index, attr):
            try:
                setattr(index, attr, 64)
            except Exception:
                pass
    return index


def _usearch_add(index, keys: list[int], vectors: np.ndarray) -> None:
    if len(keys) == 0 or len(vectors) == 0:
        return
    index.add(
        np.asarray(keys, dtype=np.uint64),
        np.ascontiguousarray(vectors, dtype=np.float32),
    )


def _usearch_remove(index, keys: list[int]) -> None:
    if not keys:
        return
    arr = np.asarray(keys, dtype=np.uint64)
    if hasattr(index, "remove"):
        index.remove(arr)
        return
    if hasattr(index, "delete"):
        index.delete(arr)
        return
    raise AttributeError("usearch index cannot delete keys")


class AnnStore:
    def __init__(
        self,
        ids: list[str],
        vectors: np.ndarray,
        backend: str,
        hashes: dict[str, str],
        keys: list[int] | None = None,
        *,
        build_index: bool = True,
    ):
        self.ids = [str(nid) for nid in ids]
        self.vectors = _norm(vectors) if np.size(vectors) else np.zeros((0, 0), dtype=np.float32)
        if self.vectors.ndim == 1 and len(self.ids) == 1:
            self.vectors = self.vectors.reshape(1, -1)
        self.backend = backend
        self.hashes = {str(key): str(value) for key, value in hashes.items()}
        self.text_version = TEXT_VERSION
        self._pos = {nid: index for index, nid in enumerate(self.ids)}
        self.keys = _assign_keys(self.ids) if not keys or len(keys) != len(self.ids) else [int(key) for key in keys]
        self._by_key = {key: nid for key, nid in zip(self.keys, self.ids)}
        self._hnsw: NumpyHNSW | None = None
        self._usearch = None
        if build_index:
            self._open_indexes()

    def _open_indexes(self) -> None:
        self._try_usearch()
        if self._usearch is None and 0 < len(self.ids) <= 5000 and self.vectors.ndim == 2:
            self._build_hnsw()

    def _build_hnsw(self) -> None:
        dim = self.vectors.shape[1] if self.vectors.ndim == 2 and self.vectors.shape[1] else 1
        self._hnsw = NumpyHNSW(dim)
        if len(self.vectors):
            self._hnsw.build(self.vectors)

    def _try_usearch(self) -> None:
        if self.vectors.ndim != 2 or not len(self.vectors) or not self.vectors.shape[1]:
            return
        try:
            index = _new_usearch(self.vectors.shape[1])
            _usearch_add(index, self.keys, self.vectors)
        except ImportError:
            return
        except Exception:
            return
        self._usearch = index

    def adopt_usearch(self, previous: AnnStore, removed: list[str], upserted: list[str]) -> None:
        """Delete and insert keys on an existing usearch index instead of rebuilding it."""
        if previous._usearch is None:
            self._open_indexes()
            return
        drop = [previous.keys[previous._pos[nid]] for nid in removed + upserted if nid in previous._pos]
        try:
            _usearch_remove(previous._usearch, drop)
            if upserted:
                rows = np.vstack([
                    np.asarray(self.vector_for(nid), dtype=np.float32).reshape(1, -1)
                    for nid in upserted
                ])
                _usearch_add(previous._usearch, [self.keys[self._pos[nid]] for nid in upserted], rows)
            self._usearch = previous._usearch
        except Exception:
            self._usearch = None
            self._open_indexes()

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if k <= 0 or not self.ids:
            return []
        vector = _norm(vector)[0]
        if self._usearch is not None:
            try:
                found = self._search_usearch(vector, k)
                if found:
                    return found
            except Exception:
                pass
        if self._hnsw is not None:
            return [
                (self.ids[pos], dist)
                for pos, dist in self._hnsw.search(vector, k)
                if pos < len(self.ids)
            ]
        return self._brute(vector, k)

    def _search_usearch(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        matches = self._usearch.search(vector, min(k, len(self.ids)))
        keys = np.asarray(getattr(matches, "keys", [])).reshape(-1)
        dists = np.asarray(getattr(matches, "distances", [])).reshape(-1)
        out = []
        for key, dist in zip(keys, dists):
            nid = self._by_key.get(int(key))
            if nid is not None:
                out.append((nid, float(dist)))
        return out

    def brute(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        return self._brute(_norm(vector)[0], k)

    def _brute(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.vectors.ndim != 2 or not len(self.vectors) or vector.shape[0] != self.vectors.shape[1]:
            return []
        dists = 1.0 - self.vectors @ vector
        k = min(k, len(dists))
        picked = np.argpartition(dists, k - 1)[:k]
        order = picked[np.argsort(dists[picked])]
        return [(self.ids[int(index)], float(dists[index])) for index in order]

    def vector_for(self, nid: str) -> np.ndarray | None:
        pos = self._pos.get(nid)
        if pos is None:
            return None
        return self.vectors[pos]

    def save_usearch(self, folder: Path) -> None:
        target = folder / "index.usearch"
        if self._usearch is None:
            if target.is_file():
                target.unlink()
            return
        temporary = folder / "index.usearch.tmp"
        self._usearch.save(str(temporary))
        temporary.replace(target)

    def load_usearch(self, folder: Path) -> None:
        path = folder / "index.usearch"
        if not path.is_file() or self.vectors.ndim != 2 or not len(self.vectors):
            self._try_usearch()
            return
        try:
            Index = _import_usearch_index()
            self._usearch = Index.restore(str(path))
        except Exception:
            self._usearch = None
            self._try_usearch()


_CACHE: dict[str, tuple[tuple[int, int, int], AnnStore]] = {}
POOL = 50


def _ann_dir(root: Path) -> Path:
    return root / ".cartograph" / "ann"


def _lexical_path(root: Path) -> Path:
    return _ann_dir(root) / "lexical.db"


def _backend_name(embedder: Embedder | TrigramEmbedder | None) -> str:
    if embedder is None or getattr(embedder, "kind", "") == "trigram":
        return "trigram"
    return f"{embedder.kind}:{embedder.name}"


def _cache_token(root: Path) -> tuple[int, int, int] | None:
    folder = _ann_dir(root)
    meta = folder / "meta.json"
    if not meta.is_file():
        return None

    def _mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return 0

    return (_mtime(meta), _mtime(folder / "index.usearch"), _mtime(folder / "lexical.db"))


def _store_from_docs(docs: dict[str, str], embedder: Embedder | TrigramEmbedder) -> tuple[AnnStore, float]:
    ids = sorted(docs)
    texts = [docs[nid] for nid in ids]
    started = time.perf_counter()
    if texts:
        vectors = embedder.embed(texts)
    else:
        vectors = np.zeros((0, 64), dtype=np.float32)
    elapsed = time.perf_counter() - started
    hashes = {nid: text_hash(docs[nid]) for nid in ids}
    return AnnStore(ids, vectors, _backend_name(embedder), hashes), elapsed


def save_store(root: Path, store: AnnStore) -> None:
    folder = _ann_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "vectors.tmp.npy"
    np.save(temporary, store.vectors)
    temporary.replace(folder / "vectors.npy")
    dim = int(store.vectors.shape[1]) if store.vectors.ndim == 2 and len(store.vectors) else 0
    payload = {
        "text_version": TEXT_VERSION,
        "ids": store.ids,
        "keys": [format(key, "x") for key in store.keys],
        "backend": store.backend,
        "hashes": store.hashes,
        "dim": dim,
    }
    meta_tmp = folder / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(payload), encoding="utf-8")
    meta_tmp.replace(folder / "meta.json")
    store.save_usearch(folder)
    token = _cache_token(root)
    if token is not None:
        _CACHE[str(folder)] = (token, store)


def _read_store(root: Path) -> AnnStore | None:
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
    if int(meta.get("text_version") or 0) != TEXT_VERSION:
        return None
    ids = [str(nid) for nid in meta.get("ids") or []]
    if vectors.ndim == 2 and len(vectors) != len(ids):
        return None
    raw_keys = meta.get("keys") or []
    keys = [int(item, 16) for item in raw_keys] if len(raw_keys) == len(ids) else None
    store = AnnStore(
        ids,
        vectors,
        meta.get("backend") or "unknown",
        meta.get("hashes") or {},
        keys,
        build_index=False,
    )
    store.load_usearch(folder)
    if store._usearch is None and 0 < len(store.ids) <= 5000:
        store._build_hnsw()
    return store


def load_store(root: Path) -> AnnStore | None:
    token = _cache_token(root)
    if token is None:
        return None
    key = str(_ann_dir(root))
    cached = _CACHE.get(key)
    if cached and cached[0] == token:
        return cached[1]
    store = _read_store(root)
    if store is None:
        _CACHE.pop(key, None)
        return None
    _CACHE[key] = (token, store)
    return store


def build_store(graph, *, embedder: Embedder | TrigramEmbedder | None = None, root: Path | None = None) -> AnnStore:
    from graphify.cartograph_text import build_documents

    docs = build_documents(graph, root)
    store, _elapsed = _store_from_docs(docs, embedder or TrigramEmbedder())
    return store


def _empty_report(backend: str, *, skipped: bool) -> dict:
    return {
        "backend": backend,
        "persisted": False,
        "updated": 0,
        "added": 0,
        "modified": 0,
        "removed": 0,
        "unchanged": 0,
        "documents": 0,
        "skipped": skipped,
        "full_rebuild": False,
        "documents_s": 0.0,
        "embed_s": 0.0,
        "index_s": 0.0,
        "lexical_s": 0.0,
        "elapsed_s": 0.0,
    }


def sync_index(graph, root: Path | None, *, embedder: Embedder | TrigramEmbedder | None = None) -> dict:
    """Rebuild or incrementally refresh vectors and FTS rows. Only changed hashes are embedded."""
    from graphify.cartograph_lexical import LexicalIndex
    from graphify.cartograph_text import build_documents

    started = time.perf_counter()
    if embedder is None:
        embedder = load_embedder() or TrigramEmbedder()
    if root is None:
        return _empty_report(_backend_name(embedder), skipped=True)
    doc_started = time.perf_counter()
    docs = build_documents(graph, root)
    documents_s = time.perf_counter() - doc_started
    wanted = {nid: text_hash(text) for nid, text in docs.items()}
    backend = _backend_name(embedder)
    existing = load_store(root)
    lexical = LexicalIndex(_lexical_path(root))

    def _finish(store: AnnStore, *, added: int, modified: int, removed: int, full: bool, embed_s: float, index_s: float, lexical_s: float) -> dict:
        unchanged = max(0, len(wanted) - added - modified)
        return {
            "backend": store.backend,
            "persisted": True,
            "updated": added + modified,
            "added": added,
            "modified": modified,
            "removed": removed,
            "unchanged": unchanged,
            "documents": len(wanted),
            "skipped": False,
            "full_rebuild": full,
            "documents_s": round(documents_s, 3),
            "embed_s": round(embed_s, 3),
            "index_s": round(index_s, 3),
            "lexical_s": round(lexical_s, 3),
            "elapsed_s": round(time.perf_counter() - started, 3),
        }

    needs_full = (
        existing is None
        or existing.backend != backend
        or existing.vectors.ndim != 2
        or (len(existing.ids) and existing.vectors.shape[1] == 0)
    )
    if needs_full:
        index_started = time.perf_counter()
        store, embed_s = _store_from_docs(docs, embedder)
        index_s = time.perf_counter() - index_started - embed_s
        lex_started = time.perf_counter()
        lexical.rebuild(docs)
        lexical_s = time.perf_counter() - lex_started
        save_store(root, store)
        return _finish(store, added=len(store.ids), modified=0, removed=0, full=True, embed_s=embed_s, index_s=max(0.0, index_s), lexical_s=lexical_s)

    assert existing is not None
    delta = diff_hashes(existing.hashes, wanted)
    added, modified, removed = delta["added"], delta["modified"], delta["removed"]
    if not added and not modified and not removed:
        lexical_s = 0.0
        if lexical.count() != len(wanted):
            lex_started = time.perf_counter()
            lexical.rebuild(docs)
            lexical_s = time.perf_counter() - lex_started
        return _finish(existing, added=0, modified=0, removed=0, full=False, embed_s=0.0, index_s=0.0, lexical_s=lexical_s)
    # A large edit is one batched encode. Incremental usearch updates stay for the small set.
    if len(added) + len(modified) + len(removed) > max(500, len(wanted) // 5):
        index_started = time.perf_counter()
        store, embed_s = _store_from_docs(docs, embedder)
        index_s = time.perf_counter() - index_started - embed_s
        lex_started = time.perf_counter()
        lexical.rebuild(docs)
        lexical_s = time.perf_counter() - lex_started
        save_store(root, store)
        return _finish(
            store,
            added=len(added),
            modified=len(modified),
            removed=len(removed),
            full=True,
            embed_s=embed_s,
            index_s=max(0.0, index_s),
            lexical_s=lexical_s,
        )
    upserted = added + modified
    embed_started = time.perf_counter()
    new_vecs = embedder.embed([docs[nid] for nid in upserted]) if upserted else np.zeros((0, existing.vectors.shape[1]), dtype=np.float32)
    embed_s = time.perf_counter() - embed_started
    if upserted and (new_vecs.ndim != 2 or new_vecs.shape[1] != existing.vectors.shape[1]):
        store, embed_s = _store_from_docs(docs, embedder)
        lex_started = time.perf_counter()
        lexical.rebuild(docs)
        lexical_s = time.perf_counter() - lex_started
        save_store(root, store)
        return _finish(store, added=len(added), modified=len(modified), removed=len(removed), full=True, embed_s=embed_s, index_s=0.0, lexical_s=lexical_s)
    changed = set(upserted)
    keep = [nid for nid in existing.ids if nid in wanted and nid not in changed]
    ordered = keep + upserted
    if keep:
        kept = np.vstack([np.asarray(existing.vector_for(nid), dtype=np.float32).reshape(1, -1) for nid in keep])
        vectors = np.vstack([kept, new_vecs]) if len(upserted) else kept
    else:
        vectors = new_vecs
    previous_keys = dict(zip(existing.ids, existing.keys))
    index_started = time.perf_counter()
    store = AnnStore(ordered, vectors, existing.backend, wanted, _assign_keys(ordered, previous_keys), build_index=False)
    store.adopt_usearch(existing, removed, upserted)
    if store._usearch is None and store._hnsw is None and 0 < len(store.ids) <= 5000:
        store._build_hnsw()
    index_s = time.perf_counter() - index_started
    lex_started = time.perf_counter()
    lexical.delete_many(removed + modified)
    lexical.upsert_many([(nid, docs[nid]) for nid in upserted])
    lexical_s = time.perf_counter() - lex_started
    save_store(root, store)
    return _finish(store, added=len(added), modified=len(modified), removed=len(removed), full=False, embed_s=embed_s, index_s=index_s, lexical_s=lexical_s)


def rrf_fuse(*ranked: list[str], k: int = 60, limit: int = 20) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for row in ranked:
        for index, nid in enumerate(row):
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + index)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:limit]


def _rerank_enabled() -> bool:
    return os.environ.get("CARTOGRAPH_RERANK", "").strip().lower() in {"1", "true", "yes", "on"}


_RERANKER = None
_RERANKER_TRIED = False
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def load_reranker():
    """A small fastembed cross-encoder, or None when the package or model is absent."""
    global _RERANKER, _RERANKER_TRIED
    if _RERANKER_TRIED:
        return _RERANKER
    _RERANKER_TRIED = True
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError:
        return None
    name = (os.environ.get("CARTOGRAPH_RERANK_MODEL") or DEFAULT_RERANK_MODEL).strip()
    try:
        try:
            _RERANKER = TextCrossEncoder(model_name=name)
        except TypeError:
            _RERANKER = TextCrossEncoder(name)
    except Exception:
        _RERANKER = None
    return _RERANKER


def _as_score(item) -> float:
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        return float(item)
    for attr in ("score", "relevance"):
        if hasattr(item, attr):
            return float(getattr(item, attr))
    return float(item)


def _rerank(query: str, ids: list[str], texts: dict[str, str], limit: int) -> list[str]:
    model = load_reranker()
    if model is None or len(ids) < 2:
        return ids[:limit]
    documents = [texts.get(nid) or "" for nid in ids]
    try:
        raw = list(model.rerank(query, documents))
    except Exception:
        return ids[:limit]
    if len(raw) != len(ids):
        return ids[:limit]
    scores = [_as_score(item) for item in raw]
    order = sorted(range(len(ids)), key=lambda index: (-scores[index], ids[index]))
    return [ids[index] for index in order[:limit]]


def _query_vector(store: AnnStore, query: str) -> np.ndarray | None:
    if store.backend == "trigram":
        return np.asarray(trigram_embed(query), dtype=np.float32)
    embedder = load_embedder()
    if embedder is None or _backend_name(embedder) != store.backend:
        return None
    try:
        return np.asarray(embedder.embed([query])[0], dtype=np.float32)
    except Exception:
        return None


def _ann_ids(store: AnnStore | None, query: str, k: int) -> list[str]:
    if store is None or not store.ids or k <= 0:
        return []
    vector = _query_vector(store, query)
    if vector is None:
        return []
    if store.vectors.ndim == 2 and vector.shape[0] != store.vectors.shape[1]:
        return []
    return [nid for nid, _dist in store.search(vector, k)]


def _fragment_ids(graph, query: str, limit: int) -> tuple[list[str], set[str]]:
    # A long natural-language question is not a substring of a symbol label.
    if len(query) > 48:
        return [], set()
    from graphify.cartograph import _fragment_hits

    hits = _fragment_hits(graph, query)
    exact = {hit["id"] for hit in hits if hit.get("match") == "exact"}
    return [hit["id"] for hit in hits[:limit]], exact


def _prepare_search(graph, root: Path | None) -> tuple[AnnStore | None, object]:
    from graphify.cartograph_lexical import LexicalIndex
    from graphify.cartograph_text import build_documents

    if root is None:
        docs = build_documents(graph, None)
        embedder = load_embedder() or TrigramEmbedder()
        store, _elapsed = _store_from_docs(docs, embedder)
        lexical = LexicalIndex(None)
        lexical.rebuild(docs)
        return store, lexical
    store = load_store(root)
    lexical = LexicalIndex(_lexical_path(root))
    if store is not None and lexical.count() == len(store.ids):
        return store, lexical
    sync_index(graph, root)
    return load_store(root), LexicalIndex(_lexical_path(root))


def rank_nodes(
    graph,
    query: str,
    *,
    root: Path | None = None,
    store: AnnStore | None = None,
    lexical=None,
    mode: str | None = None,
    limit: int = 20,
    pool: int = POOL,
    rerank: bool = False,
) -> tuple[list[tuple[str, float]], str]:
    """Fuse BM25 and ANN with reciprocal rank fusion. ``mode`` selects one side."""
    from graphify.cartograph_text import is_file_node

    if mode not in {"ann", "bm25", "hybrid", "hybrid_rerank"}:
        mode = "hybrid_rerank" if rerank or _rerank_enabled() else "hybrid"
    elif mode == "hybrid" and (rerank or _rerank_enabled()):
        mode = "hybrid_rerank"
    if store is None or lexical is None:
        store, lexical = _prepare_search(graph, root)
    backend = store.backend if store is not None else "trigram"
    label = "bm25" if mode == "bm25" else backend if mode == "ann" else f"hybrid:{backend}"
    if mode == "hybrid_rerank":
        label = f"hybrid+rerank:{backend}"
    ann_ids = _ann_ids(store, query, limit if mode == "ann" else pool) if mode != "bm25" else []
    if mode == "ann":
        fused = rrf_fuse(ann_ids, limit=max(limit, pool))
    else:
        bm25_ids = lexical.search(query, limit if mode == "bm25" else pool) if lexical is not None and mode != "ann" else []
        if mode == "bm25":
            fused = rrf_fuse(bm25_ids, limit=max(limit, pool))
        else:
            fragment_ids, _exact = _fragment_ids(graph, query, pool) if graph is not None else ([], set())
            fused = rrf_fuse(bm25_ids, ann_ids, fragment_ids, limit=pool)
    scores = {nid: score for nid, score in fused}
    ids = [nid for nid, _score in fused]
    if graph is not None:
        ids = [nid for nid in ids if nid in graph and not is_file_node(graph.nodes[nid])]
    if mode == "hybrid_rerank":
        texts = lexical.fetch(ids) if lexical is not None else {}
        ids = _rerank(query, ids, texts, limit)
        return [(nid, round(1.0 / (1 + index), 6)) for index, nid in enumerate(ids[:limit])], label
    return [(nid, round(scores.get(nid, 0.0), 6)) for nid in ids[:limit]], label


def semantic_hits(
    graph,
    query: str,
    *,
    root: Path | None = None,
    limit: int = 20,
    mode: str | None = None,
    rerank: bool = False,
) -> tuple[list[dict], str]:
    """Hybrid symbol search used by ``graphify_find`` when semantic search is on."""
    from graphify.cartograph import _node_brief

    ranked, backend = rank_nodes(graph, query, root=root, mode=mode, limit=limit, rerank=rerank)
    _fragment_exact: set[str] = set()
    if len(query) <= 48:
        _ids, _fragment_exact = _fragment_ids(graph, query, 20)
    rows = []
    for nid, score in ranked:
        if nid not in graph:
            continue
        row = _node_brief(graph, nid)
        row["score"] = score
        row["match"] = "exact" if nid in _fragment_exact else "semantic"
        row["backend"] = backend
        rows.append(row)
    return rows, backend


def similar_nodes(graph, nid: str, *, root: Path | None = None, limit: int = 8) -> tuple[list[dict], str]:
    from graphify.cartograph import _node_brief

    if root is None:
        store = build_store(graph, embedder=TrigramEmbedder(), root=None)
        backend = store.backend
    else:
        from graphify.cartograph_text import _indexable

        store = load_store(root)
        data = graph.nodes[nid] if nid in graph else None
        missing = store is not None and nid not in store._pos and data is not None and _indexable(data)
        if store is None or missing:
            sync_index(graph, root)
            store = load_store(root)
        backend = store.backend if store is not None else "trigram"
    if store is None or nid not in store._pos:
        return [], backend
    vector = store.vector_for(nid)
    if vector is None:
        return [], backend
    hits = []
    for other, dist in store.search(vector, limit + 8):
        if other == nid or other not in graph:
            continue
        row = _node_brief(graph, other)
        row["distance"] = round(dist, 6)
        row["match"] = "semantic"
        hits.append(row)
        if len(hits) >= limit:
            break
    return hits, backend
