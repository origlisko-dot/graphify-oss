"""Identifier splitting, reciprocal rank fusion, and hash-incremental index updates."""

from __future__ import annotations

import json

import networkx as nx

from graphify.cartograph import dispatch, recall, remember
from graphify.cartograph_ann import (
    TrigramEmbedder,
    diff_hashes,
    load_store,
    rrf_fuse,
    sync_index,
)
from graphify.cartograph_lexical import LexicalIndex
from graphify.cartograph_text import expand_identifiers, query_tokens, split_identifier


def test_split_identifier_breaks_snake_and_camel_case():
    assert split_identifier("record_tool_call") == ["record", "tool", "call"]
    assert split_identifier("loadEmbedder") == ["load", "embedder"]
    assert split_identifier("HTTPSConnection") == ["https", "connection"]
    assert split_identifier("sha256Sum") == ["sha", "256", "sum"]
    assert split_identifier("alpha") == ["alpha"]
    assert query_tokens("loadEmbedder now") == ["load", "embedder", "now"]
    expanded = expand_identifiers("name: record_tool_call")
    assert "record tool call" in expanded


def test_rrf_prefers_the_document_both_lists_agree_on():
    fused = rrf_fuse(["alpha", "beta"], ["beta", "gamma"], limit=3)
    assert [nid for nid, _score in fused] == ["beta", "alpha", "gamma"]
    assert fused[0][1] > fused[1][1]


def test_diff_hashes_names_add_modify_and_delete():
    delta = diff_hashes({"a": "1", "b": "2", "c": "3"}, {"b": "2", "c": "9", "d": "4"})
    assert delta == {"added": ["d"], "modified": ["c"], "removed": ["a"]}


class _CountingEmbedder:
    kind = "trigram"
    name = "trigram"

    def __init__(self):
        self.batches: list[list[str]] = []

    def embed(self, texts: list[str]):
        self.batches.append(list(texts))
        return TrigramEmbedder().embed(texts)


def _two_node_graph(root):
    (root / "app.py").write_text(
        "def alpha():\n"
        "    '''Join two parts.'''\n"
        "    return 1\n"
        "\n"
        "def beta():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    graph = nx.DiGraph()
    graph.add_node("alpha", label="alpha()", source_file="app.py", source_location="L1", file_type="code")
    graph.add_node("beta", label="beta()", source_file="app.py", source_location="L5", file_type="code")
    return graph


def test_incremental_update_embeds_only_changed_nodes(tmp_path):
    graph = _two_node_graph(tmp_path)
    embedder = _CountingEmbedder()
    first = sync_index(graph, tmp_path, embedder=embedder)
    assert first["added"] == 2
    assert first["full_rebuild"] is True
    assert sum(len(batch) for batch in embedder.batches) == 2

    second = sync_index(graph, tmp_path, embedder=embedder)
    assert second["updated"] == 0
    assert second["unchanged"] == 2
    assert sum(len(batch) for batch in embedder.batches) == 2

    app = tmp_path / "app.py"
    app.write_text(app.read_text(encoding="utf-8").replace("Join two parts.", "Split the buffer."), encoding="utf-8")
    third = sync_index(graph, tmp_path, embedder=embedder)
    assert third["modified"] == 1
    assert third["added"] == 0
    assert third["full_rebuild"] is False
    assert sum(len(batch) for batch in embedder.batches) == 3
    assert len(embedder.batches[-1]) == 1
    assert "Split the buffer" in embedder.batches[-1][0]

    lexical = LexicalIndex(tmp_path / ".cartograph" / "ann" / "lexical.db")
    assert lexical.search("split the buffer", limit=5)[0] == "alpha"
    assert "alpha" not in lexical.search("join two parts", limit=5)

    graph.remove_node("beta")
    fourth = sync_index(graph, tmp_path, embedder=embedder)
    assert fourth["removed"] == 1
    # alpha's excerpt now runs to the end of the file, so that document changes too.
    assert fourth["modified"] == 1
    assert sum(len(batch) for batch in embedder.batches) == 4
    store = load_store(tmp_path)
    assert store is not None
    assert store.ids == ["alpha"]
    assert "beta" not in lexical.search("beta", limit=5)

    (tmp_path / "lib.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")
    graph.add_node("gamma", label="gamma()", source_file="lib.py", source_location="L1", file_type="code")
    fifth = sync_index(graph, tmp_path, embedder=embedder)
    assert fifth["added"] == 1
    assert fifth["modified"] == 0
    assert sum(len(batch) for batch in embedder.batches) == 5
    assert "gamma" in load_store(tmp_path).ids
    assert lexical.search("gamma", limit=5)[0] == "gamma"


def test_semantic_find_answers_from_the_docstring(tmp_path):
    (tmp_path / "app.py").write_text(
        "def format_name(name):\n"
        "    '''Trim whitespace around a display name before it is shown.'''\n"
        "    return name.strip()\n"
        "\n"
        "def calculate_total(items):\n"
        "    return sum(items)\n",
        encoding="utf-8",
    )
    graph = nx.DiGraph()
    graph.add_node("format_name", label="format_name()", source_file="app.py", source_location="L1", file_type="code")
    graph.add_node("calculate_total", label="calculate_total()", source_file="app.py", source_location="L5", file_type="code")
    sync_index(graph, tmp_path, embedder=TrigramEmbedder())
    found = json.loads(dispatch(
        "graphify_find",
        {"query": "trim whitespace around a display name", "semantic": True},
        graph,
        graph_path=None,
        root=tmp_path,
        loaded=True,
    ))
    assert found["resolved"] == "semantic"
    assert found["matches"][0]["id"] == "format_name"
    assert "format_name" not in "trim whitespace around a display name"


def test_a_reference_comment_does_not_end_the_function(tmp_path):
    from graphify.cartograph_text import build_documents

    (tmp_path / "app.js").write_text(
        "function alpha() {\n"
        "  // See ADR-0001\n"
        "  return authenticate(token)\n"
        "}\n"
        "\n"
        "function beta() {\n"
        "  return 0\n"
        "}\n",
        encoding="utf-8",
    )
    graph = nx.DiGraph()
    graph.add_node("alpha", label="alpha()", source_file="app.js", source_location="L1", file_type="code")
    graph.add_node("adr", label="ADR-0001", source_file="app.js", source_location="L2", file_type="doc_ref")
    graph.add_node("beta", label="beta()", source_file="app.js", source_location="L6", file_type="code")
    docs = build_documents(graph, tmp_path)
    assert "authenticate" in docs["alpha"]


def test_an_older_index_version_is_rebuilt(tmp_path):
    from graphify.cartograph_ann import TEXT_VERSION, load_store

    graph = _two_node_graph(tmp_path)
    sync_index(graph, tmp_path, embedder=TrigramEmbedder())
    meta_path = tmp_path / ".cartograph" / "ann" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["text_version"] == TEXT_VERSION
    meta["text_version"] = TEXT_VERSION - 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert load_store(tmp_path) is None


def test_excerpt_stops_at_the_next_definition(tmp_path):
    from graphify.cartograph_text import build_documents

    (tmp_path / "app.py").write_text(
        "def alpha():\n"
        "    return 1\n"
        "\n"
        "def authenticate(token):\n"
        "    '''Check the bearer token.'''\n"
        "    return token\n",
        encoding="utf-8",
    )
    graph = nx.DiGraph()
    graph.add_node("alpha", label="alpha()", source_file="app.py", source_location="L1", file_type="code")
    graph.add_node("authenticate", label="authenticate()", source_file="app.py", source_location="L4", file_type="code")
    docs = build_documents(graph, tmp_path)
    assert "bearer" not in docs["alpha"]
    assert "authenticate" not in docs["alpha"]
    assert "bearer" in docs["authenticate"]


def test_saving_without_usearch_drops_the_stale_native_index(tmp_path):
    from graphify.cartograph_ann import load_store, save_store

    graph = _two_node_graph(tmp_path)
    sync_index(graph, tmp_path, embedder=TrigramEmbedder())
    store = load_store(tmp_path)
    assert store is not None
    native = tmp_path / ".cartograph" / "ann" / "index.usearch"
    native.write_bytes(b"stale")
    store._usearch = None
    save_store(tmp_path, store)
    assert not native.exists()


def test_similar_indexes_a_symbol_the_store_does_not_have_yet(tmp_path, monkeypatch):
    from graphify.cartograph_ann import TrigramEmbedder as Trig
    from graphify.cartograph_ann import load_store, similar_nodes

    graph = _two_node_graph(tmp_path)
    sync_index(graph, tmp_path, embedder=TrigramEmbedder())
    (tmp_path / "lib.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")
    graph.add_node("gamma", label="gamma()", source_file="lib.py", source_location="L1", file_type="code")
    monkeypatch.setattr("graphify.cartograph_ann.load_embedder", lambda: Trig())
    similar_nodes(graph, "gamma", root=tmp_path)
    store = load_store(tmp_path)
    assert store is not None and "gamma" in store.ids


def test_recall_finds_a_note_with_no_shared_tokens(tmp_path, monkeypatch):
    import numpy as np

    class _Embedder:
        kind = "test"
        name = "fixed"
        calls: list[list[str]]

        def __init__(self):
            self.calls = []

        def embed(self, texts):
            self.calls.append(list(texts))
            rows = []
            for text in texts:
                if "vehicle" in text or "automobile" in text:
                    rows.append([1.0, 0.0, 0.0, 0.0])
                else:
                    rows.append([0.0, 1.0, 0.0, 0.0])
            return np.asarray(rows, dtype=np.float32)

    first = _Embedder()
    monkeypatch.setattr("graphify.cartograph_ann.load_embedder", lambda: first)
    note = remember("automobile repair instructions", root=tmp_path, graph=None)
    remember("weekly gardening notes", root=tmp_path, graph=None)
    ranked = recall("vehicle maintenance", root=tmp_path)
    assert note["id"] in {memory["id"] for memory in ranked["memories"]}

    class _Other(_Embedder):
        name = "other"

    second = _Other()
    monkeypatch.setattr("graphify.cartograph_ann.load_embedder", lambda: second)
    recall("vehicle maintenance", root=tmp_path)
    embedded = [text for batch in second.calls for text in batch]
    assert "automobile repair instructions" in embedded


def test_recall_matches_a_split_identifier(tmp_path):
    saved = remember("start_scheduler owns the daily refresh", root=tmp_path, graph=None)
    ranked = recall("start the scheduler", root=tmp_path)
    assert ranked["memories"]
    assert ranked["memories"][0]["id"] == saved["id"]
