"""Cartograph hosted MCP tools: callers, impact, memory, workspaces, detect_changes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import networkx as nx
import pytest

from graphify.cartograph import (
    GRAPH_OPTIONAL,
    REPO_SCOPED,
    dispatch,
    hosted_tool_specs,
    keep_memory,
    known_repositories,
    recall,
    register_repositories,
    remember,
    repository_required_message,
    resolve_repository,
    set_workspace,
)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    home = tmp_path / "cartograph-home"
    home.mkdir()
    monkeypatch.setenv("CARTOGRAPH_HOME", str(home))
    return home


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    nodes = [
        ("file_app", "app.py", "app.py", "L1"),
        ("greet", "greet", "app.py", "L1"),
        ("format_name", "format_name", "app.py", "L4"),
        ("file_lib", "lib.py", "lib.py", "L1"),
        ("helper", "helper", "lib.py", "L1"),
        ("file_test", "test_app.py", "tests/test_app.py", "L1"),
        ("test_greet", "test_greet", "tests/test_app.py", "L3"),
        ("test_format_name", "test_format_name", "tests/test_app.py", "L6"),
        ("calculate_total", "calculate_total", "app.py", "L8"),
    ]
    for nid, label, source, loc in nodes:
        graph.add_node(nid, label=label, source_file=source, source_location=loc, community=0)
    edges = [
        ("file_app", "greet", "defines", "EXTRACTED", "app.py", "L1"),
        ("file_app", "format_name", "defines", "EXTRACTED", "app.py", "L4"),
        ("greet", "format_name", "calls", "EXTRACTED", "app.py", "L2"),
        ("helper", "format_name", "calls", "EXTRACTED", "lib.py", "L2"),
        ("test_greet", "greet", "calls", "EXTRACTED", "tests/test_app.py", "L4"),
        ("test_format_name", "format_name", "calls", "EXTRACTED", "tests/test_app.py", "L7"),
        ("file_test", "file_app", "imports", "EXTRACTED", "tests/test_app.py", "L1"),
        ("file_lib", "helper", "defines", "EXTRACTED", "lib.py", "L1"),
    ]
    for src, dst, rel, conf, source, loc in edges:
        graph.add_edge(src, dst, relation=rel, confidence=conf, source_file=source, source_location=loc)
    return graph


def _call(name: str, arguments: dict, graph=None, root: Path | None = None) -> dict:
    if graph is None:
        graph = _graph()
    raw = dispatch(name, arguments, graph, graph_path=None, root=root, loaded=graph is not None)
    return json.loads(raw)


def test_hosted_specs_cover_the_contract():
    names = {spec["name"] for spec in hosted_tool_specs()}
    assert {
        "setup_status", "list_workspaces", "set_workspace", "list_repositories",
        "graphify_help", "graphify_find", "search", "fetch", "graphify_node",
        "graphify_rank_files", "graphify_callers", "graphify_callees", "graphify_trace",
        "graphify_file_neighbors", "graphify_imports_exports", "graphify_impact",
        "impact_and_risk", "graphify_tests_for", "graphify_expand", "graphify_find_seeds",
        "graphify_references", "graphify_render_subgraph", "recall", "memories_about",
        "remember", "detect_changes",
    } <= names
    assert "remember" in REPO_SCOPED
    assert "setup_status" in GRAPH_OPTIONAL
    assert "set_workspace" not in {spec["name"] for spec in hosted_tool_specs() if spec["read_only"]}


def test_find_callers_callees_and_trace():
    found = _call("graphify_find", {"name": "format_name"})
    assert found["resolved"] == "exact"
    assert any(hit["id"] == "format_name" for hit in found["matches"])

    callers = _call("graphify_callers", {"symbol": "format_name"})
    assert {row["id"] for row in callers["callers"]} == {"greet", "helper", "test_format_name"}
    assert all(row["dir"] == "in" for row in callers["callers"])
    assert "not a verdict" in callers["note"]

    callees = _call("graphify_callees", {"symbol": "greet"})
    assert [row["id"] for row in callees["callees"]] == ["format_name"]

    traced = _call("graphify_trace", {"src": "greet", "tgt": "format_name"})
    assert traced["paths"]
    assert [node["id"] for node in traced["paths"][0]] == ["greet", "format_name"]
    assert traced["resolved"]["src"] == "exact"


def test_ambiguous_name_does_not_guess():
    graph = nx.DiGraph()
    graph.add_node("run_a", label="run", source_file="a.py", source_location="L2")
    graph.add_node("run_b", label="run", source_file="b.py", source_location="L3")
    payload = _call("graphify_node", {"symbol": "run"}, graph=graph)
    assert payload["error"] == "ambiguous"
    assert {item["id"] for item in payload["candidates"]} == {"run_a", "run_b"}
    assert "nid" not in payload


def test_fuzzy_suggestion_is_flagged():
    payload = _call("graphify_node", {"symbol": "calculatetotal"})
    assert payload.get("resolved") == "fuzzy"
    assert payload["node"]["id"] == "calculate_total"


def test_impact_risk_and_tests():
    impact = _call("graphify_impact", {"target": "format_name", "include_risk": True})
    files = {group["src"]: group for group in impact["files"]}
    assert "app.py" in files
    assert any(node["label"] == "greet" and node["dir"] == "in" for node in files["app.py"]["nodes"])
    assert "lib.py" in impact["untested_hotspots"]
    assert "app.py" not in impact["untested_hotspots"]
    hotspot = {item["src"]: item for item in impact["hotspot_files"]}
    assert hotspot["lib.py"]["has_tests"] is False
    assert hotspot["app.py"]["has_tests"] is True

    same = _call("impact_and_risk", {"target": "format_name"})
    assert "untested_hotspots" in same

    tests = _call("graphify_tests_for", {"symbol": "greet"})
    assert {row["id"] for row in tests["tests"]} >= {"test_greet"}


def test_file_neighbors_imports_references_expand_render():
    neighbors = _call("graphify_file_neighbors", {"path": "app.py"})
    labels = {row["label"] for row in neighbors["symbols"]}
    assert {"greet", "format_name", "calculate_total"} <= labels
    neighbor_files = {row["src"] for row in neighbors["neighbor_files"]}
    assert "lib.py" in neighbor_files
    assert "tests/test_app.py" in neighbor_files

    imports = _call("graphify_imports_exports", {"path": "app.py"})
    assert any(edge["relation"] == "imports" and edge["dir"] == "in" for edge in imports["edges"])

    refs = _call("graphify_references", {"symbol": "format_name"})
    relations = {row["rel"] for row in refs["references"]}
    assert "calls" in relations
    assert "defines" in relations

    expanded = _call("graphify_expand", {"node": "greet", "depth": 1, "relations": ["calls"]})
    assert any(node["id"] == "format_name" for node in expanded["nodes"])

    rendered = _call("graphify_render_subgraph", {"nodes": ["greet"], "format": "mermaid"})
    assert "format_name" in rendered["mermaid"]
    assert rendered["mermaid"].startswith("graph LR")


def test_rank_files_and_seeds():
    ranked = _call("graphify_rank_files", {"question": "format_name"})
    assert ranked["files"]
    assert ranked["files"][0]["src"] == "app.py"
    seeds = _call("graphify_find_seeds", {"question": "format_name"})
    assert any(row["id"] == "format_name" for row in seeds["seeds"])


def test_search_fetch_and_node_body(tmp_path):
    (tmp_path / "app.py").write_text(
        "def greet():\n    return format_name('a')\n\ndef format_name(name):\n    return name.strip()\n",
        encoding="utf-8",
    )
    fetched = _call("fetch", {"id": "format_name"}, root=tmp_path)
    assert fetched["node"]["id"] == "format_name"
    assert fetched["body"] and "format_name" in fetched["body"]
    searched = _call("search", {"query": "greet"})
    assert "greet" in searched["ids"]


def test_memory_recall_keep_and_staleness(tmp_path):
    source = tmp_path / "app.py"
    source.write_text("def format_name(name):\n    return name\n", encoding="utf-8")
    saved = remember(
        "format_name in app.py trims display names",
        root=tmp_path,
        graph=_graph(),
    )
    assert saved["status"] == "suggested"
    assert "app.py" in saved["anchors"]["paths"]
    assert "format_name" in saved["anchors"]["symbols"]

    ranked = recall("display names", root=tmp_path)
    assert ranked["memories"][0]["id"] == saved["id"]
    assert ranked["memories"][0]["unverified"] is True
    assert ranked["memories"][0]["stale"] is False

    about = _call("memories_about", {"symbol": "format_name"}, root=tmp_path)
    assert about["memories"][0]["id"] == saved["id"]

    kept = keep_memory(saved["id"], root=tmp_path)
    assert kept["status"] == "kept"
    source.write_text("def format_name(name):\n    return name.strip()\n", encoding="utf-8")
    again = recall("display", root=tmp_path, symbols=["format_name"])
    assert again["memories"][0]["status"] == "kept"
    assert again["memories"][0]["stale"] is True


def test_workspaces_and_repository_choice(tmp_path):
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    alpha.mkdir()
    beta.mkdir()
    register_repositories([str(alpha), str(beta)])
    switched = set_workspace("team", make_default=True)
    assert switched["workspace"] == "team"
    # Re-add after the workspace switch so the rows live in the active workspace.
    register_repositories([str(alpha), str(beta)], workspace="team")
    known = known_repositories(alpha)
    assert {row["name"] for row in known} >= {"alpha", "beta"}
    message = repository_required_message(alpha)
    assert message is not None
    assert json.loads(message)["error"] == "repository_required"
    project, err = resolve_repository("beta", alpha)
    assert err is None
    assert project == str(beta.resolve())
    project, err = resolve_repository("alpha", alpha)
    assert project is None and err is None


def test_detect_changes_maps_a_hunk_to_the_symbol(tmp_path):
    app = tmp_path / "app.py"
    app.write_text(
        "def greet():\n    return format_name('a')\n\ndef format_name(name):\n    return name.strip()\n",
        encoding="utf-8",
    )
    subprocess.check_call(["git", "init"], cwd=tmp_path)
    subprocess.check_call(["git", "add", "app.py"], cwd=tmp_path)
    subprocess.check_call(
        ["git", "-c", "user.email=cartograph@example.com", "-c", "user.name=Cartograph", "commit", "-m", "init"],
        cwd=tmp_path,
    )
    app.write_text(
        "def greet():\n    return format_name('a')\n\ndef format_name(name):\n    return name.upper()\n",
        encoding="utf-8",
    )
    payload = _call("detect_changes", {}, root=tmp_path)
    assert "app.py" in payload["changed_files"]
    assert any(row["id"] == "format_name" for row in payload["changed_symbols"])
    assert "untested_hotspots" in payload


def test_help_and_setup():
    help_text = _call("graphify_help", {"topic": "tools"})
    assert "graphify_callers" in help_text["help"]
    status = _call("setup_status", {})
    assert status["ready"] is True
    assert status["product"] == "Cartograph"
    missing = json.loads(dispatch("setup_status", {}, None, graph_path=None, root=None, loaded=False))
    assert missing["ready"] is False
    assert "graphify extract" in missing["next_step"]


def _http_client():
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from graphify import serve as serve_mod

    return TestClient, serve_mod


def _write_graph(path: Path, graph: nx.DiGraph) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = []
    for nid, data in graph.nodes(data=True):
        nodes.append({"id": nid, **data})
    edges = []
    for src, dst, data in graph.edges(data=True):
        edges.append({"source": src, "target": dst, **data})
    path.write_text(json.dumps({"directed": True, "nodes": nodes, "edges": edges}), encoding="utf-8")


_INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def _session(client) -> dict:
    init = client.post("/mcp", headers=_HEADERS, json=_INIT)
    assert init.status_code == 200
    headers = {**_HEADERS, "mcp-session-id": init.headers.get("mcp-session-id")}
    client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return headers


def _tool(client, headers, name, arguments, rid=2) -> str:
    resp = client.post("/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": rid, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })
    assert resp.status_code == 200, resp.text
    return resp.json()["result"]["content"][0]["text"]


def test_http_lists_hosted_and_local_tools(tmp_path):
    TestClient, serve_mod = _http_client()
    graph_path = tmp_path / "graph.json"
    _write_graph(graph_path, _graph())
    app = serve_mod._build_http_app(str(graph_path), json_response=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        headers = _session(client)
        listed = client.post("/mcp", headers=headers, json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
        })
        names = {tool["name"] for tool in listed.json()["result"]["tools"]}
        assert {
            "query_graph", "get_node", "affected", "graph_stats", "shortest_path",
            "graphify_find", "graphify_callers", "graphify_impact", "remember",
            "detect_changes", "setup_status",
        } <= names
        for tool in listed.json()["result"]["tools"]:
            assert "project_path" in tool["inputSchema"]["properties"]
            assert "repository_id" in tool["inputSchema"]["properties"]
        found = json.loads(_tool(client, headers, "graphify_find", {"name": "format_name"}, 3))
        assert any(hit["id"] == "format_name" for hit in found["matches"])
        stats = _tool(client, headers, "graph_stats", {}, 4)
        assert "Nodes:" in stats
        stats_json = json.loads(_tool(client, headers, "graph_stats", {"format": "json"}, 5))
        assert stats_json["nodes"] == 9
        page = client.get("/cartograph")
        assert page.status_code == 200
        assert "Cartograph" in page.text


def test_http_repository_id_selects_a_repo(tmp_path):
    TestClient, serve_mod = _http_client()
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    _write_graph(alpha / "graphify-out" / "graph.json", _graph())
    other = nx.DiGraph()
    other.add_node("only_in_b", label="only_in_b", source_file="b.py", source_location="L1")
    _write_graph(beta / "graphify-out" / "graph.json", other)
    register_repositories([str(beta)])
    app = serve_mod._build_http_app(str(alpha / "graphify-out" / "graph.json"), json_response=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        headers = _session(client)
        merged = json.loads(_tool(client, headers, "graphify_find", {"name": "only_in_b"}, 2))
        assert any(hit["label"] == "only_in_b" for hit in merged["matches"])
        found = json.loads(_tool(
            client, headers, "graphify_find",
            {"name": "only_in_b", "repository_id": "beta"}, 3,
        ))
        assert any(hit["id"] == "only_in_b" for hit in found["matches"])
        page = client.get("/cartograph")
        assert "City map" in page.text
        city = client.get("/api/city")
        assert city.status_code == 200
        assert city.json()["regions"]


def test_reindex_hook_requires_a_key_and_can_dry_run(tmp_path):
    TestClient, serve_mod = _http_client()
    graph_path = tmp_path / "graph.json"
    _write_graph(graph_path, _graph())
    open_app = serve_mod._build_http_app(str(graph_path), json_response=True)
    with TestClient(open_app, base_url="http://127.0.0.1") as client:
        blocked = client.post("/hooks/reindex")
        assert blocked.status_code == 403
    locked = serve_mod._build_http_app(str(graph_path), api_key="s3cret", json_response=True)
    with TestClient(locked, base_url="http://127.0.0.1") as client:
        denied = client.post("/hooks/reindex")
        assert denied.status_code == 401
        dry = client.post(
            "/hooks/reindex",
            headers={"Authorization": "Bearer s3cret", "X-Cartograph-Dry-Run": "1"},
        )
        assert dry.status_code == 200
        body = dry.json()
        assert body["dry_run"] is True
        assert body["argv"][-1] == str(tmp_path.resolve())
