"""OAuth, merged graphs, city map, activity, refresh, hooks, and CI."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import pytest

from graphify.cartograph import dispatch
from graphify.cartograph_activity import record_tool_call, redact, session_report, tool_kind
from graphify.cartograph_ci import impact_markdown
from graphify.cartograph_city import THEMES, build_city, build_scene, theme_risk_distance
from graphify.cartograph_history import collect_history, write_history
from graphify.cartograph_hooks import changed_files_from_push, sign_github, verify_github, verify_gitlab
from graphify.cartograph_install import install_clients
from graphify.cartograph_merge import merge_graphs
from graphify.cartograph_oauth import OAuthServer, pkce_s256
from graphify.cartograph_remote import fetch_remote_graph, remote_graph_urls
from graphify.cartograph_rules import check_graph
from graphify.cartograph_schedule import Scheduler, cron_matches, next_fire, refresh_repository
from graphify.cartograph_search import hybrid_hits


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("CARTOGRAPH_HOME", str(home))
    monkeypatch.setenv("CARTOGRAPH_ACTIVITY", "1")
    return home


def _pair(shared: str = "shared_symbol") -> tuple[nx.DiGraph, nx.DiGraph]:
    alpha = nx.DiGraph()
    alpha.add_node("caller", label="caller()", source_file="a.py", source_location="L1", community=0)
    alpha.add_node("shared", label=f"{shared}()", source_file="a.py", source_location="L8", community=0)
    alpha.add_edge("caller", "shared", relation="calls", confidence="EXTRACTED", source_file="a.py", source_location="L2")
    beta = nx.DiGraph()
    beta.add_node("shared", label=f"{shared}()", source_file="b.py", source_location="L3", community=0)
    return alpha, beta


def test_merged_graph_links_a_unique_symbol_across_repos():
    alpha, beta = _pair()
    merged, _communities = merge_graphs([("alpha", alpha), ("beta", beta)])
    callers = json.loads(dispatch(
        "graphify_callers", {"symbol": "beta::shared"}, merged, graph_path=None, root=None, loaded=True,
    ))
    assert any(row["id"] == "alpha::caller" for row in callers["callers"])
    traced = json.loads(dispatch(
        "graphify_trace",
        {"src": "alpha::caller", "tgt": "beta::shared"},
        merged,
        graph_path=None,
        root=None,
        loaded=True,
    ))
    assert traced["paths"]


def test_oauth_metadata_lists_s256(tmp_path):
    server = OAuthServer(tmp_path / "oauth.db", "s3cret")
    meta = server.authorization_metadata("http://127.0.0.1:8080")
    assert meta["code_challenge_methods_supported"] == ["S256"]
    assert "registration_endpoint" in meta


def test_oauth_authorization_code_and_refresh(tmp_path):
    server = OAuthServer(tmp_path / "oauth.db", "s3cret")
    client = server.register({
        "client_name": "test",
        "redirect_uris": ["http://127.0.0.1/callback"],
    })
    verifier = "a" * 50
    redirect = server.issue_code({
        "client_id": client["client_id"],
        "redirect_uri": "http://127.0.0.1/callback",
        "response_type": "code",
        "code_challenge": pkce_s256(verifier),
        "code_challenge_method": "S256",
        "state": "xyz",
    })
    code = redirect.split("code=")[1].split("&")[0]
    token = server.exchange({
        "grant_type": "authorization_code",
        "code": code,
        "code_verifier": verifier,
        "client_id": client["client_id"],
        "redirect_uri": "http://127.0.0.1/callback",
    })
    assert server.valid(token["access_token"])
    assert not server.valid("nope")
    with pytest.raises(ValueError):
        server.exchange({
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": "b" * 50,
            "client_id": client["client_id"],
            "redirect_uri": "http://127.0.0.1/callback",
        })
    refreshed = server.exchange({
        "grant_type": "refresh_token",
        "refresh_token": token["refresh_token"],
        "client_id": client["client_id"],
    })
    assert server.valid(refreshed["access_token"])
    assert not server.valid(token["access_token"])


def test_cron_next_fire_is_tomorrow_morning():
    moment = datetime(2026, 12, 4, 6, 30, tzinfo=timezone.utc)
    assert cron_matches("0 6 * * *", datetime(2026, 12, 4, 6, 0, tzinfo=timezone.utc))
    nxt = next_fire("0 6 * * *", moment)
    assert nxt == datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc)
    fired = {"n": 0}
    clock = Scheduler("0 6 * * *", lambda: fired.__setitem__("n", fired["n"] + 1))
    clock.next_at = moment
    assert clock.tick(moment) is True
    assert fired["n"] == 1
    assert clock.tick(moment) is False


def test_refresh_dry_run_does_not_need_a_built_graph(tmp_path):
    plan = refresh_repository(tmp_path, dry_run=True)
    assert plan["dry_run"] is True
    assert any("pull" in step for step in plan["steps"] if isinstance(step, list))


def test_history_owner_and_co_change(tmp_path):
    (tmp_path / "app.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "lib.py").write_text("print(2)\n", encoding="utf-8")
    subprocess.check_call(["git", "init"], cwd=tmp_path)
    subprocess.check_call(["git", "add", "app.py", "lib.py"], cwd=tmp_path)
    subprocess.check_call(
        ["git", "-c", "user.email=ada@example.com", "-c", "user.name=Ada", "commit", "-m", "pair"],
        cwd=tmp_path,
    )
    (tmp_path / "app.py").write_text("print(3)\n", encoding="utf-8")
    subprocess.check_call(["git", "add", "app.py"], cwd=tmp_path)
    subprocess.check_call(
        ["git", "-c", "user.email=ada@example.com", "-c", "user.name=Ada", "commit", "-m", "again"],
        cwd=tmp_path,
    )
    history = collect_history(tmp_path)
    assert history["files"]["app.py"]["owner"] == "Ada"
    assert history["files"]["app.py"]["churn"] >= 1
    assert any(item["path"] == "lib.py" for item in history["files"]["app.py"]["co_change"])
    written = write_history(tmp_path, max_commits=10)
    assert written["generated_at"]


def test_rules_flag_a_forbidden_import(tmp_path):
    graph = nx.DiGraph()
    graph.add_node("app", label="app.py", source_file="app/main.py", source_location="L1")
    graph.add_node("old", label="old.py", source_file="legacy/old.py", source_location="L1")
    graph.add_node("unused", label="unused()", source_file="app/main.py", source_location="L4")
    graph.add_edge("app", "old", relation="imports", confidence="EXTRACTED")
    (tmp_path / ".cartograph").mkdir()
    (tmp_path / ".cartograph" / "rules.json").write_text(json.dumps({
        "forbid": [{"name": "no-legacy", "source_glob": "app/**", "target_glob": "legacy/**"}],
    }), encoding="utf-8")
    report = check_graph(graph, tmp_path)
    assert report["ok"] is False
    assert report["violations"][0]["rule"] == "no-legacy"
    assert any(row["label"] == "unused()" for row in report["dead_code"])


def test_semantic_search_finds_a_reworded_name():
    graph = nx.DiGraph()
    graph.add_node("calc", label="calculate_total()", source_file="app.py", source_location="L2", community=0)
    hits = hybrid_hits(graph, "calculate total")
    assert hits and hits[0]["id"] == "calc"
    found = json.loads(dispatch(
        "graphify_find",
        {"name": "calculate total", "semantic": True},
        graph,
        graph_path=None,
        root=None,
        loaded=True,
    ))
    assert found["resolved"] == "semantic"
    assert found["ids"] == ["calc"]


def test_activity_redacts_secrets_and_summarizes_the_session():
    record_tool_call(
        "remember",
        {"text": "token sk-supersecretvalue", "api_key": "s3cret"},
        json.dumps({"summary": "saved", "id": "m1", "label": "note"}),
        3.2,
    )
    record_tool_call("recall", {"query": "token"}, json.dumps({"summary": "1 memory", "memories": []}), 1.1)
    report = session_report()
    blob = json.dumps(report)
    assert "sk-supersecretvalue" not in blob
    assert "s3cret" not in blob
    assert report["sessions"][0]["memories_written"] == 1
    assert report["sessions"][0]["memories_read"] == 1
    assert report["sessions"][0]["events"][0]["kind"] == "memory"
    assert report["sessions"][0]["events"][1]["kind"] == "memory"
    assert tool_kind("graphify_impact") == "impact"
    assert tool_kind("graphify_callers") == "call"
    assert redact({"password": "hunter2"})["password"] == "[redacted]"


def test_webhook_signatures_and_push_files():
    body = json.dumps({
        "commits": [{"added": ["app.py"], "modified": ["lib.py"], "removed": ["old.py"]}],
    }).encode()
    header = sign_github("s3cret", body)
    assert verify_github("s3cret", body, header)
    assert not verify_github("s3cret", body, "sha256=nope")
    assert verify_gitlab("s3cret", body, "s3cret", None)
    files = changed_files_from_push(json.loads(body))
    assert files == ["app.py", "lib.py", "old.py"]
    assert changed_files_from_push({"commits": [{"added": ["../etc/passwd"]}]}) == []


def test_remote_file_url_and_github_raw_urls(tmp_path):
    src = tmp_path / "pub"
    src.mkdir()
    (src / "graph.json").write_text('{"nodes": [], "edges": []}', encoding="utf-8")
    (src / "refresh.json").write_text('{"last_refresh": "2026-12-04T00:00:00+00:00"}', encoding="utf-8")
    fetched = fetch_remote_graph(src.joinpath("graph.json").as_uri(), tmp_path / "cache")
    assert json.loads(fetched.read_text())["nodes"] == []
    assert "last_refresh" in json.loads((tmp_path / "cache" / "refresh.json").read_text())
    urls = remote_graph_urls("acme/widget@main")
    assert urls[0].endswith("/acme/widget/main/graph.json")


def test_install_is_idempotent(tmp_path):
    graph = tmp_path / "graphify-out" / "graph.json"
    wrote = install_clients(tmp_path, graph, ["claude", "cursor", "codex"])
    install_clients(tmp_path, graph, ["claude", "cursor", "codex"])
    data = json.loads((tmp_path / ".mcp.json").read_text())
    assert data["mcpServers"]["cartograph"]["args"][-1] == str(graph.resolve())
    cursor = json.loads((tmp_path / ".cursor" / "mcp.json").read_text())
    assert "cartograph" in cursor["mcpServers"]
    text = (tmp_path / ".codex" / "config.toml").read_text()
    assert text.count("# cartograph-start") == 1
    assert len(wrote) == 3


def test_pr_impact_markdown_lists_callers():
    graph = nx.DiGraph()
    graph.add_node("greet", label="greet()", source_file="app.py", source_location="L1")
    graph.add_node("format_name", label="format_name()", source_file="app.py", source_location="L4")
    graph.add_edge("greet", "format_name", relation="calls", confidence="EXTRACTED", source_file="app.py", source_location="L2")
    text = impact_markdown(graph, ["app.py"])
    assert "Cartograph impact" in text
    assert "format_name()" in text
    assert "greet()" in text


def test_city_map_has_regions_districts_and_a_reason():
    graph = nx.DiGraph()
    graph.add_node("a", label="alpha()", source_file="app.py", source_location="L2", community=0)
    graph.add_node("b", label="beta()", source_file="app.py", source_location="L8", community=0)
    graph.add_node("c", label="gamma()", source_file="lib.py", source_location="L2", community=1)
    graph.add_edge("a", "b", relation="calls", confidence="EXTRACTED")
    city = build_city(graph)
    assert len(city["regions"]) == 2
    assert city["districts"]
    assert city["buildings"]
    assert "connections" in city["buildings"][0]["why"]
    assert city["links"]
    assert city["legend"]


def test_scene_lays_towers_on_a_rounded_grid():
    graph = nx.DiGraph()
    for index in range(6):
        graph.add_node(f"a{index}", label=f"alpha{index}()", source_file="app.py", community=0)
    for index in range(3):
        graph.add_node(f"b{index}", label=f"beta{index}()", source_file="lib.py", community=1)
    graph.add_node("t", label="test_alpha()", source_file="tests/test_app.py", community=0)
    graph.add_edge("a0", "a1", relation="calls", confidence="EXTRACTED")
    scene = build_scene(graph, territories=8)
    assert scene["layout"] == "grid"
    assert scene["engine"] == "webgl"
    assert scene["pitch"] > 0
    assert scene["street"] > 0
    assert len(scene["regions"]) == 2
    assert len(scene["regions"][0]["polygon"]) >= 16
    app = [item for item in scene["buildings"] if item["file"] == "app.py"]
    xs = sorted({round(item["x"], 3) for item in app})
    gaps = [round(xs[i + 1] - xs[i], 3) for i in range(len(xs) - 1)]
    assert len(xs) >= 2
    assert max(gaps) - min(gaps) < 0.05
    boxes = []
    for region in scene["regions"]:
        px = [point[0] for point in region["polygon"]]
        pz = [point[1] for point in region["polygon"]]
        boxes.append((min(px), min(pz), max(px), max(pz)))
    first, second = boxes
    separated = (
        first[2] <= second[0] + 0.05
        or second[2] <= first[0] + 0.05
        or first[3] <= second[1] + 0.05
        or second[3] <= first[1] + 0.05
    )
    assert separated
    tested = next(item for item in scene["buildings"] if item["file"].startswith("tests/"))
    untested = next(item for item in scene["buildings"] if item["file"] == "app.py")
    assert tested["heat"] < untested["heat"]
    assert scene["links"]["a0"]["callees"] == ["a1"]
    assert app[0]["scale"] > 0


def _inside(polygon, x, z):
    crossed = False
    j = len(polygon) - 1
    for i, (xi, zi) in enumerate(polygon):
        xj, zj = polygon[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / ((zj - zi) or 1e-9) + xi):
            crossed = not crossed
        j = i
    return crossed


def test_tight_districts_keep_scaled_towers_inside():
    graph = nx.DiGraph()
    for count, community, filename in ((100, 0, "big.py"), (10, 1, "mid.py"), (1, 2, "tiny.py")):
        for index in range(count):
            graph.add_node(f"{community}-{index}", label=f"n{index}()", source_file=filename, community=community)
    scene = build_scene(graph, territories=8)
    regions = {region["id"]: region for region in scene["regions"]}
    assert len(regions) == 3
    for building in scene["buildings"]:
        region = regions[building["community"]]
        assert _inside(region["polygon"], building["x"], building["z"])
        px = [point[0] for point in region["polygon"]]
        pz = [point[1] for point in region["polygon"]]
        assert min(px) - 0.05 <= building["x"] <= max(px) + 0.05
        assert min(pz) - 0.05 <= building["z"] <= max(pz) + 0.05
        assert 0 < building["scale"] <= 1
    big = [item for item in scene["buildings"] if item["file"] == "big.py"]
    same_row = [item for item in big if item["z"] == big[0]["z"]]
    xs = sorted(item["x"] for item in same_row)
    gaps = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    assert gaps
    assert max(abs(gap - scene["pitch"] * big[0]["scale"]) for gap in gaps) < 0.02


def test_violation_flag_does_not_follow_a_filename_suffix():
    graph = nx.DiGraph()
    graph.add_node("api", label="handler()", source_file="api.py", community=0)
    graph.add_node("test", label="check()", source_file="test_api.py", community=0)
    graph.add_node("legacy", label="old()", source_file="legacy.py", community=1)
    graph.add_node("mine", label="mine()", source_file="old_api.py", community=1)
    scene = build_scene(graph, violation_files={"test_api.py", "old_api.py"})
    by_file = {item["file"]: item for item in scene["buildings"]}
    assert by_file["test_api.py"]["violation"] is True
    assert by_file["old_api.py"]["violation"] is True
    assert by_file["api.py"]["violation"] is False
    assert by_file["legacy.py"]["violation"] is False
    assert by_file["api.py"]["heat"] == pytest.approx(0.60)
    assert by_file["old_api.py"]["heat"] == pytest.approx(0.85)


def test_theme_risk_colors_stay_distinct_for_every_kind_of_color_vision():
    assert set(THEMES) == {"midnight", "blueprint", "daylight"}
    for theme_id in THEMES:
        assert theme_risk_distance(theme_id) >= 0.15, theme_id


def test_hnsw_recall_matches_brute_force():
    import numpy as np
    from graphify.cartograph_ann import NumpyHNSW

    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(300, 24)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = NumpyHNSW(24)
    index.build(vectors)
    recalls = []
    for query in vectors[::25]:
        approx = {i for i, _ in index.search(query, 10)}
        exact = {i for i, _ in index.brute(query, 10)}
        recalls.append(len(approx & exact) / 10)
    assert sum(recalls) / len(recalls) >= 0.9


def test_similar_falls_back_without_a_saved_model_index():
    graph = nx.DiGraph()
    graph.add_node("total", label="calculate_total()", source_file="a.py", source_location="L1")
    graph.add_node("tax", label="calculate_tax()", source_file="a.py", source_location="L8")
    graph.add_node("widget", label="unrelated_widget()", source_file="b.py", source_location="L2")
    payload = json.loads(dispatch(
        "graphify_similar", {"symbol": "calculate_total"}, graph, graph_path=None, root=None, loaded=True,
    ))
    assert payload["similar"]
    assert payload["similar"][0]["id"] == "tax"
    assert payload["backend"]


def test_console_is_webgl_and_city_has_territories(tmp_path):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient
    from graphify import serve as serve_mod
    from graphify.cartograph_console import console_html

    page = console_html()
    assert "webgl2" in page
    assert "minimap" in page
    assert "This is a code city" in page
    assert "Midnight neon" in page
    assert 'data-theme-pick="blueprint"' in page
    assert 'data-theme-pick="daylight"' in page
    assert "bloom" in page
    assert "function bezier" in page
    assert "in vec4 spark" in page
    assert "in vec4 sample" not in page
    assert "quad(v, bottom[i], top[i], top[j], bottom[j], 0)" in page
    assert "corner.x * s" in page
    assert "bezier(from, to, i / 24)" in page
    assert "[other, selected]" in page
    assert "function flowReach" in page
    assert "dist > reach" in page
    assert "Farther calls, not drawn across the city" in page
    assert "function advanceParticles" in page
    assert 'id="scrub"' in page
    assert "Replay the session" in page
    assert "#8B7CFF" in page and "#5CFFF2" in page and "#FFB020" in page
    assert "uAmber" in page
    assert 'pulses.delete("mem:" + id)' in page
    assert 'pulses.delete("impact:" + id)' in page
    assert "const FLOW_PARTICLES = 6" in page
    assert "ribbon.push" not in page
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({
        "directed": True,
        "nodes": [
            {"id": "a", "label": "alpha()", "source_file": "app.py", "source_location": "L1", "community": 0},
            {"id": "b", "label": "beta()", "source_file": "lib.py", "source_location": "L2", "community": 1},
        ],
        "edges": [{"source": "a", "target": "b", "relation": "calls", "confidence": "EXTRACTED"}],
    }), encoding="utf-8")
    app = serve_mod._build_http_app(str(graph), json_response=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        html = client.get("/cartograph")
        assert html.status_code == 200
        assert "webgl2" in html.text
        city = client.get("/api/city").json()
        assert city["engine"] == "webgl"
        assert city["regions"][0]["polygon"]
        assert city["buildings"]


def test_benchmark_reports_positive_times():
    from graphify.cartograph_search import benchmark

    result = benchmark(80)
    assert result["nodes"] == 81
    assert result["find_ms"] >= 0
    assert result["city_ms"] >= 0


def test_http_oauth_and_signed_hook(tmp_path):
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from graphify import serve as serve_mod

    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({
        "directed": True,
        "nodes": [{"id": "n", "label": "n()", "source_file": "a.py", "source_location": "L1", "community": 0}],
        "edges": [],
    }), encoding="utf-8")
    app = serve_mod._build_http_app(
        str(graph), json_response=True, api_key="s3cret", oauth=True, webhook_secret="hook",
    )
    with TestClient(app, base_url="http://127.0.0.1") as client:
        denied = client.post("/mcp", headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
        })
        assert denied.status_code == 401
        assert "resource_metadata" in denied.headers.get("www-authenticate", "")
        meta = client.get("/.well-known/oauth-authorization-server")
        assert meta.status_code == 200
        assert "S256" in meta.json()["code_challenge_methods_supported"]
        registered = client.post("/register", json={
            "client_name": "ide",
            "redirect_uris": ["http://127.0.0.1/callback"],
        })
        assert registered.status_code == 201
        verifier = "c" * 48
        approved = client.get("/authorize", params={
            "client_id": registered.json()["client_id"],
            "redirect_uri": "http://127.0.0.1/callback",
            "response_type": "code",
            "code_challenge": pkce_s256(verifier),
            "code_challenge_method": "S256",
            "state": "s",
        }, headers={"Authorization": "Bearer s3cret"}, follow_redirects=False)
        assert approved.status_code == 302
        code = approved.headers["location"].split("code=")[1].split("&")[0]
        token = client.post("/token", data={
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
            "client_id": registered.json()["client_id"],
            "redirect_uri": "http://127.0.0.1/callback",
        })
        assert token.status_code == 200
        assert token.json()["token_type"] == "Bearer"
        page = client.get("/cartograph", headers={"Authorization": "Bearer s3cret"})
        assert page.status_code == 200
        assert "City map" in page.text
        body = b'{"commits":[{"added":["a.py"],"modified":[],"removed":[]}]}'
        bad = client.post("/hooks/github", content=body, headers={"X-Hub-Signature-256": "sha256=nope"})
        assert bad.status_code == 401
        good = client.post("/hooks/github", content=body, headers={
            "X-Hub-Signature-256": sign_github("hook", body),
            "X-Cartograph-Dry-Run": "1",
        })
        assert good.status_code == 200
        assert good.json()["files"] == ["a.py"]
        assert good.json()["dry_run"] is True
