"""Index a fixture repo, serve it over HTTP, and call every hosted tool.

The client is the MCP Python SDK's streamable-HTTP session, not an in-process
ASGI test double. That is the path Claude Code, Cursor, and Codex use.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from graphify.cartograph import hosted_tool_specs

_LLM_ENV_KEYS = (
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "MOONSHOT_API_KEY", "DEEPSEEK_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_HOST",
    "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_ACCESS_KEY_ID",
    "CARTOGRAPH_API_KEY", "GRAPHIFY_API_KEY", "CARTOGRAPH_EMBED_URL",
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _env(home: Path, root: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _LLM_ENV_KEYS}
    env["PYTHONHASHSEED"] = "0"
    env["CARTOGRAPH_HOME"] = str(home)
    env["CARTOGRAPH_ACTIVITY"] = "1"
    env["PYTHONPATH"] = str(root)
    return env


def _write_fixture(root: Path) -> None:
    (root / "app.py").write_text(
        "def format_name(name):\n"
        "    \"\"\"Trim whitespace around a display name before it is shown.\"\"\"\n"
        "    return name.strip()\n"
        "\n"
        "def greet(name):\n"
        "    return 'hello ' + format_name(name)\n"
        "\n"
        "def calculate_total(items):\n"
        "    return sum(items)\n",
        encoding="utf-8",
    )
    (root / "lib.py").write_text(
        "from app import format_name\n"
        "\n"
        "def helper(name):\n"
        "    return format_name(name)\n",
        encoding="utf-8",
    )
    tests = root / "tests"
    tests.mkdir()
    (tests / "test_app.py").write_text(
        "from app import greet, format_name\n"
        "\n"
        "def test_greet():\n"
        "    assert greet('a') == 'hello a'\n"
        "\n"
        "def test_format_name():\n"
        "    assert format_name(' a ') == 'a'\n",
        encoding="utf-8",
    )
    (root / ".gitignore").write_text("graphify-out/\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=cartograph@example.com", "-c", "user.name=Cartograph", "commit", "-m", "init"],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _extract(root: Path, env: dict[str, str]) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "graphify", "extract", str(root), "--code-only", "--no-cluster"],
        cwd=root,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (root / "graphify-out" / "graph.json").is_file()


def _wait_ready(url: str, proc: subprocess.Popen, log: Path) -> None:
    deadline = time.time() + 30
    last = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"server exited {proc.returncode}\n{log.read_text(encoding='utf-8', errors='replace')}")
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = str(exc)
        time.sleep(0.15)
    raise AssertionError(f"server did not become ready ({last})\n{log.read_text(encoding='utf-8', errors='replace')}")


def _bare(label: str) -> str:
    return str(label or "").removesuffix("()")


def _labels(payload: dict, key: str) -> set[str]:
    return {_bare(row.get("label") or "") for row in payload.get(key) or []}


async def _call_all(url: str) -> dict[str, dict]:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with streamable_http_client(url) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            names = {tool.name for tool in listed.tools}
            expected = {spec["name"] for spec in hosted_tool_specs()}
            missing = expected - names
            assert not missing, f"server omitted hosted tools: {sorted(missing)}"

            calls = {
                "setup_status": {},
                "set_workspace": {"handle": "smoke", "make_default": True},
                "list_workspaces": {},
                "list_repositories": {},
                "graphify_help": {"topic": "tools"},
                "graphify_find": {"name": "format_name"},
                "graphify_find_nl": {"query": "trim whitespace around a display name", "semantic": True},
                "search": {"query": "greet"},
                "fetch": {"id": "format_name"},
                "graphify_node": {"symbol": "calculate_total"},
                "graphify_rank_files": {"question": "who formats a display name"},
                "graphify_callers": {"symbol": "format_name"},
                "graphify_callees": {"symbol": "greet"},
                "graphify_trace": {"src": "greet", "tgt": "format_name"},
                "graphify_file_neighbors": {"path": "app.py"},
                "graphify_imports_exports": {"path": "lib.py"},
                "graphify_impact": {"target": "format_name", "include_risk": True},
                "impact_and_risk": {"target": "format_name"},
                "graphify_tests_for": {"symbol": "greet"},
                "graphify_expand": {"node": "greet", "depth": 1},
                "graphify_find_seeds": {"question": "greeting a person by name"},
                "graphify_references": {"symbol": "format_name"},
                "graphify_render_subgraph": {"nodes": ["greet", "format_name"], "format": "mermaid"},
                "remember": {"text": "format_name owns display trimming", "symbols": ["format_name"]},
                "recall": {"query": "display trimming"},
                "memories_about": {"symbol": "format_name"},
                "detect_changes": {},
                "graphify_similar": {"symbol": "format_name"},
                "cartograph_check": {},
                "query_graph": {"question": "format_name"},
                "get_node": {"label": "format_name"},
                "affected": {"target": "format_name"},
                "god_nodes": {"top_n": 5},
                "graph_stats": {"format": "json"},
                "shortest_path": {"source": "greet", "target": "format_name"},
                "import_cycles": {},
                "get_neighbors": {"label": "greet"},
            }
            out: dict[str, dict] = {}
            for name, arguments in calls.items():
                tool = "graphify_find" if name == "graphify_find_nl" else name
                result = await session.call_tool(tool, arguments)
                assert not result.is_error, f"{name} is_error: {result}"
                text = "".join(getattr(block, "text", "") for block in result.content)
                assert text.strip(), f"{name} returned an empty body"
                if text.lstrip().startswith("{"):
                    out[name] = json.loads(text)
                    assert out[name].get("error") not in {"unknown_tool", "not_loaded"}, name
                else:
                    assert not text.lower().startswith("unknown tool"), text
                    out[name] = {"text": text}
            return out


@pytest.mark.serial
def test_http_smoke_calls_every_hosted_tool(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "fixture"
    root.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    _write_fixture(root)
    env = _env(home, repo)
    _extract(root, env)
    # An uncommitted edit inside greet, so detect_changes has a real hunk.
    app = (root / "app.py").read_text(encoding="utf-8")
    (root / "app.py").write_text(app.replace("hello ", "hi "), encoding="utf-8")

    port = _free_port()
    log = tmp_path / "server.log"
    graph = root / "graphify-out" / "graph.json"
    handle = log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "graphify.cartograph", "serve",
            "--transport", "http", "--host", "127.0.0.1", "--port", str(port),
            "--graph", str(graph),
        ],
        cwd=root,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    try:
        _wait_ready(f"http://127.0.0.1:{port}/cartograph", proc, log)
        payloads = asyncio.run(_call_all(f"http://127.0.0.1:{port}/mcp"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        handle.close()

    assert payloads["setup_status"]["ready"] is True
    assert payloads["setup_status"]["nodes"] > 0
    assert payloads["set_workspace"]["workspace"] == "smoke"
    assert payloads["list_workspaces"]["active"] == "smoke"
    assert any(row.get("name") == "fixture" or str(row.get("path", "")).endswith("fixture") for row in payloads["list_repositories"].get("repositories", []))

    find = payloads["graphify_find"]
    assert find["resolved"] == "exact"
    assert "format_name" in {_bare(hit["label"]) for hit in find["matches"]}
    natural = payloads["graphify_find_nl"]
    assert natural["resolved"] == "semantic"
    assert _bare(natural["matches"][0]["label"]) == "format_name"
    assert "format_name" not in "trim whitespace around a display name"

    assert "greet" in {_bare(hit["label"]) for hit in payloads["search"]["matches"]}
    assert _bare(payloads["fetch"]["node"]["label"]) == "format_name"
    assert "strip" in (payloads["fetch"].get("body") or "")
    assert _bare(payloads["graphify_node"]["node"]["label"]) == "calculate_total"

    callers = _labels(payloads["graphify_callers"], "callers")
    assert {"greet", "helper", "test_format_name"} <= callers
    assert [_bare(row["label"]) for row in payloads["graphify_callees"]["callees"]] == ["format_name"]
    path = payloads["graphify_trace"]["paths"][0]
    assert [_bare(node["label"]) for node in path] == ["greet", "format_name"]

    files = {row["src"] for row in payloads["graphify_impact"]["files"]}
    assert "app.py" in files
    assert "untested_hotspots" in payloads["impact_and_risk"]
    assert "test_greet" in _labels(payloads["graphify_tests_for"], "tests")
    assert payloads["graphify_render_subgraph"]["mermaid"]
    assert payloads["remember"]["status"] == "suggested"
    assert payloads["remember"]["id"]
    assert "display trimming" in json.dumps(payloads["recall"])
    assert "display trimming" in json.dumps(payloads["memories_about"])

    changed = payloads["detect_changes"]
    assert "app.py" in changed["changed_files"]
    assert any(_bare(row.get("label")) == "greet" for row in changed["changed_symbols"])

    assert payloads["graphify_similar"]["backend"]
    assert "summary" in payloads["cartograph_check"]
    assert "format_name" in payloads["query_graph"].get("text", json.dumps(payloads["query_graph"]))
    stats = payloads["graph_stats"]
    assert "Nodes:" in stats.get("text", "") or stats.get("nodes", 0) > 0
    shortest = payloads["shortest_path"].get("text", json.dumps(payloads["shortest_path"]))
    assert "format_name" in shortest
    assert "error:" not in shortest.lower()
    cycles = payloads["import_cycles"].get("text", json.dumps(payloads["import_cycles"]))
    assert cycles.strip()
