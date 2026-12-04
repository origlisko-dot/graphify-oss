# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Fetch a graph published by the daily refresh, so a client need not re-index.

Specs:
  owner/repo                 GitHub raw cartograph-data branch
  owner/repo@branch          another branch
  https://example/graph.json a direct URL
  file:///abs/graph.json     local file, used by tests and air-gapped copies
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import urlopen


def remote_graph_urls(spec: str) -> list[str]:
    spec = spec.strip()
    if spec.startswith(("https://", "http://", "file://")):
        return [spec]
    branch = "cartograph-data"
    repo = spec
    if "@" in spec and "://" not in spec:
        repo, branch = spec.split("@", 1)
    owner, name = repo.split("/", 1)
    base = f"https://raw.githubusercontent.com/{owner}/{name}/{branch}"
    return [f"{base}/graph.json", f"{base}/refresh.json"]


def _read_bytes(url: str) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path))
        return path.read_bytes()
    with urlopen(url, timeout=60) as response:  # noqa: S310 - operator-supplied publish URL
        return response.read()


def fetch_remote_graph(spec: str, dest_dir: Path | None = None) -> Path:
    """Download graph.json (and refresh.json when present) and return the graph path."""
    from graphify.cartograph import cartograph_home

    dest = dest_dir or (cartograph_home() / "remote")
    dest.mkdir(parents=True, exist_ok=True)
    urls = remote_graph_urls(spec)
    graph_url = urls[0]
    data = _read_bytes(graph_url)
    graph_path = dest / "graph.json"
    graph_path.write_bytes(data)
    if len(urls) > 1:
        try:
            stamp = _read_bytes(urls[1])
            json.loads(stamp.decode("utf-8"))
            (dest / "refresh.json").write_bytes(stamp)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    elif graph_url.startswith("file:"):
        sibling = Path(unquote(urlparse(graph_url).path)).parent / "refresh.json"
        if sibling.is_file():
            shutil.copyfile(sibling, dest / "refresh.json")
    return graph_path
