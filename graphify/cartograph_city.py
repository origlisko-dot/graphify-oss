# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Cartograph's city map: communities are regions, files are districts, symbols are buildings.

Positions are deterministic. The console draws this with canvas level-of-detail,
and the static GitHub Pages build embeds the same JSON.
"""

from __future__ import annotations

import math
from collections import defaultdict


def _why(label: str, degree: int, tested: bool, churn: int, violation: bool) -> str:
    parts = [f"{label} has {degree} graph connections"]
    if tested:
        parts.append("a linked test or a test file covers this area")
    else:
        parts.append("no linked test was found")
    if churn:
        parts.append(f"git history shows churn of {churn} added and removed lines")
    if violation:
        parts.append("an architecture rule flags an import here")
    if not tested and degree >= 3:
        parts.append("it matters because several things depend on it without a test")
    return ". ".join(parts) + "."


def build_city(graph, *, history: dict | None = None, violation_files: set[str] | None = None, max_buildings: int = 1200) -> dict:
    from graphify.cartograph import _is_file_node, _is_test_node
    from graphify.cartograph_history import file_signal

    if graph is None:
        return {"regions": [], "districts": [], "buildings": [], "commits": [], "legend": _legend()}
    violation_files = violation_files or set()
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    degrees = dict(graph.degree())
    for nid, data in graph.nodes(data=True):
        if _is_file_node(graph, nid):
            continue
        community = data.get("community")
        region = f"community {community}" if community is not None else "unclustered"
        source = str(data.get("source_file") or "unknown")
        groups[region][source].append(nid)

    regions_out = []
    districts = []
    buildings = []
    region_names = sorted(groups, key=lambda name: (-sum(len(v) for v in groups[name].values()), name))
    cols = max(1, math.ceil(math.sqrt(len(region_names) or 1)))
    rows = max(1, math.ceil((len(region_names) or 1) / cols))
    map_w, map_h = 1200.0, 800.0
    cell_w, cell_h = map_w / cols, map_h / rows
    hidden = 0
    for index, region_name in enumerate(region_names):
        col, row = index % cols, index // cols
        rx = col * cell_w + 10
        ry = row * cell_h + 10
        rw = cell_w - 20
        rh = cell_h - 20
        files = groups[region_name]
        file_names = sorted(files, key=lambda name: (-len(files[name]), name))
        fcols = max(1, math.ceil(math.sqrt(len(file_names) or 1)))
        frows = max(1, math.ceil((len(file_names) or 1) / fcols))
        gap = 6.0
        fw = max(8.0, (rw - gap * (fcols + 1)) / fcols)
        fh = max(8.0, (rh - gap * (frows + 1) - 16) / frows)
        tested_files = 0
        risky = 0
        for findex, filename in enumerate(file_names):
            fcol, frow = findex % fcols, findex // fcols
            dx = rx + gap + fcol * (fw + gap)
            dy = ry + 16 + gap + frow * (fh + gap)
            signal = file_signal(history, filename)
            nids = sorted(files[filename], key=lambda nid: (-degrees.get(nid, 0), nid))
            tested = any(_is_test_node(graph, nid) for nid in nids) or "/tests/" in filename.replace("\\", "/") or filename.split("/")[-1].startswith("test_")
            if tested:
                tested_files += 1
            violated = filename in violation_files or any(filename.endswith(item) or item.endswith(filename) for item in violation_files)
            if signal["churn"] >= 20 and not tested:
                risky += 1
            districts.append({
                "id": f"{region_name}:{filename}",
                "file": filename,
                "region": region_name,
                "x": round(dx, 1),
                "y": round(dy, 1),
                "w": round(fw, 1),
                "h": round(fh, 1),
                "symbols": len(nids),
                "churn": signal["churn"],
                "owner": signal["owner"],
                "tested": tested,
                "violation": violated,
                "risk": round(min(1.0, signal["churn"] / 80.0) + (0.35 if violated else 0) + (0.25 if not tested else 0), 3),
            })
            slots = nids[:8]
            hidden += max(0, len(nids) - len(slots))
            if not slots:
                continue
            bw = max(3.0, (fw - 4) / len(slots))
            for sindex, nid in enumerate(slots):
                if len(buildings) >= max_buildings:
                    hidden += 1
                    continue
                degree = int(degrees.get(nid, 0))
                data = graph.nodes[nid]
                label = str(data.get("label") or nid)
                height = max(fh * 0.45, min(fh - 6, fh * (0.45 + min(degree, 10) / 14)))
                own_test = _is_test_node(graph, nid)
                buildings.append({
                    "id": nid,
                    "label": label,
                    "file": filename,
                    "region": region_name,
                    "x": round(dx + 2 + sindex * bw, 1),
                    "y": round(dy + fh - height - 2, 1),
                    "w": round(max(2.0, bw - 1.5), 1),
                    "h": round(height, 1),
                    "degree": degree,
                    "tested": tested or own_test,
                    "churn": signal["churn"],
                    "owner": signal["owner"],
                    "violation": violated,
                    "why": _why(label, degree, tested or own_test, signal["churn"], violated),
                })
        regions_out.append({
            "id": region_name,
            "label": region_name,
            "x": round(rx, 1),
            "y": round(ry, 1),
            "w": round(rw, 1),
            "h": round(rh, 1),
            "files": len(file_names),
            "symbols": sum(len(v) for v in files.values()),
            "tested_files": tested_files,
            "risky_files": risky,
        })
    commits = []
    if history:
        for commit in (history.get("commits") or [])[:40]:
            commits.append({
                "sha": str(commit.get("sha") or "")[:7],
                "summary": commit.get("summary") or "",
                "files": commit.get("files") or [],
            })
    links = {}
    present = {item["id"] for item in buildings}
    for item in buildings:
        nid = item["id"]
        callers = []
        callees = []
        preds = graph.predecessors(nid) if graph.is_directed() else graph.neighbors(nid)
        for pred in preds:
            if pred in present:
                callers.append(pred)
        succs = graph.successors(nid) if graph.is_directed() else []
        for succ in succs:
            if succ in present:
                callees.append(succ)
        links[nid] = {"callers": callers[:6], "callees": callees[:6]}
    return {
        "width": map_w,
        "height": map_h,
        "regions": regions_out,
        "districts": districts,
        "buildings": buildings,
        "links": links,
        "hidden_symbols": hidden,
        "commits": commits,
        "legend": _legend(),
    }


def _legend() -> list[dict]:
    return [
        {"swatch": "#2f6f4e", "label": "Tested or a test file"},
        {"swatch": "#8d3b32", "label": "No linked test"},
        {"swatch": "#c47b2b", "label": "High churn"},
        {"swatch": "#8c2f39", "label": "Architecture-rule violation"},
        {"swatch": "#243044", "label": "Taller buildings have more connections"},
    ]
