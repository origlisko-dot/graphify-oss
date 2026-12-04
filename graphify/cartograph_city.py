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


def _chaikin(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) < 3:
        return points
    out = []
    for i, (x0, z0) in enumerate(points):
        x1, z1 = points[(i + 1) % len(points)]
        out.append((0.75 * x0 + 0.25 * x1, 0.75 * z0 + 0.25 * z1))
        out.append((0.25 * x0 + 0.75 * x1, 0.25 * z0 + 0.75 * z1))
    return out


def _inside(polygon: list[tuple[float, float]], x: float, z: float) -> bool:
    crossed = False
    j = len(polygon) - 1
    for i, (xi, zi) in enumerate(polygon):
        xj, zj = polygon[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / ((zj - zi) or 1e-9) + xi):
            crossed = not crossed
        j = i
    return crossed


def build_scene(graph, *, history: dict | None = None, violation_files: set[str] | None = None, max_buildings: int = 28000, territories: int = 36) -> dict:
    """World layout for the WebGL code city: organic community territories and towers."""
    import math
    from collections import defaultdict

    from graphify.cartograph import _is_file_node, _is_test_node
    from graphify.cartograph_history import file_signal

    empty = {
        "regions": [], "districts": [], "buildings": [], "links": {}, "edges": [],
        "legend": _web_legend(), "width": 200, "height": 200, "commits": [], "hidden_symbols": 0,
    }
    if graph is None or graph.number_of_nodes() == 0:
        return empty
    violation_files = violation_files or set()
    degrees = dict(graph.degree())
    by_comm: dict[str, list[str]] = defaultdict(list)
    for nid, data in graph.nodes(data=True):
        if _is_file_node(graph, nid):
            continue
        by_comm[str(data.get("community"))].append(nid)
    ranked = sorted(by_comm, key=lambda key: (-len(by_comm[key]), key))
    major = ranked[:territories]
    centroids: dict[str, tuple[float, float]] = {}
    for index, key in enumerate(major):
        angle = index * 2.399963
        radius = 6.0 * math.sqrt(index + 0.35)
        centroids[key] = (math.cos(angle) * radius, math.sin(angle) * radius)
    if not centroids:
        centroids["None"] = (0.0, 0.0)
        major = ["None"]
    # Grid Voronoi over the major centroids, then an angle-sorted organic outline.
    xs = [p[0] for p in centroids.values()]
    zs = [p[1] for p in centroids.values()]
    span = max(max(xs) - min(xs), max(zs) - min(zs), 1.0)
    pad = span * 0.28 + 4
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_z, max_z = min(zs) - pad, max(zs) + pad
    grid = 96
    owned: dict[str, list[tuple[float, float]]] = {key: [] for key in major}
    keys = list(centroids)
    points = list(centroids.values())
    for gy in range(grid):
        z = min_z + (max_z - min_z) * gy / (grid - 1)
        for gx in range(grid):
            x = min_x + (max_x - min_x) * gx / (grid - 1)
            best_i = 0
            best_d = 1e18
            for i, (cx, cz) in enumerate(points):
                d = (x - cx) ** 2 + (z - cz) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            owned[keys[best_i]].append((x, z))
    regions = []
    polygons: dict[str, list[tuple[float, float]]] = {}
    for key in major:
        cells = owned[key]
        cx, cz = centroids[key]
        if len(cells) < 3:
            ring = [(cx + math.cos(a) * 3, cz + math.sin(a) * 3) for a in (i * math.tau / 8 for i in range(8))]
        else:
            ring = sorted(cells, key=lambda p: math.atan2(p[1] - cz, p[0] - cx))
            # Keep a few dozen outline samples so the mesh stays light.
            step = max(1, len(ring) // 28)
            ring = ring[::step]
            ring = _chaikin(_chaikin(ring))
        polygons[key] = ring
        hue = (hash(key) % 360) / 360
        regions.append({
            "id": key,
            "label": f"community {key}",
            "x": cx, "z": cz, "w": 1, "h": 1,
            "polygon": [[round(x, 2), round(z, 2)] for x, z in ring],
            "hue": round(hue, 4),
            "symbols": len(by_comm[key]),
            "files": len({str(graph.nodes[n].get("source_file") or "") for n in by_comm[key]}),
        })
    # Nearest major community for nodes that live in a small cluster.
    def _home(key: str) -> str:
        if key in polygons:
            return key
        return min(major, key=lambda item: (centroids[item][0]) ** 2 + (centroids[item][1]) ** 2)

    shown: list[tuple[int, str]] = []
    for key, nids in by_comm.items():
        for nid in nids:
            shown.append((int(degrees.get(nid, 0)), nid))
    shown.sort(key=lambda item: (-item[0], item[1]))
    hidden = max(0, len(shown) - max_buildings)
    shown_ids = [nid for _deg, nid in shown[:max_buildings]]
    present = set(shown_ids)
    buildings = []
    file_counts: dict[str, int] = defaultdict(int)
    for nid in shown_ids:
        data = graph.nodes[nid]
        source = str(data.get("source_file") or "unknown")
        key = _home(str(data.get("community")))
        polygon = polygons.get(key) or [(0, 0), (1, 0), (0, 1)]
        cx, cz = centroids.get(key, (0.0, 0.0))
        slot = file_counts[source]
        file_counts[source] += 1
        seed = abs(hash(nid)) % 10000
        placed = None
        for attempt in range(10):
            ang = (seed + attempt * 47) / 10000 * math.tau
            rad = 0.4 + ((seed // 7 + attempt) % 100) / 100 * 3.2
            x = cx + math.cos(ang) * rad
            z = cz + math.sin(ang) * rad + (slot % 5) * 0.15
            if _inside(polygon, x, z) or attempt == 9:
                placed = (x, z)
                break
        x, z = placed or (cx, cz)
        degree = int(degrees.get(nid, 0))
        signal = file_signal(history, source)
        tested = _is_test_node(graph, nid) or "/tests/" in source.replace("\\", "/") or source.split("/")[-1].startswith("test_")
        violated = source in violation_files
        heat = 0.12 + (0.0 if tested else 0.48) + min(0.4, signal["churn"] / 120.0) + (0.25 if violated else 0)
        heat = max(0.0, min(1.0, heat))
        label = str(data.get("label") or nid)
        buildings.append({
            "id": nid,
            "label": label,
            "file": source,
            "x": round(x, 3),
            "z": round(z, 3),
            "h": round(0.35 + math.log1p(degree) * 0.85, 3),
            "heat": round(heat, 3),
            "degree": degree,
            "tested": tested,
            "churn": signal["churn"],
            "owner": signal["owner"],
            "violation": violated,
            "community": key,
            "why": (
                f"{label} in {source}. {degree} connections. "
                + ("A test covers this area. " if tested else "No linked test. ")
                + (f"Churn {signal['churn']}. " if signal["churn"] else "")
                + ("An architecture rule flags this file." if violated else "Taller towers are used by more of the system.")
            ),
        })
    links = {}
    edges = []
    callers: dict[str, list[str]] = defaultdict(list)
    callees: dict[str, list[str]] = defaultdict(list)
    for src, dst, data in graph.edges(data=True):
        if str(data.get("relation") or "") not in {"calls", "indirect_call", "call"}:
            continue
        if src not in present or dst not in present:
            continue
        if len(callees[src]) < 4:
            callees[src].append(dst)
        if len(callers[dst]) < 4:
            callers[dst].append(src)
        if len(edges) < 6000:
            edges.append([src, dst])
    for item in buildings:
        links[item["id"]] = {"callers": callers.get(item["id"], []), "callees": callees.get(item["id"], [])}
    commits = []
    if history:
        for commit in (history.get("commits") or [])[:30]:
            commits.append({"sha": str(commit.get("sha") or "")[:7], "summary": commit.get("summary") or "", "files": commit.get("files") or []})
    return {
        "width": round(max_x - min_x, 2),
        "height": round(max_z - min_z, 2),
        "regions": regions,
        "districts": [{"id": key, "file": key, "region": key} for key in major],
        "buildings": buildings,
        "links": links,
        "edges": edges,
        "hidden_symbols": hidden,
        "commits": commits,
        "legend": _web_legend(),
        "engine": "webgl",
    }


def _web_legend() -> list[dict]:
    return [
        {"swatch": "#1ee0a0", "label": "Cool towers have tests and little churn"},
        {"swatch": "#ff4d6d", "label": "Hot towers are untested or recently churned"},
        {"swatch": "#ffc14d", "label": "Amber pulse: high git churn"},
        {"swatch": "#3ee0ff", "label": "Cyan pulse: the agent read or wrote memory"},
        {"swatch": "#8b7cff", "label": "Violet flows: call edges from the selected tower"},
    ]

