# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Cartograph's city map: communities are districts, files are lots, symbols are towers.

Positions are deterministic. Districts are rounded treemap slabs with streets
between them, and each file's towers sit on one grid. The console draws the
scene with WebGL. The static GitHub Pages build embeds the same JSON.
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


# Tower pitch inside a lot. Streets between community blocks are wider.
PITCH = 1.15
_ALLEY = 0.72
_PAD = 1.25
STREET = 2.85

# Risk ramps are cyan/ice -> amber -> deep orange, separated in lightness so
# the scale survives protanopia, deuteranopia, and tritanopia. Checked by
# theme_risk_distance (Viénot cone simulation + OKLab).
THEMES: dict[str, dict] = {
    "midnight": {
        "name": "Midnight neon",
        "dark": True,
        "ground": "#070B16",
        "fog": "#10182A",
        "healthy": "#5CDCFF",
        "mid": "#F5C445",
        "risk": "#B83814",
        "accent": "#FF4FD8",
        "accentText": "#1A0B16",
        "memory": "#B8F3FF",
        "street": "#1A2744",
        "district": "#10192C",
        "edge": "#5CDCFF",
        "text": "#E8EEF9",
        "muted": "#93A0B8",
        "panel": "rgba(12, 18, 34, 0.72)",
        "line": "rgba(186, 214, 255, 0.18)",
        "key": "#FFF6E8",
        "rim": "#8FD9FF",
        "bloom": 0.85,
        "threshold": 0.62,
        "shadow": 0.5,
    },
    "blueprint": {
        "name": "Blueprint",
        "dark": True,
        "ground": "#06101E",
        "fog": "#0C1C33",
        "healthy": "#F4F8FF",
        "mid": "#8EADD6",
        "risk": "#FF9E00",
        "accent": "#D6E6FF",
        "accentText": "#06101E",
        "memory": "#FFFFFF",
        "street": "#16304F",
        "district": "#0C1C33",
        "edge": "#E7F0FF",
        "text": "#E7F0FF",
        "muted": "#9BB6D4",
        "panel": "rgba(8, 20, 38, 0.74)",
        "line": "rgba(215, 230, 255, 0.22)",
        "key": "#F7FBFF",
        "rim": "#FFFFFF",
        "bloom": 0.7,
        "threshold": 0.7,
        "shadow": 0.55,
    },
    "daylight": {
        "name": "Daylight",
        "dark": False,
        "ground": "#E4EDF6",
        "fog": "#D5E2F0",
        "healthy": "#2B73B3",
        "mid": "#EB9E2E",
        "risk": "#8C2614",
        "accent": "#5B21B6",
        "accentText": "#FFFFFF",
        "memory": "#0F766E",
        "street": "#C5D5E6",
        "district": "#F7FAFC",
        "edge": "#2B73B3",
        "text": "#102033",
        "muted": "#4B5E74",
        "panel": "rgba(255, 255, 255, 0.78)",
        "line": "rgba(20, 40, 70, 0.14)",
        "key": "#FFFFFF",
        "rim": "#7DD3FC",
        "bloom": 0.35,
        "threshold": 0.78,
        "shadow": 0.32,
    },
}


def _hex_rgb(value: str) -> tuple[float, float, float]:
    text = value.lstrip("#")
    return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _srgb_to_linear(channel: float) -> float:
    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(channel: float) -> float:
    channel = min(1.0, max(0.0, channel))
    if channel <= 0.0031308:
        return 12.92 * channel
    return 1.055 * (channel ** (1.0 / 2.4)) - 0.055


# RGB <-> LMS (Hunt-Pointer-Estevez-style) and the Viénot 1999 cone collapses.
_LMS = (
    (0.31399022, 0.63951294, 0.04649755),
    (0.15537241, 0.75789446, 0.08670142),
    (0.01775239, 0.10944209, 0.87256922),
)
_LMS_INV = (
    (5.47221206, -4.64196011, 0.16963708),
    (-1.1252419, 2.29317094, -0.1678952),
    (0.02980165, -0.19318074, 1.16364789),
)
_OK_M1 = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_OK_M2 = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)


def _dot3(matrix: tuple, vector: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2] for row in matrix)  # type: ignore[return-value]


def simulate_colorblind(rgb: tuple[float, float, float], kind: str) -> tuple[float, float, float]:
    """Return sRGB under a full-severity cone deficiency. ``identity`` is a no-op."""
    if kind == "identity":
        return rgb
    linear = tuple(_srgb_to_linear(channel) for channel in rgb)
    long_c, medium, short = _dot3(_LMS, linear)  # type: ignore[arg-type]
    if kind == "protan":
        long_c = 1.05118294 * medium - 0.05116099 * short
    elif kind == "deutan":
        medium = 0.9513092 * long_c + 0.04866992 * short
    elif kind == "tritan":
        short = -0.86744736 * long_c + 1.86727089 * medium
    else:
        raise ValueError(kind)
    mixed = _dot3(_LMS_INV, (long_c, medium, short))
    return tuple(_linear_to_srgb(channel) for channel in mixed)  # type: ignore[return-value]


def _oklab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    linear = tuple(_srgb_to_linear(channel) for channel in rgb)
    lms = _dot3(_OK_M1, linear)  # type: ignore[arg-type]
    lms = tuple(max(channel, 0.0) ** (1.0 / 3.0) for channel in lms)
    return _dot3(_OK_M2, lms)  # type: ignore[return-value]


def oklab_distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    left, right = _oklab(a), _oklab(b)
    return math.sqrt(sum((left[i] - right[i]) ** 2 for i in range(3)))


def theme_risk_distance(theme_id: str) -> float:
    """Smallest OKLab distance among healthy/mid/risk, across normal and deficient vision."""
    theme = THEMES[theme_id]
    stops = [_hex_rgb(theme[name]) for name in ("healthy", "mid", "risk")]
    worst = 1e9
    for left in range(len(stops)):
        for right in range(left + 1, len(stops)):
            for kind in ("identity", "protan", "deutan", "tritan"):
                distance = oklab_distance(
                    simulate_colorblind(stops[left], kind),
                    simulate_colorblind(stops[right], kind),
                )
                worst = min(worst, distance)
    return worst

# Tower pitch is constant so every district reads as the same city, not a scatter.
_PITCH = 0.86
_FILE_GAP = 0.7
_STREET = 1.9


def _worst_ratio(row: list[float], length: float) -> float:
    if not row or length <= 0:
        return math.inf
    total = sum(row)
    if total <= 0:
        return math.inf
    worst = 0.0
    for size in row:
        if size <= 0:
            return math.inf
        aspect = max((length * length * size) / (total * total), (total * total) / (length * length * size))
        worst = max(worst, aspect)
    return worst


def _split_row(sizes: list[float], x: float, y: float, w: float, h: float):
    """Lay sizes along the short side. Returns rects and the leftover rectangle."""
    covered = sum(sizes)
    if w >= h:
        width = covered / h if h else covered
        rects = []
        cursor = y
        for size in sizes:
            height = size / width if width else 0.0
            rects.append((x, cursor, width, height))
            cursor += height
        return rects, (x + width, y, w - width, h)
    height = covered / w if w else covered
    rects = []
    cursor = x
    for size in sizes:
        width = size / height if height else 0.0
        rects.append((cursor, y, width, height))
        cursor += width
    return rects, (x, y + height, w, h - height)


def _squarify(sizes: list[float], x: float, y: float, w: float, h: float) -> list[tuple[float, float, float, float]]:
    """Squarified treemap. `sizes` stays in caller order (largest first)."""
    total = sum(sizes) or 1.0
    area = max(w, 1e-6) * max(h, 1e-6)
    scaled = [size * area / total for size in sizes]
    out: list[tuple[float, float, float, float]] = []

    def place(rest: list[float], rx: float, ry: float, rw: float, rh: float) -> None:
        if not rest:
            return
        rw = max(rw, 0.0)
        rh = max(rh, 0.0)
        if len(rest) == 1 or rw <= 1e-6 or rh <= 1e-6:
            rects, _leftover = _split_row(rest, rx, ry, max(rw, 1e-6), max(rh, 1e-6))
            out.extend(rects)
            return
        mid = 1
        short = min(rw, rh)
        while mid < len(rest) and _worst_ratio(rest[:mid], short) >= _worst_ratio(rest[: mid + 1], short):
            mid += 1
        rects, leftover = _split_row(rest[:mid], rx, ry, rw, rh)
        out.extend(rects)
        place(rest[mid:], *leftover)

    place(scaled, x, y, w, h)
    return out


def _rounded_rect(x: float, z: float, w: float, d: float, radius: float, segments: int = 4) -> list[tuple[float, float]]:
    r = min(max(radius, 0.0), w * 0.5, d * 0.5)
    if w <= 0 or d <= 0:
        return [(x, z), (x + 1.0, z), (x, z + 1.0)]
    if r <= 0.04:
        return [(x, z), (x + w, z), (x + w, z + d), (x, z + d)]
    corners = (
        (x + w - r, z + r, -math.pi / 2, 0.0),
        (x + w - r, z + d - r, 0.0, math.pi / 2),
        (x + r, z + d - r, math.pi / 2, math.pi),
        (x + r, z + r, math.pi, 3 * math.pi / 2),
    )
    points: list[tuple[float, float]] = []
    for cx, cz, start, end in corners:
        for step in range(segments + 1):
            angle = start + (end - start) * step / segments
            points.append((cx + math.cos(angle) * r, cz + math.sin(angle) * r))
    return points


def _pack_blocks(files: list[tuple[str, list[str]]]) -> tuple[float, float, list[dict]]:
    """Shelf-pack each file as a square grid of towers. Coordinates are local."""
    specs = []
    total_cells = 0
    for filename, nids in files:
        count = max(1, len(nids))
        cols = max(1, math.ceil(math.sqrt(count)))
        rows = max(1, math.ceil(count / cols))
        specs.append((filename, nids, cols, rows))
        total_cells += cols * rows
    target = max(_PITCH, math.sqrt(total_cells or 1) * _PITCH * 1.12)
    cursor_x = 0.0
    cursor_z = 0.0
    row_depth = 0.0
    placed = []
    max_x = 0.0
    for filename, nids, cols, rows in specs:
        width = cols * _PITCH
        depth = rows * _PITCH
        if cursor_x > 0 and cursor_x + width > target + 0.01:
            cursor_z += row_depth + _FILE_GAP
            cursor_x = 0.0
            row_depth = 0.0
        placed.append({
            "file": filename,
            "nids": nids,
            "x": cursor_x,
            "z": cursor_z,
            "w": width,
            "d": depth,
            "cols": cols,
            "rows": rows,
        })
        cursor_x += width + _FILE_GAP
        row_depth = max(row_depth, depth)
        max_x = max(max_x, cursor_x - _FILE_GAP)
    return max(max_x, _PITCH), max(cursor_z + row_depth, _PITCH), placed


def _community_label(graph, key: str, nids: list[str]) -> str:
    if key == "other":
        return "Other communities"
    for nid in nids[:40]:
        name = graph.nodes[nid].get("community_name")
        if name:
            return str(name)
    if key in {"None", "none", ""}:
        return "Unclustered"
    return f"Community {key}"


def build_scene(graph, *, history: dict | None = None, violation_files: set[str] | None = None, max_buildings: int = 28000, territories: int = 36) -> dict:
    """World layout for the WebGL code city: rounded districts and a tower grid."""
    from graphify.cartograph import _is_file_node, _is_test_node
    from graphify.cartograph_history import file_signal

    empty = {
        "regions": [], "districts": [], "buildings": [], "links": {}, "edges": [],
        "legend": _web_legend(), "width": 200, "height": 200, "commits": [], "hidden_symbols": 0,
        "engine": "webgl", "layout": "grid", "pitch": _PITCH, "street": _STREET,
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
    if not by_comm:
        return empty
    ranked = [(int(degrees.get(nid, 0)), nid) for nids in by_comm.values() for nid in nids]
    ranked.sort(key=lambda item: (-item[0], item[1]))
    hidden = max(0, len(ranked) - max_buildings)
    present = {nid for _degree, nid in ranked[:max_buildings]}
    grouped: dict[str, list[str]] = defaultdict(list)
    for key, nids in by_comm.items():
        kept = [nid for nid in nids if nid in present]
        if kept:
            grouped[key] = kept
    order = sorted(grouped, key=lambda key: (-len(grouped[key]), key))
    if len(order) > territories:
        major = order[: territories - 1]
        groups = {key: grouped[key] for key in major}
        groups["other"] = [nid for key in order[territories - 1 :] for nid in grouped[key]]
        order = major + ["other"]
    else:
        groups = {key: grouped[key] for key in order}

    packs = []
    for key in order:
        files: dict[str, list[str]] = defaultdict(list)
        for nid in groups[key]:
            files[str(graph.nodes[nid].get("source_file") or "unknown")].append(nid)
        packed_files = []
        for filename in sorted(files, key=lambda name: (-len(files[name]), name)):
            nids = sorted(
                files[filename],
                key=lambda nid: (-int(degrees.get(nid, 0)), str(graph.nodes[nid].get("label") or ""), nid),
            )
            packed_files.append((filename, nids))
        width, depth, placed = _pack_blocks(packed_files)
        packs.append((key, width, depth, placed))

    areas = [max(width, _PITCH) * max(depth, _PITCH) for _key, width, depth, _placed in packs]
    map_w = math.sqrt(sum(areas) * 1.2)
    map_d = sum(areas) / map_w
    rects = _squarify(areas, 0.0, 0.0, map_w, map_d)
    regions = []
    districts = []
    buildings = []
    for index, ((key, pack_w, pack_d, placed), rect) in enumerate(zip(packs, rects)):
        rx, rz, rw, rd = rect
        gap = min(_STREET, rw * 0.28, rd * 0.28)
        inner_x = rx + gap / 2
        inner_z = rz + gap / 2
        inner_w = max(0.4, rw - gap)
        inner_d = max(0.4, rd - gap)
        # Prefer a constant tower size. Scale down only when the cell is tighter than the pack.
        scale = min(1.0, inner_w / pack_w if pack_w else 1.0, inner_d / pack_d if pack_d else 1.0)
        scale = max(scale, 0.45)
        used_w = pack_w * scale
        used_d = pack_d * scale
        origin_x = inner_x + max(0.0, (inner_w - used_w) / 2)
        origin_z = inner_z + max(0.0, (inner_d - used_d) / 2)
        radius = min(1.05, inner_w * 0.18, inner_d * 0.18)
        polygon = _rounded_rect(inner_x, inner_z, inner_w, inner_d, radius)
        sample = groups[key]
        regions.append({
            "id": key,
            "label": _community_label(graph, key, sample),
            "x": round(inner_x + inner_w / 2, 3),
            "z": round(inner_z + inner_d / 2, 3),
            "w": round(inner_w, 3),
            "h": round(inner_d, 3),
            "polygon": [[round(px, 2), round(pz, 2)] for px, pz in polygon],
            "shade": round(0.94 + (index % 5) * 0.03, 3),
            "symbols": len(sample),
            "files": len(placed),
        })
        for block in placed:
            count = len(block["nids"])
            cols = block["cols"]
            rows = block["rows"]
            districts.append({
                "id": f"{key}:{block['file']}",
                "file": block["file"],
                "region": key,
                "x": round(origin_x + block["x"] * scale, 3),
                "z": round(origin_z + block["z"] * scale, 3),
                "w": round(block["w"] * scale, 3),
                "d": round(block["d"] * scale, 3),
                "symbols": count,
            })
            for slot, nid in enumerate(block["nids"]):
                col = slot % cols
                row = slot // cols
                local_x = (col + 0.5) * _PITCH
                local_z = (row + 0.5) * _PITCH
                if row == rows - 1:
                    short = count - (rows - 1) * cols
                    local_x += (cols - short) * _PITCH * 0.5
                data = graph.nodes[nid]
                source = str(data.get("source_file") or "unknown")
                degree = int(degrees.get(nid, 0))
                signal = file_signal(history, source)
                tested = _is_test_node(graph, nid) or "/tests/" in source.replace("\\", "/") or source.split("/")[-1].startswith("test_")
                violated = source in violation_files or any(
                    bool(item) and (source.endswith(item) or item.endswith(source))
                    for item in violation_files
                )
                heat = 0.12 + (0.0 if tested else 0.48) + min(0.4, signal["churn"] / 120.0) + (0.25 if violated else 0)
                heat = max(0.0, min(1.0, heat))
                label = str(data.get("label") or nid)
                buildings.append({
                    "id": nid,
                    "label": label,
                    "file": source,
                    "x": round(origin_x + (block["x"] + local_x) * scale, 3),
                    "z": round(origin_z + (block["z"] + local_z) * scale, 3),
                    "h": round(0.42 + math.log1p(degree) * 1.15, 3),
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
    links: dict[str, dict[str, list[str]]] = {}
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
            commits.append({
                "sha": str(commit.get("sha") or "")[:7],
                "summary": commit.get("summary") or "",
                "files": commit.get("files") or [],
            })
    return {
        "width": round(map_w, 2),
        "height": round(map_d, 2),
        "regions": regions,
        "districts": districts,
        "buildings": buildings,
        "links": links,
        "edges": edges,
        "hidden_symbols": hidden,
        "commits": commits,
        "legend": _web_legend(),
        "engine": "webgl",
        "layout": "grid",
        "pitch": _PITCH,
        "street": _STREET,
    }


def _web_legend() -> list[dict]:
    return [
        {"swatch": "#38E8FF", "label": "Cool towers are tested and quiet"},
        {"swatch": "#3F92FF", "label": "Electric blue is healthy code"},
        {"swatch": "#FFB020", "label": "Amber towers are untested or recently churned"},
        {"swatch": "#E8362B", "label": "Red towers are high churn or break a rule"},
        {"swatch": "#FF2BD6", "label": "Magenta flows are calls from the selected tower"},
    ]

