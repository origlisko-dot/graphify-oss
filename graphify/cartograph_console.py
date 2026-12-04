# Copyright 2026 Cartograph contributors.
# SPDX-License-Identifier: Apache-2.0
"""Cartograph web console: city map, search, node, impact, memory, wiki, ask, activity.

The page is self-contained. A static export embeds the city JSON so GitHub
Pages can show the map without the server. Live mode fetches /api/* and an
SSE stream of agent tool calls.
"""

from __future__ import annotations

import json
from pathlib import Path


def wiki_markdown(graph) -> str:
    if graph is None:
        return "# Cartograph wiki\n\nNo graph is loaded.\n"
    from collections import defaultdict

    groups: dict[str, list[str]] = defaultdict(list)
    for nid, data in graph.nodes(data=True):
        label = str(data.get("label") or nid)
        cid = data.get("community")
        groups[str(cid)].append(f"{label} ({data.get('source_file') or 'unknown'})")
    lines = [
        "# Cartograph wiki",
        "",
        "Generated from the code graph. Communities are the regions on the city map.",
        "",
        f"{graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges, {len(groups)} communities.",
        "",
    ]
    for cid, labels in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))[:40]:
        lines.append(f"## Community {cid}")
        lines.append("")
        for label in sorted(labels)[:30]:
            lines.append(f"- {label}")
        if len(labels) > 30:
            lines.append(f"- … {len(labels) - 30} more")
        lines.append("")
    return "\n".join(lines)


def console_html(*, static: dict | None = None, demo_activity: list | None = None) -> str:
    payload = {
        "city": static,
        "activity": demo_activity or [],
        "static": static is not None,
    }
    data = json.dumps(payload).replace("<", "\\u003c")
    return _PAGE.replace("/*__DATA__*/null", data)


def export_static(graph, root: Path, out_dir: Path, history: dict | None = None) -> Path:
    from graphify.cartograph_city import build_city
    from graphify.cartograph_rules import violation_files
    from graphify.cartograph_schedule import read_refresh_stamp, write_refresh_stamp

    out_dir.mkdir(parents=True, exist_ok=True)
    city = build_city(graph, history=history, violation_files=violation_files(graph, root))
    (out_dir / "city.json").write_text(json.dumps(city), encoding="utf-8")
    (out_dir / "wiki.md").write_text(wiki_markdown(graph), encoding="utf-8")
    stamp = read_refresh_stamp(root) or write_refresh_stamp(root)
    (out_dir / "refresh.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    graph_file = root / "graphify-out" / "graph.json"
    if graph_file.is_file():
        target = out_dir / "graph.json"
        if graph_file.resolve() != target.resolve():
            target.write_bytes(graph_file.read_bytes())
    report = root / "graphify-out" / "GRAPH_REPORT.md"
    if report.is_file():
        (out_dir / "GRAPH_REPORT.md").write_bytes(report.read_bytes())
    page = console_html(static=city)
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    return out_dir / "index.html"


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cartograph</title>
<style>
  :root {
    --paper: #f3ecdf;
    --ink: #1e2430;
    --muted: #5c6570;
    --panel: #fffaf3;
    --line: #d9cbb6;
    --focus: #1f4b99;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.45 "Iowan Old Style", Palatino, Georgia, serif; color: var(--ink); background: var(--paper); }
  header { display: flex; justify-content: space-between; gap: 1rem; align-items: baseline; padding: 0.75rem 1rem; border-bottom: 1px solid var(--line); }
  header h1 { font-size: 1.35rem; margin: 0; letter-spacing: 0.04em; }
  header p { margin: 0; color: var(--muted); }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 340px; height: calc(100vh - 58px); }
  #stage { position: relative; min-width: 0; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; background: #efe4d2; }
  #tooltip { position: absolute; pointer-events: none; display: none; max-width: 280px; background: #fffaf3; border: 1px solid #1e2430; padding: 0.45rem 0.6rem; font-size: 13px; box-shadow: 2px 2px 0 #1e2430; }
  #legend { position: absolute; left: 12px; top: 12px; background: rgba(255,250,243,0.94); border: 1px solid var(--line); padding: 0.4rem 0.6rem; font-size: 12px; }
  .swatch { display: inline-block; width: 0.8rem; height: 0.8rem; margin-right: 0.3rem; vertical-align: -1px; border: 1px solid #1e2430; }
  aside { border-left: 1px solid var(--line); background: var(--panel); overflow: auto; padding: 0.75rem; }
  nav { display: flex; flex-wrap: wrap; gap: 0.25rem; margin-bottom: 0.6rem; }
  nav button { font: inherit; background: transparent; border: 1px solid var(--line); padding: 0.15rem 0.4rem; cursor: pointer; }
  nav button.active { background: var(--ink); color: var(--paper); }
  input[type="search"], input[type="range"], textarea { width: 100%; font: inherit; }
  .panel { display: none; }
  .panel.active { display: block; }
  #timeline { list-style: none; padding: 0; margin: 0; }
  #timeline li { border-bottom: 1px solid var(--line); padding: 0.35rem 0; }
  #timeline time { color: var(--muted); font-size: 12px; }
  pre { white-space: pre-wrap; font: 12px/1.4 ui-monospace, monospace; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; height: auto; } #stage { height: 70vh; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>Cartograph</h1>
    <p>City map of the code graph. Not affiliated with Graphify Labs.</p>
  </div>
  <p id="status">Loading the map…</p>
</header>
<main>
  <div id="stage">
    <canvas id="map" width="1200" height="800" aria-label="Cartograph city map"></canvas>
    <div id="tooltip" role="tooltip"></div>
    <div id="legend"></div>
  </div>
  <aside>
    <nav>
      <button type="button" data-panel="search" class="active">Search</button>
      <button type="button" data-panel="node">Node</button>
      <button type="button" data-panel="impact">Impact</button>
      <button type="button" data-panel="memory">Memory</button>
      <button type="button" data-panel="wiki">Wiki</button>
      <button type="button" data-panel="ask">Ask</button>
      <button type="button" data-panel="activity">Activity</button>
      <button type="button" data-panel="layers">Layers</button>
    </nav>
    <section id="search" class="panel active">
      <label>Search to fly <input id="q" type="search" placeholder="symbol or file"></label>
      <label><input id="semantic" type="checkbox"> Semantic (local vectors)</label>
      <ul id="hits"></ul>
      <label>History <input id="time" type="range" min="0" value="0"></label>
      <p id="time-label">All history</p>
    </section>
    <section id="node" class="panel"><p>Select a building. Callers sit to the left, callees to the right.</p><pre id="node-body"></pre></section>
    <section id="impact" class="panel"><pre id="impact-body">Select a building, then open Impact.</pre></section>
    <section id="memory" class="panel"><div id="memories">Memory loads from the server.</div></section>
    <section id="wiki" class="panel"><pre id="wiki-body"></pre></section>
    <section id="ask" class="panel">
      <textarea id="question" rows="3" placeholder="What calls format_name?"></textarea>
      <button type="button" id="ask-btn">Ask the graph</button>
      <pre id="ask-body"></pre>
    </section>
    <section id="activity" class="panel">
      <p id="activity-summary">Agent activity appears here as tools run.</p>
      <ol id="timeline"></ol>
    </section>
    <section id="layers" class="panel">
      <label><input id="layer-violations" type="checkbox"> Highlight architecture violations and cycles</label>
      <pre id="rules-body"></pre>
    </section>
  </aside>
</main>
<script>
const BOOT = /*__DATA__*/null;
const canvas = document.getElementById('map');
const ctx = canvas.getContext('2d');
const tooltip = document.getElementById('tooltip');
let city = (BOOT && BOOT.city) || null;
let cam = {x: 0, y: 0, s: 1};
let selected = null;
let hot = new Set();
let ripple = 0;
let showViolations = false;
let timeCut = null;
const demoActivity = (BOOT && BOOT.activity) || [];

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = Math.max(600, rect.width);
  canvas.height = Math.max(420, rect.height);
  draw();
}
window.addEventListener('resize', resize);

function world(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left - cam.x) / cam.s,
    y: (event.clientY - rect.top - cam.y) / cam.s,
  };
}
function hit(point) {
  const buildings = (city && city.buildings) || [];
  for (let i = buildings.length - 1; i >= 0; i--) {
    const b = buildings[i];
    if (point.x >= b.x && point.x <= b.x + b.w && point.y >= b.y && point.y <= b.y + b.h) return b;
  }
  return null;
}
function visibleFile(file) {
  if (timeCut == null || !city.commits) return true;
  const allow = new Set();
  city.commits.slice(0, timeCut).forEach(c => (c.files || []).forEach(f => allow.add(f)));
  if (!allow.size) return true;
  return [...allow].some(f => f === file || file.endsWith(f) || f.endsWith(file));
}
function colorFor(b) {
  if (showViolations && b.violation) return '#8c2f39';
  if (b.churn >= 20) return '#c47b2b';
  if (b.tested) return '#2f6f4e';
  return '#8d3b32';
}
function draw() {
  if (!city) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.translate(cam.x, cam.y);
  ctx.scale(cam.s, cam.s);
  ctx.fillStyle = '#efe4d2';
  ctx.fillRect(0, 0, city.width, city.height);
  const lod = cam.s;
  (city.regions || []).forEach((r, i) => {
    ctx.fillStyle = i % 2 ? '#e7f0e4' : '#e7eef6';
    ctx.strokeStyle = '#243044';
    ctx.lineWidth = 1.5 / cam.s;
    ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    if (lod < 1.3) {
      ctx.fillStyle = '#1e2430';
      ctx.font = `${Math.max(11, 14 / cam.s)}px Palatino, serif`;
      ctx.fillText(r.label + ' · ' + r.symbols, r.x + 6, r.y + 14);
    }
  });
  if (lod >= 0.35) {
    (city.districts || []).forEach(d => {
      if (!visibleFile(d.file)) return;
      ctx.fillStyle = 'rgba(255,250,243,0.72)';
      ctx.strokeStyle = d.violation && showViolations ? '#8c2f39' : '#8a7b68';
      ctx.strokeRect(d.x, d.y, d.w, d.h);
      ctx.fillRect(d.x, d.y, d.w, d.h);
      if (lod < 1.4) {
        ctx.fillStyle = '#5c6570';
        ctx.font = `${Math.max(9, 11 / cam.s)}px Palatino, serif`;
        const name = (d.file || '').split('/').pop();
        ctx.fillText(name, d.x + 3, d.y + 12);
      }
    });
  }
  if (lod >= 0.42) {
    (city.buildings || []).forEach(b => {
      if (!visibleFile(b.file)) return;
      ctx.fillStyle = hot.has(b.id) ? '#1f4b99' : colorFor(b);
      ctx.fillRect(b.x, b.y, b.w, b.h);
      if (selected && selected.id === b.id) {
        ctx.strokeStyle = '#1f4b99';
        ctx.lineWidth = 2 / cam.s;
        ctx.strokeRect(b.x - 2, b.y - 2, b.w + 4, b.h + 4);
        const pulse = 6 + (ripple % 20);
        ctx.globalAlpha = 0.35;
        ctx.beginPath();
        ctx.arc(b.x + b.w / 2, b.y + b.h / 2, pulse, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    });
  }
  if (selected) drawFocus(selected);
  ctx.restore();
}
function drawFocus(b) {
  const callers = (city.links && city.links[b.id] && city.links[b.id].callers) || [];
  const callees = (city.links && city.links[b.id] && city.links[b.id].callees) || [];
  ctx.strokeStyle = '#1f4b99';
  ctx.lineWidth = 1.2 / cam.s;
  callers.forEach((id, i) => {
    const other = (city.buildings || []).find(item => item.id === id);
    if (!other) return;
    link(other, b, -30 - i * 8);
  });
  callees.forEach((id, i) => {
    const other = (city.buildings || []).find(item => item.id === id);
    if (!other) return;
    link(b, other, 30 + i * 8);
  });
}
function link(a, b, bend) {
  ctx.beginPath();
  ctx.moveTo(a.x + a.w / 2, a.y);
  ctx.quadraticCurveTo((a.x + b.x) / 2 + bend, (a.y + b.y) / 2, b.x + b.w / 2, b.y + b.h);
  ctx.stroke();
}
function flyTo(b) {
  selected = b;
  ripple = 0;
  cam.s = 1.6;
  cam.x = canvas.width / 2 - (b.x + b.w / 2) * cam.s;
  cam.y = canvas.height / 2 - (b.y + b.h / 2) * cam.s;
  document.getElementById('node-body').textContent = b.why + '\n' + b.file + '\nowner ' + (b.owner || 'unknown');
  draw();
}
function renderLegend() {
  const box = document.getElementById('legend');
  box.innerHTML = '';
  (city.legend || []).forEach(item => {
    const row = document.createElement('div');
    const sw = document.createElement('span');
    sw.className = 'swatch';
    sw.style.background = item.swatch;
    row.append(sw, document.createTextNode(item.label));
    box.appendChild(row);
  });
  if (city.hidden_symbols) {
    const note = document.createElement('div');
    note.textContent = city.hidden_symbols + ' symbols folded into their districts so the map stays fast.';
    box.appendChild(note);
  }
}
function showPanel(name) {
  document.querySelectorAll('nav button').forEach(btn => btn.classList.toggle('active', btn.dataset.panel === name));
  document.querySelectorAll('.panel').forEach(panel => panel.classList.toggle('active', panel.id === name));
}
document.querySelectorAll('nav button').forEach(btn => btn.addEventListener('click', () => showPanel(btn.dataset.panel)));
document.getElementById('q').addEventListener('input', () => {
  const q = document.getElementById('q').value.trim().toLowerCase();
  const list = document.getElementById('hits');
  list.innerHTML = '';
  if (!city || q.length < 2) return;
  (city.buildings || []).filter(b => (b.label + b.file).toLowerCase().includes(q)).slice(0, 12).forEach(b => {
    const li = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = b.label + ' — ' + b.file;
    button.addEventListener('click', () => flyTo(b));
    li.appendChild(button);
    list.appendChild(li);
  });
});
document.getElementById('time').addEventListener('input', event => {
  const commits = (city && city.commits) || [];
  const slider = event.target;
  slider.max = String(Math.max(commits.length, 1));
  const value = Number(slider.value);
  timeCut = value >= commits.length ? null : Math.max(1, value);
  const label = document.getElementById('time-label');
  label.textContent = timeCut == null ? 'All history' : ('As of ' + (commits[timeCut - 1] || {}).summary);
  draw();
});
document.getElementById('layer-violations').addEventListener('change', event => {
  showViolations = event.target.checked;
  draw();
});
let dragging = false, last = null;
canvas.addEventListener('mousedown', event => { dragging = true; last = {x: event.clientX, y: event.clientY}; });
window.addEventListener('mouseup', () => { dragging = false; });
window.addEventListener('mousemove', event => {
  if (dragging && last) {
    cam.x += event.clientX - last.x;
    cam.y += event.clientY - last.y;
    last = {x: event.clientX, y: event.clientY};
    draw();
    return;
  }
  if (!city) return;
  const b = hit(world(event));
  if (!b) { tooltip.style.display = 'none'; return; }
  tooltip.style.display = 'block';
  tooltip.style.left = (event.clientX + 12) + 'px';
  tooltip.style.top = (event.clientY + 12) + 'px';
  tooltip.textContent = b.why;
});
canvas.addEventListener('wheel', event => {
  event.preventDefault();
  const before = world(event);
  cam.s = Math.min(4, Math.max(0.25, cam.s * (event.deltaY < 0 ? 1.1 : 0.9)));
  const rect = canvas.getBoundingClientRect();
  cam.x = event.clientX - rect.left - before.x * cam.s;
  cam.y = event.clientY - rect.top - before.y * cam.s;
  draw();
}, {passive: false});
canvas.addEventListener('click', event => {
  const b = hit(world(event));
  if (b) flyTo(b);
});
function addActivity(event) {
  (event.node_ids || []).forEach(id => hot.add(id));
  const list = document.getElementById('timeline');
  const li = document.createElement('li');
  const time = document.createElement('time');
  time.textContent = (event.duration_ms || 0) + ' ms';
  li.append(time, document.createTextNode(' ' + (event.phrase || event.tool || 'tool')));
  const detail = document.createElement('div');
  detail.textContent = event.summary || '';
  li.appendChild(detail);
  list.prepend(li);
  ripple = 0;
  draw();
}
function animate() {
  if (!selected) return;
  if (ripple > 80) return;
  ripple += 1;
  draw();
  requestAnimationFrame(animate);
}
async function live() {
  document.getElementById('status').textContent = 'Live map';
  try {
    const report = await (await fetch('/api/activity')).json();
    document.getElementById('activity-summary').textContent = report.summary || '';
    (report.sessions || []).forEach(s => (s.events || []).forEach(addActivity));
    if (report.enabled !== false && window.EventSource) {
      const source = new EventSource('/api/activity/stream');
      source.onmessage = msg => addActivity(JSON.parse(msg.data));
    }
  } catch (err) {
    document.getElementById('activity-summary').textContent = 'Activity stream unavailable.';
  }
  const memories = document.getElementById('memories');
  try {
    const data = await (await fetch('/api/memories')).json();
    memories.textContent = (data.memories || []).map(m => m.status + ': ' + m.text).join('\n') || 'No memories yet.';
  } catch (err) { memories.textContent = 'Memory browser needs the server.'; }
  try {
    document.getElementById('wiki-body').textContent = await (await fetch('/api/wiki')).text();
  } catch (err) { document.getElementById('wiki-body').textContent = 'Wiki needs the server.'; }
  document.getElementById('ask-btn').addEventListener('click', async () => {
    const res = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: document.getElementById('question').value})});
    document.getElementById('ask-body').textContent = JSON.stringify(await res.json(), null, 2);
  });
}
function boot() {
  if (!city) return;
  const slider = document.getElementById('time');
  slider.max = String(Math.max((city.commits || []).length, 1));
  slider.value = slider.max;
  renderLegend();
  cam.s = Math.min(canvas.width / city.width, canvas.height / city.height) * 0.95;
  cam.x = 12;
  cam.y = 12;
  resize();
  document.getElementById('status').textContent = (city.regions || []).length + ' regions · zoom for districts and buildings';
  if (location.hash === '#activity') showPanel('activity');
  if (location.hash === '#focus' && (city.buildings || []).length) flyTo(city.buildings[0]);
  if (BOOT && BOOT.static) {
    demoActivity.forEach(addActivity);
    document.getElementById('activity-summary').textContent = 'Static snapshot. Live agent activity needs the Cartograph server.';
    document.getElementById('wiki-body').textContent = 'Open wiki.md beside this page.';
  } else {
    live();
  }
  animate();
}
fetch('/api/city').then(r => r.ok ? r.json() : null).then(data => { if (data && data.regions) city = data; boot(); }).catch(() => boot());
</script>
</body>
</html>
"""
