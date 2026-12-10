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
    from graphify.cartograph_city import THEMES

    payload = {
        "city": static,
        "activity": demo_activity or [],
        "static": static is not None,
    }
    data = json.dumps(payload).replace("<", "\\u003c")
    themes = json.dumps(THEMES).replace("<", "\\u003c")
    return (
        _PAGE
        .replace("/*__DATA__*/null", data)
        .replace("/*__THEMES__*/null", themes)
    )


def export_static(graph, root: Path, out_dir: Path, history: dict | None = None) -> Path:
    from graphify.cartograph_city import build_scene
    from graphify.cartograph_rules import violation_files
    from graphify.cartograph_schedule import read_refresh_stamp, write_refresh_stamp

    out_dir.mkdir(parents=True, exist_ok=True)
    city = build_scene(graph, history=history, violation_files=violation_files(graph, root))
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


_PAGE = r"""
<!DOCTYPE html>
<html lang="en" data-theme="midnight">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cartograph</title>
<style>
  :root {
    --bg: #070B16;
    --panel: rgba(12, 18, 34, 0.72);
    --line: rgba(186, 214, 255, 0.18);
    --text: #E8EEF9;
    --muted: #93A0B8;
    --accent: #FF4FD8;
    --accent-text: #1A0B16;
    --shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
    --space: 8px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); }
  body {
    display: grid;
    grid-template-rows: 60px 1fr;
    font: 14px/1.45 Inter, Geist, "Segoe UI", ui-sans-serif, system-ui, sans-serif;
  }
  header {
    display: flex; align-items: center; gap: 16px;
    padding: 0 16px;
    border-bottom: 1px solid var(--line);
    background: var(--panel);
    backdrop-filter: blur(18px) saturate(1.3);
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 160px; }
  .brand svg { width: 22px; height: 22px; }
  .brand h1 { font-size: 15px; margin: 0; letter-spacing: -0.02em; font-weight: 650; }
  .brand p { margin: 0; color: var(--muted); font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; }
  .themes { display: flex; padding: 3px; border: 1px solid var(--line); border-radius: 999px; background: color-mix(in srgb, var(--bg) 55%, transparent); }
  .themes button {
    font: inherit; font-size: 12px; font-weight: 600;
    color: var(--muted); background: transparent; border: 0; border-radius: 999px;
    padding: 6px 12px; cursor: pointer;
  }
  .themes button[aria-pressed="true"] { background: var(--accent); color: var(--accent-text); }
  #status { margin-left: auto; color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
  main { display: grid; grid-template-columns: 1fr 340px; min-height: 0; }
  #stage { position: relative; min-width: 0; background: var(--bg); }
  canvas#view { width: 100%; height: 100%; display: block; touch-action: none; }
  .glass {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: var(--shadow);
    backdrop-filter: blur(18px) saturate(1.3);
  }
  #legend { position: absolute; left: 16px; top: 16px; padding: 12px 14px; font-size: 12px; min-width: 220px; }
  #legend h2 { margin: 0 0 8px; font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); font-weight: 650; }
  #legend div { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
  .swatch { width: 10px; height: 10px; border-radius: 99px; box-shadow: 0 0 8px currentColor; flex: none; }
  #minimap { position: absolute; left: 16px; bottom: 16px; width: 176px; height: 120px; border-radius: 16px; }
  #tip { position: absolute; pointer-events: none; display: none; max-width: 280px; padding: 10px 12px; z-index: 3; }
  #tip strong { display: block; font-size: 13px; }
  #tip .muted { color: var(--muted); font-size: 12px; margin: 2px 0 4px; }
  #hint { position: absolute; right: 16px; bottom: 16px; max-width: 300px; padding: 14px 16px; }
  #hint strong { display: block; margin-bottom: 4px; }
  #hint button { margin-top: 10px; background: var(--accent); color: var(--accent-text); border: 0; border-radius: 999px; padding: 6px 12px; font: inherit; font-weight: 650; cursor: pointer; }
  aside { border-left: 1px solid var(--line); background: var(--panel); backdrop-filter: blur(18px); overflow: auto; padding: 16px; }
  nav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  nav button {
    display: inline-flex; align-items: center; gap: 6px;
    font: inherit; font-size: 12px; font-weight: 600; color: var(--text);
    background: transparent; border: 1px solid var(--line); border-radius: 999px;
    height: 32px; padding: 0 10px; cursor: pointer;
  }
  nav button svg { width: 14px; height: 14px; }
  nav button.active { background: var(--accent); color: var(--accent-text); border-color: transparent; }
  input, textarea {
    width: 100%; font: inherit; color: var(--text); background: color-mix(in srgb, var(--bg) 72%, transparent);
    border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px;
  }
  #hits { list-style: none; padding: 0; margin: 12px 0 0; }
  #hits button { width: 100%; text-align: left; font: inherit; color: var(--text); background: transparent; border: 0; border-bottom: 1px solid var(--line); padding: 8px 0; cursor: pointer; }
  .panel { display: none; }
  .panel.active { display: block; }
  .lede { color: var(--muted); font-size: 13px; }
  #scrubber { display: flex; align-items: center; gap: 8px; margin: 8px 0 4px; }
  #scrub { flex: 1; accent-color: #8B7CFF; }
  #scrub-play { font: inherit; font-weight: 650; border: 1px solid var(--line); background: transparent; color: var(--text); border-radius: 999px; padding: 4px 10px; cursor: pointer; }
  #scrub-label { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; min-width: 4.5em; }
  #timeline { list-style: none; padding: 0; margin: 0; }
  #timeline li { border-bottom: 1px solid var(--line); padding: 10px 0; }
  #timeline li.current { background: color-mix(in srgb, var(--text) 8%, transparent); }
  #timeline time { color: var(--muted); font-variant-numeric: tabular-nums; }
  #timeline .memory { color: #5CFFF2; }
  #timeline .call { color: #8B7CFF; }
  #timeline .impact { color: #FFB020; }
  pre { white-space: pre-wrap; font: 12px/1.45 ui-monospace, "SFMono-Regular", monospace; color: var(--text); }
  #ask-btn { margin-top: 8px; background: var(--accent); color: var(--accent-text); border: 0; border-radius: 999px; padding: 8px 14px; font: inherit; font-weight: 650; cursor: pointer; }
  #labels { position: absolute; inset: 0; pointer-events: none; overflow: hidden; }
  #labels span {
    position: absolute; transform: translate(-50%, -140%);
    font-size: 12px; font-weight: 650; color: var(--text);
    background: var(--panel); border: 1px solid var(--line); border-radius: 999px;
    padding: 3px 8px; box-shadow: var(--shadow); white-space: nowrap;
  }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } aside { max-height: 42vh; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2 20 8.5 12 22 4 8.5 12 2Zm0 3.2L7.2 9 12 18.2 16.8 9 12 5.2Z"/></svg>
    <div><h1>Cartograph</h1><p>Code city</p></div>
  </div>
  <div class="themes" role="radiogroup" aria-label="Color theme">
    <button type="button" data-theme-pick="midnight" aria-pressed="true">Midnight</button>
    <button type="button" data-theme-pick="blueprint" aria-pressed="false">Blueprint</button>
    <button type="button" data-theme-pick="daylight" aria-pressed="false">Daylight</button>
  </div>
  <p id="status">City map loading…</p>
</header>
<main>
  <div id="stage">
    <canvas id="view"></canvas>
    <div id="labels"></div>
    <canvas id="minimap" width="176" height="120" aria-label="Minimap"></canvas>
    <div id="legend" class="glass"></div>
    <div id="tip" class="glass" role="tooltip"></div>
    <div id="hint" class="glass">
      <strong>This is a code city.</strong>
      Blocks are communities, lots are files, and towers are symbols. Taller means more connections. Color runs from quiet to at risk.
      <div><button type="button" id="hint-ok">Got it</button></div>
    </div>
  </div>
  <aside>
    <nav>
      <button type="button" data-panel="search" class="active"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.2" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M10.4 10.4 L14 14" stroke="currentColor" stroke-width="1.4"/></svg>Search</button>
      <button type="button" data-panel="node"><svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="2" width="8" height="12" rx="1.2" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>Node</button>
      <button type="button" data-panel="impact"><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="2" fill="none" stroke="currentColor" stroke-width="1.4"/><circle cx="8" cy="8" r="5.2" fill="none" stroke="currentColor" stroke-width="1.2"/></svg>Impact</button>
      <button type="button" data-panel="memory"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5h8v11l-4-2.2L4 13.5v-11Z" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>Memory</button>
      <button type="button" data-panel="wiki"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 2.5h6.5L13 6v7.5H3v-11Z" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>Wiki</button>
      <button type="button" data-panel="ask"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 3.5h10v7H7l-3 2.5v-2.5H3v-7Z" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>Ask</button>
      <button type="button" data-panel="activity"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 8h3l1.5-3 2.5 6 1.5-3h4.5" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>Activity</button>
    </nav>
    <section id="search" class="panel active">
      <input id="q" type="search" placeholder="Fly to a symbol or file" aria-label="Search the city">
      <p class="lede">Drag to orbit. Scroll to zoom. Click a tower for its callers and callees.</p>
      <ul id="hits"></ul>
    </section>
    <section id="node" class="panel"><pre id="node-body">Select a tower.</pre></section>
    <section id="impact" class="panel"><pre id="impact-body">Select a tower to see its blast radius.</pre></section>
    <section id="memory" class="panel"><pre id="memories">Memories load from the server.</pre></section>
    <section id="wiki" class="panel"><pre id="wiki-body"></pre></section>
    <section id="ask" class="panel">
      <textarea id="question" rows="3" placeholder="What calls this?"></textarea>
      <button type="button" id="ask-btn">Ask</button>
      <pre id="ask-body"></pre>
    </section>
    <section id="activity" class="panel">
      <p id="activity-summary" class="lede">Agent tool calls land here and pulse on the map. Cyan is memory, violet is a call, amber is impact.</p>
      <div id="scrubber">
        <button type="button" id="scrub-play">Play</button>
        <input id="scrub" type="range" min="0" max="0" value="0" aria-label="Replay the session">
        <span id="scrub-label">Live</span>
      </div>
      <ol id="timeline"></ol>
    </section>
  </aside>
</main>
<script>
const THEMES = /*__THEMES__*/null || {};
const BOOT = /*__DATA__*/null;
const params = new URLSearchParams(location.search);
const STILL = params.has("still");
const TIME0 = params.has("t") ? parseFloat(params.get("t")) : 0.72;
const BENCH = parseInt(params.get("bench") || "0", 10);
const SHOT = params.get("shot") || "";
const canvas = document.getElementById("view");
const gl = canvas.getContext("webgl2", {antialias: false, alpha: false, premultipliedAlpha: false, preserveDrawingBuffer: STILL});
let city = BOOT && BOOT.city;
const byId = new Map();
const cam = {yaw: 0.62, pitch: 0.98, dist: 48, tx: 0, tz: 0, fyaw: 0.62, fpitch: 0.98, fdist: 48, ftx: 0, ftz: 0};
let selected = null, hoverId = null, focus = new Set(), pulses = new Map();
const activityEvents = [];
let followLive = true, replayHold = false, playTimer = 0;
let dragging = false, last = null, idle = 0, built = false;
let towerCount = 0, themeId = "midnight", theme = THEMES.midnight || {};
let fps = 0, frames = 0, fpsStamp = 0;
const fxData = {arr: new Float32Array(0)};
const demo = (BOOT && BOOT.activity) || [];

function showPanel(name) {
  document.querySelectorAll("nav button").forEach(b => b.classList.toggle("active", b.dataset.panel === name));
  document.querySelectorAll("aside .panel").forEach(p => { if (p.id) p.classList.toggle("active", p.id === name); });
}
document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => showPanel(b.dataset.panel)));
document.getElementById("hint-ok").onclick = () => document.getElementById("hint").remove();

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
function applyTheme(id, persist) {
  theme = THEMES[id] || THEMES.midnight;
  if (!theme) return;
  themeId = THEMES[id] ? id : "midnight";
  const root = document.documentElement;
  root.dataset.theme = themeId;
  root.style.setProperty("--bg", theme.ground);
  root.style.setProperty("--panel", theme.panel);
  root.style.setProperty("--line", theme.line);
  root.style.setProperty("--text", theme.text);
  root.style.setProperty("--muted", theme.muted);
  root.style.setProperty("--accent", theme.accent);
  root.style.setProperty("--accent-text", theme.accentText);
  root.style.setProperty("--memory", theme.memory);
  root.style.setProperty("--shadow", theme.dark ? "0 18px 50px rgba(0,0,0,.35)" : "0 12px 40px rgba(16,32,51,.12)");
  document.querySelectorAll("[data-theme-pick]").forEach(btn => {
    btn.setAttribute("aria-pressed", btn.dataset.themePick === themeId ? "true" : "false");
  });
  if (persist) localStorage.setItem("cartograph-theme", themeId);
  paintLegend();
  if (built) buildDistricts();
}
document.querySelectorAll("[data-theme-pick]").forEach(btn => btn.addEventListener("click", () => applyTheme(btn.dataset.themePick, true)));
let storedTheme = null;
try { storedTheme = localStorage.getItem("cartograph-theme"); } catch (err) { storedTheme = null; }
applyTheme(params.get("theme") || storedTheme || "midnight", false);

function paintLegend() {
  const box = document.getElementById("legend");
  const rows = [
    [theme.healthy, "Tested and quiet"],
    [theme.mid, "Rising churn, or a thin test story"],
    [theme.risk, "Untested, churned, or a rule break"],
    [theme.accent, "Selected tower and its calls"],
    ["#5CFFF2", "Memory, in cyan"],
    ["#8B7CFF", "A call, in violet"],
    ["#FFB020", "Impact, in amber"],
  ];
  box.replaceChildren();
  const title = document.createElement("h2");
  title.textContent = theme.name || "Theme";
  box.appendChild(title);
  rows.forEach(([color, label]) => {
    const row = document.createElement("div");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = color;
    sw.style.color = color;
    row.append(sw, document.createTextNode(label));
    box.appendChild(row);
  });
}

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  const dpr = BENCH ? 1 : Math.min(1.5, window.devicePixelRatio || 1);
  canvas.width = Math.max(2, Math.round((r.width || 1100) * dpr));
  canvas.height = Math.max(2, Math.round((r.height || 760) * dpr));
  allocTargets();
}
window.addEventListener("resize", resize);

function persp(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, (2 * far * near) * nf, 0]);
}
function look(eye, target) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  let xx = -zz, xy = 0, xz = zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = xy * zz - xz * zy, yy = xz * zx - xx * zz, yz = xx * zy - xy * zx;
  return new Float32Array([
    xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1
  ]);
}
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}
function eye() {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  return [cam.tx + cam.dist * cp * Math.sin(cam.yaw), cam.dist * sp, cam.tz + cam.dist * cp * Math.cos(cam.yaw)];
}
function project(x, y, z, mvp) {
  const w = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  if (w <= 0.05) return null;
  return [(mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12]) / w, (mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13]) / w];
}
function mvpNow() {
  const aspect = canvas.width / Math.max(1, canvas.height);
  const e = eye();
  return {mvp: mul(persp(0.78, aspect, 0.08, 800), look(e, [cam.tx, 0.6, cam.tz])), eye: e};
}

const towerVS = `#version 300 es
layout(location=0) in vec3 corner;
layout(location=1) in vec3 normal;
layout(location=2) in float kind;
layout(location=3) in vec4 inst;
layout(location=4) in vec4 fx;
layout(location=5) in float span;
layout(location=6) in float impact;
uniform mat4 uMvp;
uniform mat4 uView;
uniform float uTime;
uniform vec3 uHealthy; uniform vec3 uMid; uniform vec3 uRisk; uniform vec3 uAccent;
uniform vec3 uViolet; uniform vec3 uCyan; uniform vec3 uAmber;
out vec3 vN; out vec3 vWorld; out vec3 vAlbedo; out float vKind; out float vLit; out float vLocalY; out float vViewZ;
vec3 ramp(float t) {
  vec3 a = mix(uHealthy, uMid, smoothstep(0.0, 0.62, t));
  return mix(a, uRisk, smoothstep(0.40, 1.0, t));
}
void main() {
  float h = max(inst.z, 0.35);
  float s = max(span, 0.001);
  vec3 p = vec3(corner.x * s, corner.y * h + 0.06, corner.z * s);
  p.x += inst.x; p.z += inst.y;
  vec3 albedo = ramp(clamp(inst.w, 0.0, 1.0));
  albedo = mix(albedo, uAccent, fx.w * 0.55);
  albedo = mix(albedo, uViolet, clamp(fx.y, 0.0, 1.0));
  albedo = mix(albedo, uCyan, clamp(fx.z, 0.0, 1.0));
  albedo = mix(albedo, uAmber, clamp(impact, 0.0, 1.0));
  vAlbedo = albedo;
  vN = normalize(vec3(normal.x / s, normal.y / h, normal.z / s));
  vWorld = p; vKind = kind; vLit = fx.x; vLocalY = corner.y;
  vec4 view = uView * vec4(p, 1.0);
  vViewZ = -view.z;
  gl_Position = uMvp * vec4(p, 1.0);
}`;
const towerFS = `#version 300 es
precision highp float;
in vec3 vN; in vec3 vWorld; in vec3 vAlbedo; in float vKind; in float vLit; in float vLocalY; in float vViewZ;
uniform vec3 uKeyDir; uniform vec3 uKeyColor; uniform vec3 uRimDir; uniform vec3 uRimColor; uniform vec3 uFog; uniform vec3 uEye;
uniform float uFog0; uniform float uFog1; uniform float uTime;
out vec4 o;
void main() {
  vec3 N = normalize(vN);
  vec3 V = normalize(uEye - vWorld);
  float ndl = max(dot(N, normalize(uKeyDir)), 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.15);
  float back = pow(max(dot(N, normalize(uRimDir)), 0.0), 1.5);
  float ao = mix(0.52, 1.0, smoothstep(0.0, 0.42, vLocalY));
  float breathe = 0.9 + 0.1 * sin(uTime * 1.5 + vWorld.x * 0.4);
  vec3 lit = vAlbedo * (0.16 + 0.84 * ndl) * uKeyColor * ao;
  lit += uRimColor * (rim * 0.62 + back * 0.28) * breathe;
  if (vKind > 0.5) lit += vAlbedo * mix(0.25, 1.55, vLit) * breathe;
  vec3 dim = vAlbedo * 0.5;
  vec3 color = mix(dim, lit, vLit);
  float fog = smoothstep(uFog0, uFog1, vViewZ);
  color = mix(color, uFog, fog * 0.85);
  o = vec4(color, 1.0);
}`;
const shadowVS = `#version 300 es
layout(location=0) in vec3 corner;
layout(location=3) in vec4 inst;
layout(location=4) in vec4 fx;
layout(location=5) in float span;
uniform mat4 uMvp;
out vec2 vLocal; out float vLit;
void main() {
  float s = max(span, 0.001);
  vLocal = corner.xz;
  vLit = fx.x;
  vec3 p = vec3(inst.x + corner.x * 0.62 * s, 0.055, inst.y + corner.z * 0.62 * s);
  gl_Position = uMvp * vec4(p, 1.0);
}`;
const shadowFS = `#version 300 es
precision highp float;
in vec2 vLocal; in float vLit;
uniform float uAlpha;
out vec4 o;
void main() {
  float r = length(vLocal);
  float a = smoothstep(1.0, 0.15, r) * uAlpha * mix(0.4, 1.0, vLit);
  o = vec4(0.0, 0.0, 0.0, a);
}`;
const solidVS = `#version 300 es
layout(location=0) in vec3 p;
layout(location=1) in vec4 c;
uniform mat4 uMvp;
out vec4 vC;
void main() { vC = c; gl_Position = uMvp * vec4(p, 1.0); }`;
const solidFS = `#version 300 es
precision highp float;
in vec4 vC;
out vec4 o;
void main() { o = vC; }`;
const groundVS = `#version 300 es
layout(location=0) in vec3 p;
uniform mat4 uMvp;
out vec3 vW;
void main() { vW = p; gl_Position = uMvp * vec4(p, 1.0); }`;
const groundFS = `#version 300 es
precision highp float;
in vec3 vW;
uniform mat4 uView;
uniform vec3 uGround; uniform vec3 uStreet; uniform vec3 uFog; uniform float uGrid; uniform float uFog0; uniform float uFog1;
out vec4 o;
void main() {
  float g = uGrid;
  vec2 cell = abs(fract(vW.xz / g) - 0.5);
  float fine = 1.0 - smoothstep(0.0, 0.035, min(cell.x, cell.y));
  vec2 major = abs(fract(vW.xz / (g * 4.0)) - 0.5);
  float road = 1.0 - smoothstep(0.0, 0.02, min(major.x, major.y));
  vec3 col = mix(uGround, uStreet, fine * 0.45 + road * 0.75);
  float vz = -(uView * vec4(vW, 1.0)).z;
  col = mix(col, uFog, smoothstep(uFog0, uFog1, vz));
  o = vec4(col, 1.0);
}`;
const pointVS = `#version 300 es
layout(location=0) in vec4 spark;
uniform mat4 uMvp; uniform float uScale;
out float vA;
void main() {
  vA = spark.w;
  gl_Position = uMvp * vec4(spark.xyz, 1.0);
  gl_PointSize = (8.0 + 18.0 * vA) * (uScale / max(gl_Position.w, 0.25));
}`;
const pointFS = `#version 300 es
precision highp float;
in float vA; uniform vec3 uAccent;
out vec4 o;
void main() {
  float d = length(gl_PointCoord - 0.5);
  if (d > 0.5 || vA < 0.02) discard;
  float core = smoothstep(0.5, 0.0, d);
  o = vec4(uAccent, core * vA);
}`;
const ringVS = `#version 300 es
layout(location=0) in vec2 local;
uniform mat4 uMvp; uniform vec2 uCenter; uniform float uRadius;
out vec2 vL;
void main() {
  vL = local;
  vec3 p = vec3(uCenter.x + local.x * uRadius, 0.065, uCenter.y + local.y * uRadius);
  gl_Position = uMvp * vec4(p, 1.0);
}`;
const ringFS = `#version 300 es
precision highp float;
in vec2 vL; uniform vec3 uAccent; uniform float uTime;
out vec4 o;
void main() {
  float r = length(vL);
  float w = fract(uTime * 0.38);
  float w2 = fract(w + 0.5);
  float ring = max(smoothstep(0.05, 0.0, abs(r - w)), smoothstep(0.035, 0.0, abs(r - w2)) * 0.55);
  float fade = (1.0 - smoothstep(0.2, 1.0, r)) * (1.0 - w);
  o = vec4(uAccent, ring * fade);
}`;
const quadVS = `#version 300 es
layout(location=0) in vec2 p;
out vec2 vUv;
void main() { vUv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;
const brightFS = `#version 300 es
precision highp float;
in vec2 vUv; uniform sampler2D uTex; uniform float uThreshold;
out vec4 o;
void main() {
  vec3 c = texture(uTex, vUv).rgb;
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  o = vec4(c * smoothstep(uThreshold, uThreshold + 0.28, l), 1.0);
}`;
const blurFS = `#version 300 es
precision highp float;
in vec2 vUv; uniform sampler2D uTex; uniform vec2 uDir;
out vec4 o;
void main() {
  vec3 c = texture(uTex, vUv).rgb * 0.227;
  c += texture(uTex, vUv + uDir * 1.4).rgb * 0.194;
  c += texture(uTex, vUv - uDir * 1.4).rgb * 0.194;
  c += texture(uTex, vUv + uDir * 3.3).rgb * 0.122;
  c += texture(uTex, vUv - uDir * 3.3).rgb * 0.122;
  c += texture(uTex, vUv + uDir * 5.6).rgb * 0.070;
  c += texture(uTex, vUv - uDir * 5.6).rgb * 0.070;
  o = vec4(c, 1.0);
}`;
const compositeFS = `#version 300 es
precision highp float;
in vec2 vUv; uniform sampler2D uScene; uniform sampler2D uBloom; uniform float uStrength; uniform float uVignette;
out vec4 o;
void main() {
  vec3 scene = texture(uScene, vUv).rgb;
  vec3 bloom = texture(uBloom, vUv).rgb;
  vec3 c = scene + bloom * uStrength;
  float vig = smoothstep(1.15, 0.32, length(vUv - 0.5));
  c *= mix(1.0 - uVignette, 1.0, vig);
  o = vec4(c, 1.0);
}`;

function compile(type, src, name) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(name + ": " + gl.getShaderInfoLog(shader));
  return shader;
}
function program(vs, fs, name) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs, name + " vertex"));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs, name + " fragment"));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(name + " link: " + gl.getProgramInfoLog(p));
  return p;
}
function attribs(mask) {
  for (let i = 0; i < 7; i++) (mask & (1 << i) ? gl.enableVertexAttribArray(i) : gl.disableVertexAttribArray(i));
}
function buf(data, usage) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, data, usage || gl.STATIC_DRAW);
  return b;
}
function quad(out, a, b, c, d, kind) {
  const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
  const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
  let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz) || 1;
  nx /= len; ny /= len; nz /= len;
  for (const p of [a, b, c, a, c, d]) out.push(p[0], p[1], p[2], nx, ny, nz, kind);
}
function towerMesh() {
  const v = [];
  const B = 0.34, T = 0.22, C = 0.3, y0 = 1.02, y1 = 1.14;
  const bottom = [[-B, 0, -B], [B, 0, -B], [B, 0, B], [-B, 0, B]];
  const top = [[-T, 1, -T], [T, 1, -T], [T, 1, T], [-T, 1, T]];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    quad(v, bottom[i], top[i], top[j], bottom[j], 0);
  }
  quad(v, top[0], top[3], top[2], top[1], 0);
  const cb = [[-C, y0, -C], [C, y0, -C], [C, y0, C], [-C, y0, C]];
  const ct = [[-C, y1, -C], [C, y1, -C], [C, y1, C], [-C, y1, C]];
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    quad(v, cb[i], ct[i], ct[j], cb[j], 1);
  }
  quad(v, ct[0], ct[3], ct[2], ct[1], 1);
  return new Float32Array(v);
}
function discMesh(n) {
  const v = [0, 0];
  for (let i = 0; i <= n; i++) {
    const a = i / n * Math.PI * 2;
    v.push(Math.cos(a), Math.sin(a));
  }
  return new Float32Array(v);
}
function bezier(a, b, t) {
  const lift = Math.min(8, 1.8 + Math.hypot(b.x - a.x, b.z - a.z) * 0.28);
  const mx = (a.x + b.x) / 2, mz = (a.z + b.z) / 2, my = Math.max(a.h, b.h) + lift;
  const u = 1 - t;
  return [
    u * u * a.x + 2 * u * t * mx + t * t * b.x,
    u * u * (a.h + 0.2) + 2 * u * t * my + t * t * (b.h + 0.2),
    u * u * a.z + 2 * u * t * mz + t * t * b.z,
  ];
}

let towerProg, shadowProg, solidProg, groundProg, pointProg, ringProg, brightProg, blurProg, compositeProg;
let towerBuf, towerVerts, shadowBuf, instBuf, fxBuf, groundBuf, districtBuf, districtCount;
let pointBuf, pointCount = 0, ringBuf, ringVerts, triBuf;
const FLOW_PARTICLES = 6;
const FLOW_SPEED = 0.42;
let flowPaths = [];
let sceneFbo, sceneTex, sceneDepth, bloomFbo, bloomA, bloomB, bloomW = 2, bloomH = 2, bloomOk = false, targetW = 0, targetH = 0;
const uni = {};

function grab(p, names) {
  const out = {};
  names.forEach(name => { out[name] = gl.getUniformLocation(p, name); });
  return out;
}
function makeTex(w, h) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}
function allocTargets() {
  const w = canvas.width, h = canvas.height;
  if (!gl || (w === targetW && h === targetH && sceneFbo)) return;
  if (sceneTex) gl.deleteTexture(sceneTex);
  if (bloomA) gl.deleteTexture(bloomA);
  if (bloomB) gl.deleteTexture(bloomB);
  if (sceneDepth) gl.deleteRenderbuffer(sceneDepth);
  targetW = w; targetH = h;
  sceneTex = makeTex(w, h);
  sceneFbo = sceneFbo || gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, sceneTex, 0);
  sceneDepth = gl.createRenderbuffer();
  gl.bindRenderbuffer(gl.RENDERBUFFER, sceneDepth);
  gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, sceneDepth);
  bloomOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  bloomW = Math.max(2, w >> 1); bloomH = Math.max(2, h >> 1);
  bloomA = makeTex(bloomW, bloomH);
  bloomB = makeTex(bloomW, bloomH);
  bloomFbo = bloomFbo || gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}
function initGl() {
  towerProg = program(towerVS, towerFS, "tower");
  shadowProg = program(shadowVS, shadowFS, "shadow");
  solidProg = program(solidVS, solidFS, "solid");
  groundProg = program(groundVS, groundFS, "ground");
  pointProg = program(pointVS, pointFS, "point");
  ringProg = program(ringVS, ringFS, "ring");
  brightProg = program(quadVS, brightFS, "bloom");
  blurProg = program(quadVS, blurFS, "bloom-blur");
  compositeProg = program(quadVS, compositeFS, "bloom-composite");
  uni.tower = grab(towerProg, ["uMvp", "uView", "uTime", "uHealthy", "uMid", "uRisk", "uAccent", "uViolet", "uCyan", "uAmber", "uKeyDir", "uKeyColor", "uRimDir", "uRimColor", "uFog", "uEye", "uFog0", "uFog1"]);
  uni.shadow = grab(shadowProg, ["uMvp", "uAlpha"]);
  uni.solid = grab(solidProg, ["uMvp"]);
  uni.ground = grab(groundProg, ["uMvp", "uView", "uGround", "uStreet", "uFog", "uGrid", "uFog0", "uFog1"]);
  uni.point = grab(pointProg, ["uMvp", "uScale", "uAccent"]);
  uni.ring = grab(ringProg, ["uMvp", "uCenter", "uRadius", "uAccent", "uTime"]);
  uni.bright = grab(brightProg, ["uTex", "uThreshold"]);
  uni.blur = grab(blurProg, ["uTex", "uDir"]);
  uni.composite = grab(compositeProg, ["uScene", "uBloom", "uStrength", "uVignette"]);
  towerBuf = buf(towerMesh());
  towerVerts = towerMesh().length / 7;
  shadowBuf = buf(new Float32Array([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, -1, 1, 0, 1, -1, 0, 1]));
  ringBuf = buf(discMesh(48));
  ringVerts = discMesh(48).length / 2;
  triBuf = buf(new Float32Array([-1, -1, 3, -1, -1, 3]));
  pointBuf = gl.createBuffer();
  districtBuf = gl.createBuffer();
  groundBuf = gl.createBuffer();
  instBuf = gl.createBuffer();
  fxBuf = gl.createBuffer();
}

function bounds() {
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  const take = (x, z) => { minX = Math.min(minX, x); maxX = Math.max(maxX, x); minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z); };
  (city.buildings || []).forEach(b => take(b.x, b.z));
  (city.regions || []).forEach(r => (r.polygon || []).forEach(p => take(p[0], p[1])));
  if (!isFinite(minX)) return {minX: -20, maxX: 20, minZ: -20, maxZ: 20};
  return {minX, maxX, minZ, maxZ};
}
function vary(hex, index) {
  const rgb = hexToRgb(hex);
  const k = 1 + ((index % 5) - 2) * 0.04;
  return rgb.map(c => Math.min(1, c * k));
}
function buildDistricts() {
  const data = [];
  (city.regions || []).forEach((region, index) => {
    const poly = region.polygon || [];
    if (poly.length < 3) return;
    const fill = vary(theme.district, index);
    const edge = hexToRgb(theme.edge);
    let cx = 0, cz = 0;
    poly.forEach(p => { cx += p[0]; cz += p[1]; });
    cx /= poly.length; cz /= poly.length;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      data.push(cx, 0.03, cz, fill[0], fill[1], fill[2], 1, a[0], 0.03, a[1], fill[0], fill[1], fill[2], 1, b[0], 0.03, b[1], fill[0], fill[1], fill[2], 1);
    }
    const outer = offsetPoly(poly, 0.28);
    for (let i = 0; i < poly.length; i++) {
      const j = (i + 1) % poly.length;
      const verts = [poly[i], outer[i], poly[j], outer[i], outer[j], poly[j]];
      verts.forEach(p => data.push(p[0], 0.045, p[1], edge[0], edge[1], edge[2], 0.55));
    }
  });
  districtCount = data.length / 7;
  gl.bindBuffer(gl.ARRAY_BUFFER, districtBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  const box = bounds();
  const pad = 8;
  const g = [box.minX - pad, 0, box.minZ - pad, box.maxX + pad, 0, box.minZ - pad, box.maxX + pad, 0, box.maxZ + pad, box.minX - pad, 0, box.minZ - pad, box.maxX + pad, 0, box.maxZ + pad, box.minX - pad, 0, box.maxZ + pad];
  gl.bindBuffer(gl.ARRAY_BUFFER, groundBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(g), gl.STATIC_DRAW);
}
function offsetPoly(poly, amount) {
  const n = poly.length, out = [];
  for (let i = 0; i < n; i++) {
    const prev = poly[(i + n - 1) % n], curr = poly[i], next = poly[(i + 1) % n];
    let dx1 = curr[0] - prev[0], dz1 = curr[1] - prev[1], dx2 = next[0] - curr[0], dz2 = next[1] - curr[1];
    const l1 = Math.hypot(dx1, dz1) || 1, l2 = Math.hypot(dx2, dz2) || 1;
    dx1 /= l1; dz1 /= l1; dx2 /= l2; dz2 /= l2;
    let ox = dz1 + dz2, oz = -dx1 - dx2;
    const ol = Math.hypot(ox, oz) || 1;
    out.push([curr[0] + ox / ol * amount, curr[1] + oz / ol * amount]);
  }
  return out;
}
function synthesize(n) {
  const cols = Math.ceil(Math.sqrt(n));
  const pitch = 1.15;
  const buildings = new Array(n);
  for (let i = 0; i < n; i++) {
    const heat = (i % 19) / 18;
    buildings[i] = {id: "b" + i, label: "sym" + i, file: "bench.py", x: (i % cols) * pitch, z: ((i / cols) | 0) * pitch, h: 0.6 + (i % 11) * 0.35, heat, degree: i % 13, why: "bench tower", community: String(i % 8)};
  }
  city = {buildings, regions: [], districts: [], links: {}, legend: [], pitch, engine: "webgl", street: 2.85};
}
function upload() {
  if (!gl || !city) return;
  if (BENCH > 0) synthesize(BENCH);
  const towers = city.buildings || [];
  towerCount = towers.length;
  byId.clear();
  const inst = new Float32Array(towerCount * 5);
  towers.forEach((b, i) => {
    byId.set(b.id, i);
    const footprint = b.scale == null ? 1 : b.scale;
    inst.set([b.x, b.z, b.h, b.heat, footprint], i * 5);
  });
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, inst, gl.DYNAMIC_DRAW);
  fxData.arr = new Float32Array(towerCount * 5);
  for (let i = 0; i < towerCount; i++) fxData.arr[i * 5] = 1;
  gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
  gl.bufferData(gl.ARRAY_BUFFER, fxData.arr, gl.DYNAMIC_DRAW);
  buildDistricts();
  const xs = towers.map(b => b.x), zs = towers.map(b => b.z);
  const cx = xs.reduce((s, v) => s + v, 0) / (xs.length || 1);
  const cz = zs.reduce((s, v) => s + v, 0) / (zs.length || 1);
  cam.tx = cam.ftx = cx; cam.tz = cam.ftz = cz;
  const span = Math.max(8, Math.hypot((Math.max(...xs) - Math.min(...xs)) || 8, (Math.max(...zs) - Math.min(...zs)) || 8));
  cam.dist = cam.fdist = span * 0.72;
  applyShot(span);
  built = true;
  document.getElementById("status").textContent = towers.length.toLocaleString() + " towers · " + (city.regions || []).length + " blocks";
}
function applyShot(span) {
  const az = parseFloat(params.get("az") || "");
  if (!Number.isNaN(az)) { cam.fyaw = az; }
  if (SHOT) { const hint = document.getElementById("hint"); if (hint) hint.remove(); }
  if (SHOT === "zoom" && city.regions && city.regions[0]) {
    cam.ftx = city.regions[0].x; cam.ftz = city.regions[0].z; cam.fdist = Math.max(8, span * 0.18);
  }
  if (SHOT === "focus" || SHOT === "activity") {
    const tall = [...(city.buildings || [])].sort((a, b) => b.h - a.h)[0];
    if (tall) select(tall, false);
    cam.fdist = Math.max(9, Math.min(span * 0.22, 18));
  }
  if (SHOT === "activity") showPanel("activity");
  if (STILL) snap();
}
function snap() {
  cam.yaw = cam.fyaw; cam.pitch = cam.fpitch; cam.dist = cam.fdist; cam.tx = cam.ftx; cam.tz = cam.ftz;
}
function flowReach(b) {
  const region = (city.regions || []).find(item => item.id === b.community);
  const span = region ? Math.max(region.w || 0, region.h || 0) : 0;
  return Math.max(span * 1.35, (city.street || 2) * 6, 12);
}
function splitFlows(b) {
  const link = (city.links || {})[b.id] || {};
  const reach = flowReach(b);
  const near = {callers: [], callees: []};
  const far = {callers: [], callees: []};
  for (const kind of ["callers", "callees"]) {
    for (const id of link[kind] || []) {
      const other = (city.buildings || [])[byId.get(id)];
      if (!other) continue;
      const dist = Math.hypot(other.x - b.x, other.z - b.z);
      (dist > reach ? far : near)[kind].push(other);
    }
  }
  return {near, far};
}
function rebuildFlows() {
  flowPaths = [];
  if (selected) {
    const flows = splitFlows(selected);
    const hops = [
      ...flows.near.callees.map(other => [selected, other]),
      ...flows.near.callers.map(other => [other, selected]),
    ];
    const reach = flowReach(selected);
    hops.forEach(([from, to]) => {
      const dist = Math.hypot(to.x - from.x, to.z - from.z);
      if (dist > reach) return;
      const samples = [];
      for (let i = 0; i <= 24; i++) samples.push(bezier(from, to, i / 24));
      flowPaths.push(samples);
    });
  }
  advanceParticles(0);
}
function pointOn(samples, t) {
  const n = samples.length - 1;
  const f = Math.min(0.9999, Math.max(0, t)) * n;
  const i0 = Math.floor(f);
  const u = f - i0;
  const a = samples[i0];
  const b = samples[i0 + 1];
  return [
    a[0] + (b[0] - a[0]) * u,
    a[1] + (b[1] - a[1]) * u,
    a[2] + (b[2] - a[2]) * u,
  ];
}
function advanceParticles(time) {
  const points = [];
  for (const samples of flowPaths) {
    for (let i = 0; i < FLOW_PARTICLES; i++) {
      const t = (time * FLOW_SPEED + i / FLOW_PARTICLES) % 1;
      const p = pointOn(samples, t);
      const life = Math.sin(Math.PI * t);
      points.push(p[0], p[1], p[2], 0.2 + 0.8 * life);
    }
  }
  pointCount = points.length / 4;
  gl.bindBuffer(gl.ARRAY_BUFFER, pointBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(points), gl.DYNAMIC_DRAW);
}
function paintFx() {
  const arr = fxData.arr;
  if (!arr.length) return;
  (city.buildings || []).forEach((b, i) => {
    const on = !selected || focus.has(b.id) ? 1 : 0;
    const pulse = pulses.get(b.id) || 0;
    const mem = pulses.get("mem:" + b.id) || 0;
    const impact = pulses.get("impact:" + b.id) || 0;
    arr[i * 5] = on;
    arr[i * 5 + 1] = pulse;
    arr[i * 5 + 2] = mem;
    arr[i * 5 + 3] = hoverId === b.id ? 1 : 0;
    arr[i * 5 + 4] = impact;
    if (!STILL && !replayHold) {
      if (pulse > 0) pulses.set(b.id, Math.max(0, pulse - 0.012));
      if (mem > 0) pulses.set("mem:" + b.id, Math.max(0, mem - 0.01));
      if (impact > 0) pulses.set("impact:" + b.id, Math.max(0, impact - 0.01));
    }
  });
  gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, arr);
}
function bindTowerAttribs() {
  gl.bindBuffer(gl.ARRAY_BUFFER, towerBuf);
  attribs(0b1111111);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
  gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
  gl.vertexAttribDivisor(0, 0); gl.vertexAttribDivisor(1, 0); gl.vertexAttribDivisor(2, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 20, 0);
  gl.vertexAttribDivisor(3, 1);
  gl.vertexAttribPointer(5, 1, gl.FLOAT, false, 20, 16);
  gl.vertexAttribDivisor(5, 1);
  gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
  gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 20, 0);
  gl.vertexAttribDivisor(4, 1);
  gl.vertexAttribPointer(6, 1, gl.FLOAT, false, 20, 16);
  gl.vertexAttribDivisor(6, 1);
}
function clearDivisors() {
  gl.vertexAttribDivisor(3, 0); gl.vertexAttribDivisor(4, 0); gl.vertexAttribDivisor(5, 0); gl.vertexAttribDivisor(6, 0);
}
function drawScene(view, mvp, time, e) {
  const fog = hexToRgb(theme.fog), span = Math.max(cam.dist * 1.4, 18);
  gl.enable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);
  gl.useProgram(groundProg);
  gl.uniformMatrix4fv(uni.ground.uMvp, false, mvp);
  gl.uniformMatrix4fv(uni.ground.uView, false, view);
  gl.uniform3fv(uni.ground.uGround, hexToRgb(theme.ground));
  gl.uniform3fv(uni.ground.uStreet, hexToRgb(theme.street));
  gl.uniform3fv(uni.ground.uFog, fog);
  gl.uniform1f(uni.ground.uGrid, city.pitch || 1.15);
  gl.uniform1f(uni.ground.uFog0, span * 0.45);
  gl.uniform1f(uni.ground.uFog1, span * 2.4);
  gl.bindBuffer(gl.ARRAY_BUFFER, groundBuf);
  attribs(1);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 6);
  if (districtCount) {
    gl.useProgram(solidProg);
    gl.uniformMatrix4fv(uni.solid.uMvp, false, mvp);
    gl.bindBuffer(gl.ARRAY_BUFFER, districtBuf);
    attribs(0b11);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES, 0, districtCount);
    gl.disable(gl.BLEND);
  }
  if (towerCount) {
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.useProgram(shadowProg);
    gl.uniformMatrix4fv(uni.shadow.uMvp, false, mvp);
    gl.uniform1f(uni.shadow.uAlpha, theme.shadow || 0.45);
    gl.bindBuffer(gl.ARRAY_BUFFER, shadowBuf);
    attribs(0b111001);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.vertexAttribDivisor(0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 20, 0);
    gl.vertexAttribDivisor(3, 1);
    gl.vertexAttribPointer(5, 1, gl.FLOAT, false, 20, 16);
    gl.vertexAttribDivisor(5, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 20, 0);
    gl.vertexAttribDivisor(4, 1);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, towerCount);
    clearDivisors();
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.useProgram(towerProg);
    gl.uniformMatrix4fv(uni.tower.uMvp, false, mvp);
    gl.uniformMatrix4fv(uni.tower.uView, false, view);
    gl.uniform1f(uni.tower.uTime, time);
    gl.uniform3fv(uni.tower.uHealthy, hexToRgb(theme.healthy));
    gl.uniform3fv(uni.tower.uMid, hexToRgb(theme.mid));
    gl.uniform3fv(uni.tower.uRisk, hexToRgb(theme.risk));
    gl.uniform3fv(uni.tower.uAccent, hexToRgb(theme.accent));
    gl.uniform3fv(uni.tower.uViolet, hexToRgb("#8B7CFF"));
    gl.uniform3fv(uni.tower.uCyan, hexToRgb("#5CFFF2"));
    gl.uniform3fv(uni.tower.uAmber, hexToRgb("#FFB020"));
    gl.uniform3fv(uni.tower.uKeyDir, [0.42, 0.84, 0.32]);
    gl.uniform3fv(uni.tower.uKeyColor, hexToRgb(theme.key));
    gl.uniform3fv(uni.tower.uRimDir, [-0.62, 0.28, -0.48]);
    gl.uniform3fv(uni.tower.uRimColor, hexToRgb(theme.rim));
    gl.uniform3fv(uni.tower.uFog, fog);
    gl.uniform3fv(uni.tower.uEye, e);
    gl.uniform1f(uni.tower.uFog0, span * 0.55);
    gl.uniform1f(uni.tower.uFog1, span * 2.6);
    bindTowerAttribs();
    gl.drawArraysInstanced(gl.TRIANGLES, 0, towerVerts, towerCount);
    clearDivisors();
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
  gl.depthMask(false);
  if (pointCount) {
    gl.useProgram(pointProg);
    gl.uniformMatrix4fv(uni.point.uMvp, false, mvp);
    gl.uniform1f(uni.point.uScale, canvas.height / 700);
    gl.uniform3fv(uni.point.uAccent, hexToRgb(theme.accent));
    gl.bindBuffer(gl.ARRAY_BUFFER, pointBuf);
    attribs(1);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
    gl.drawArrays(gl.POINTS, 0, pointCount);
  }
  if (selected) {
    gl.useProgram(ringProg);
    gl.uniformMatrix4fv(uni.ring.uMvp, false, mvp);
    gl.uniform2f(uni.ring.uCenter, selected.x, selected.z);
    gl.uniform1f(uni.ring.uRadius, Math.max(4.5, Math.min(12, cam.dist * 0.28)));
    gl.uniform3fv(uni.ring.uAccent, hexToRgb(theme.accent));
    gl.uniform1f(uni.ring.uTime, time);
    gl.bindBuffer(gl.ARRAY_BUFFER, ringBuf);
    attribs(1);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.drawArrays(gl.TRIANGLE_FAN, 0, ringVerts);
  }
  gl.depthMask(true);
  gl.disable(gl.BLEND);
}
function drawOnce(now) {
  if (!gl || !built) return;
  const time = STILL || BENCH ? (BENCH ? now / 1000 : TIME0) : now / 1000;
  advanceParticles(time);
  paintFx();
  const pack = mvpNow();
  const fog = hexToRgb(theme.fog);
  if (bloomOk) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(fog[0], fog[1], fog[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    drawScene(look(pack.eye, [cam.tx, 0.6, cam.tz]), pack.mvp, time, pack.eye);
    gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, bloomFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bloomA, 0);
    gl.viewport(0, 0, bloomW, bloomH);
    gl.useProgram(brightProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneTex);
    gl.uniform1i(uni.bright.uTex, 0);
    gl.uniform1f(uni.bright.uThreshold, theme.threshold || 0.65);
    blit();
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bloomB, 0);
    gl.useProgram(blurProg);
    gl.bindTexture(gl.TEXTURE_2D, bloomA);
    gl.uniform1i(uni.blur.uTex, 0);
    gl.uniform2f(uni.blur.uDir, 1 / bloomW, 0);
    blit();
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bloomA, 0);
    gl.bindTexture(gl.TEXTURE_2D, bloomB);
    gl.uniform2f(uni.blur.uDir, 0, 1 / bloomH);
    blit();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(compositeProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneTex);
    gl.uniform1i(uni.composite.uScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, bloomA);
    gl.uniform1i(uni.composite.uBloom, 1);
    gl.uniform1f(uni.composite.uStrength, theme.bloom || 0.6);
    gl.uniform1f(uni.composite.uVignette, theme.dark ? 0.18 : 0.06);
    blit();
  } else {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(fog[0], fog[1], fog[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    drawScene(look(pack.eye, [cam.tx, 0.6, cam.tz]), pack.mvp, time, pack.eye);
  }
  if (!BENCH && frames % 6 === 0) labels(pack.mvp);
  if (!BENCH && frames % 10 === 0) minimap();
}
function blit() {
  gl.bindBuffer(gl.ARRAY_BUFFER, triBuf);
  attribs(1);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
function labels(mvp) {
  const host = document.getElementById("labels");
  host.replaceChildren();
  if (cam.dist > 26 && !selected) return;
  const rect = canvas.getBoundingClientRect();
  const picks = [];
  (city.buildings || []).forEach(b => {
    if (selected && focus.has(b.id)) picks.push(b);
    else if (cam.dist < 22 && b.h > 3.1) picks.push(b);
  });
  picks.slice(0, 16).forEach(b => {
    const p = project(b.x, b.h + 0.35, b.z, mvp);
    if (!p) return;
    const span = document.createElement("span");
    span.textContent = b.label;
    span.style.left = (p[0] * 0.5 + 0.5) * rect.width + "px";
    span.style.top = (-p[1] * 0.5 + 0.5) * rect.height + "px";
    host.appendChild(span);
  });
}
function minimap() {
  const c = document.getElementById("minimap");
  const g = c.getContext("2d");
  const box = bounds();
  const sx = (c.width - 16) / ((box.maxX - box.minX) || 1);
  const sz = (c.height - 16) / ((box.maxZ - box.minZ) || 1);
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = theme.ground;
  g.fillRect(0, 0, c.width, c.height);
  (city.regions || []).forEach(r => {
    g.fillStyle = theme.district;
    g.strokeStyle = theme.edge;
    g.globalAlpha = 0.9;
    const x = 8 + (r.x - r.w / 2 - box.minX) * sx;
    const y = 8 + (r.z - r.h / 2 - box.minZ) * sz;
    g.fillRect(x, y, Math.max(2, r.w * sx), Math.max(2, r.h * sz));
    g.strokeRect(x, y, Math.max(2, r.w * sx), Math.max(2, r.h * sz));
  });
  g.globalAlpha = 1;
  (city.buildings || []).forEach(b => {
    const t = b.heat || 0;
    g.fillStyle = t > 0.66 ? theme.risk : t > 0.35 ? theme.mid : theme.healthy;
    g.fillRect(8 + (b.x - box.minX) * sx, 8 + (b.z - box.minZ) * sz, 2, 2);
  });
  g.strokeStyle = theme.accent;
  g.lineWidth = 1.5;
  g.beginPath();
  g.arc(8 + (cam.tx - box.minX) * sx, 8 + (cam.tz - box.minZ) * sz, 4, 0, Math.PI * 2);
  g.stroke();
}
function ease(dt) {
  const k = 1 - Math.exp(-dt * 6);
  cam.yaw += (cam.fyaw - cam.yaw) * k;
  cam.pitch += (cam.fpitch - cam.pitch) * k;
  cam.dist += (cam.fdist - cam.dist) * k;
  cam.tx += (cam.ftx - cam.tx) * k;
  cam.tz += (cam.ftz - cam.tz) * k;
}
function loop(now) {
  if (!fpsStamp) fpsStamp = now;
  frames++;
  const dt = Math.min(0.05, (now - (loop.prev || now)) / 1000);
  loop.prev = now;
  if (!dragging) idle += dt; else idle = 0;
  if (!SHOT && idle > 1.4 && !selected) cam.fyaw += dt * 0.045;
  ease(dt || 0.016);
  drawOnce(now);
  if (now - fpsStamp > 500) {
    fps = frames * 1000 / (now - fpsStamp);
    frames = 0; fpsStamp = now;
    const towers = (city.buildings || []).length;
    document.getElementById("status").textContent = towers.toLocaleString() + " towers · " + (city.regions || []).length + " blocks · " + fps.toFixed(0) + " fps";
  }
  requestAnimationFrame(loop);
}
function riskWord(heat) { return heat < 0.28 ? "Quiet" : heat < 0.62 ? "Watch" : "At risk"; }
function select(b, panel) {
  selected = b;
  const flows = splitFlows(b);
  focus = new Set([b.id, ...flows.near.callers.map(item => item.id), ...flows.near.callees.map(item => item.id)]);
  rebuildFlows();
  cam.ftx = b.x; cam.ftz = b.z;
  cam.fdist = Math.max(7, Math.min(cam.fdist, 16));
  cam.fpitch = 0.94;
  document.getElementById("node-body").textContent = b.why || b.label;
  const labels = list => list.map(item => item.label).filter(Boolean);
  const callers = labels(flows.near.callers);
  const callees = labels(flows.near.callees);
  const farther = labels([...flows.far.callers, ...flows.far.callees]);
  const lines = [
    "Callers: " + (callers.join(", ") || "none in this neighborhood"),
    "Callees: " + (callees.join(", ") || "none in this neighborhood"),
  ];
  if (farther.length) lines.push("Farther calls, not drawn across the city: " + farther.join(", "));
  lines.push(b.why || "");
  document.getElementById("impact-body").textContent = lines.join("\n");
  if (panel) showPanel("node");
}
function rayPick(ev) {
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = -(((ev.clientY - rect.top) / rect.height) * 2 - 1);
  const mvp = mvpNow().mvp;
  let best = null, bestD = 0.06;
  for (const b of city.buildings || []) {
    const p = project(b.x, b.h * 0.55, b.z, mvp);
    if (!p) continue;
    const d = Math.hypot(p[0] - ndcX, p[1] - ndcY);
    if (d < bestD) { bestD = d; best = b; }
  }
  return best;
}
function placeTip(b, ev) {
  const tip = document.getElementById("tip");
  const stage = document.getElementById("stage").getBoundingClientRect();
  tip.replaceChildren();
  const title = document.createElement("strong");
  title.textContent = b.label;
  const file = document.createElement("div");
  file.className = "muted";
  file.textContent = b.file;
  const meta = document.createElement("div");
  meta.textContent = riskWord(b.heat || 0) + " · " + (b.degree || 0) + " connections";
  tip.append(title, file, meta);
  tip.style.display = "block";
  tip.style.left = (ev.clientX - stage.left + 16) + "px";
  tip.style.top = (ev.clientY - stage.top + 16) + "px";
}
canvas.addEventListener("pointerdown", ev => { dragging = true; idle = 0; last = [ev.clientX, ev.clientY]; });
window.addEventListener("pointerup", () => { dragging = false; });
window.addEventListener("pointermove", ev => {
  if (!city) return;
  if (dragging && last) {
    cam.fyaw += (ev.clientX - last[0]) * 0.005;
    cam.fpitch = Math.max(0.4, Math.min(1.25, cam.fpitch - (ev.clientY - last[1]) * 0.004));
    last = [ev.clientX, ev.clientY];
    idle = 0;
    return;
  }
  if (BENCH) return;
  const b = rayPick(ev);
  hoverId = b ? b.id : null;
  const tip = document.getElementById("tip");
  if (!b) { tip.style.display = "none"; return; }
  placeTip(b, ev);
});
canvas.addEventListener("wheel", ev => {
  ev.preventDefault();
  cam.fdist = Math.max(4, Math.min(220, cam.fdist * (ev.deltaY > 0 ? 1.08 : 0.92)));
  idle = 0;
}, {passive: false});
canvas.addEventListener("click", ev => { if (!city || BENCH) return; const b = rayPick(ev); if (b) select(b, true); });
document.getElementById("q").addEventListener("input", () => {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const list = document.getElementById("hits");
  list.replaceChildren();
  if (!q) return;
  (city.buildings || []).filter(b => (b.label + " " + b.file).toLowerCase().includes(q)).slice(0, 12).forEach(b => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = b.label + "  " + String(b.file).split("/").slice(-2).join("/");
    btn.onclick = () => select(b, true);
    li.appendChild(btn); list.appendChild(li);
  });
});
function kindOf(event) {
  if (event.kind === "memory" || event.kind === "impact" || event.kind === "call") return event.kind;
  const tool = event.tool || "";
  if (tool === "recall" || tool === "remember" || tool === "memories_about") return "memory";
  if (tool === "graphify_impact" || tool === "impact_and_risk" || tool === "detect_changes" || tool === "affected") return "impact";
  return "call";
}
function pulseEvent(event, holdCamera) {
  const kind = kindOf(event);
  const prefix = kind === "memory" ? "mem:" : kind === "impact" ? "impact:" : "";
  (event.node_ids || []).forEach(id => {
    // The newest event owns the tower. Leaving an older channel at full
    // strength lets amber win in the shader after the highlighted event
    // has moved on, and the scrubber freezes that color.
    pulses.delete(id);
    pulses.delete("mem:" + id);
    pulses.delete("impact:" + id);
    pulses.set(prefix + id, 1);
    const b = (city.buildings || [])[byId.get(id)];
    if (b && !holdCamera && !STILL && followLive) { cam.ftx = b.x; cam.ftz = b.z; }
  });
}
function renderTimeline(upto) {
  const list = document.getElementById("timeline");
  list.replaceChildren();
  activityEvents.slice(0, upto).slice(-12).forEach((event, index, rows) => {
    const li = document.createElement("li");
    if (index === rows.length - 1) li.className = "current";
    const time = document.createElement("time");
    time.textContent = (event.duration_ms || 0) + " ms ";
    const phrase = document.createElement("span");
    phrase.textContent = event.phrase || event.tool || "tool";
    phrase.className = kindOf(event);
    const detail = document.createElement("div");
    detail.className = "lede";
    detail.textContent = event.summary || "";
    li.append(time, phrase, detail);
    list.appendChild(li);
  });
}
function showReplay(upto) {
  pulses.clear();
  const start = Math.max(0, upto - 3);
  for (let i = start; i < upto; i++) pulseEvent(activityEvents[i], true);
  renderTimeline(upto);
  const label = document.getElementById("scrub-label");
  label.textContent = followLive ? "Live" : upto + " / " + activityEvents.length;
}
function addActivity(event, holdCamera) {
  activityEvents.push(event);
  const input = document.getElementById("scrub");
  input.max = String(activityEvents.length);
  const summary = document.getElementById("activity-summary");
  summary.textContent = activityEvents.length + " recorded tool call" + (activityEvents.length === 1 ? "." : "s.");
  if (!followLive) return;
  input.value = String(activityEvents.length);
  replayHold = false;
  pulseEvent(event, holdCamera);
  renderTimeline(activityEvents.length);
  document.getElementById("scrub-label").textContent = "Live";
}
const scrub = document.getElementById("scrub");
scrub.addEventListener("input", () => {
  clearInterval(playTimer);
  const upto = Number(scrub.value);
  followLive = upto >= activityEvents.length;
  replayHold = !followLive;
  showReplay(upto);
});
document.getElementById("scrub-play").onclick = () => {
  if (!activityEvents.length) return;
  clearInterval(playTimer);
  followLive = false;
  replayHold = false;
  let frame = Number(scrub.value);
  if (frame >= activityEvents.length) frame = 0;
  playTimer = setInterval(() => {
    frame += 1;
    scrub.value = String(frame);
    showReplay(frame);
    if (frame >= activityEvents.length) {
      clearInterval(playTimer);
      followLive = true;
      replayHold = false;
      document.getElementById("scrub-label").textContent = "Live";
    }
  }, 700);
};
function seedActivity() {
  if (!selected) return;
  const link = (city.links || {})[selected.id] || {};
  const ids = [selected.id, ...(link.callers || []).slice(0, 2), ...(link.callees || []).slice(0, 2)];
  addActivity({tool: "graphify_impact", kind: "impact", phrase: "computing impact of " + selected.label, duration_ms: 24, summary: selected.why || "", node_ids: [selected.id]}, true);
  addActivity({tool: "graphify_trace", kind: "call", phrase: "tracing callers of " + selected.label, duration_ms: 11, summary: "Callers ride the arc into the selection.", node_ids: ids}, true);
  addActivity({tool: "recall", kind: "memory", phrase: "recalling memory about " + selected.label, duration_ms: 7, summary: "Memory read.", node_ids: [selected.id]}, true);
}
function boot() {
  if (!gl) { document.getElementById("status").textContent = "WebGL2 is unavailable in this browser."; return; }
  try { initGl(); } catch (err) { document.getElementById("status").textContent = String(err.message || err); document.body.dataset.ready = "error"; return; }
  if ((!city || !(city.buildings || []).length) && !BENCH) {
    document.getElementById("status").textContent = "No graph yet. Run graphify extract .";
    return;
  }
  resize();
  upload();
  if (SHOT === "activity") seedActivity();
  if (BENCH) {
    const samples = 48;
    const t0 = performance.now();
    for (let i = 0; i < samples; i++) drawOnce(t0 + i * 16);
    const ms = (performance.now() - t0) / samples;
    const rate = 1000 / ms;
    document.body.dataset.fps = rate.toFixed(1);
    document.body.dataset.ready = "1";
    document.getElementById("status").textContent = BENCH.toLocaleString() + " towers · " + rate.toFixed(1) + " fps";
    document.title = "FPS " + rate.toFixed(1);
    return;
  }
  if (STILL) {
    requestAnimationFrame(() => { resize(); snap(); drawOnce(performance.now()); document.body.dataset.ready = "1"; });
    return;
  }
  document.body.dataset.ready = "1";
  requestAnimationFrame(loop);
  if (BOOT && BOOT.static) {
    demo.forEach(event => addActivity(event, true));
    document.getElementById("activity-summary").textContent = "Static snapshot. A live server streams each tool call onto the map.";
    document.getElementById("wiki-body").textContent = "wiki.md sits next to this page.";
  } else {
    fetch("/api/activity").then(r => r.json()).then(report => {
      document.getElementById("activity-summary").textContent = report.summary || "";
      (report.sessions || []).forEach(s => (s.events || []).forEach(event => addActivity(event, true)));
      if (report.enabled !== false && window.EventSource) {
        const src = new EventSource("/api/activity/stream");
        src.onmessage = msg => addActivity(JSON.parse(msg.data), false);
      }
    }).catch(() => {});
    fetch("/api/memories").then(r => r.json()).then(data => {
      document.getElementById("memories").textContent = (data.memories || []).map(m => m.status + ": " + m.text).join("\n") || "No memories yet.";
    }).catch(() => {});
    fetch("/api/wiki").then(r => r.text()).then(text => { document.getElementById("wiki-body").textContent = text; }).catch(() => {});
    document.getElementById("ask-btn").onclick = async () => {
      const res = await fetch("/api/ask", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({question: document.getElementById("question").value})});
      document.getElementById("ask-body").textContent = JSON.stringify(await res.json(), null, 2);
    };
  }
}
window.addEventListener("error", ev => { document.getElementById("status").textContent = String(ev.message || "error"); document.body.dataset.ready = "error"; });
if (city || BENCH) boot();
else fetch("/api/city").then(r => r.json()).then(data => { city = data; boot(); }).catch(() => boot());
</script>
</body>
</html>

"""
