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
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cartograph</title>
<style>
  :root {
    --bg: #07080d;
    --panel: rgba(16, 19, 26, 0.88);
    --line: #2a3142;
    --text: #e7e9ee;
    --muted: #8b93a7;
    --accent: #8b7cff;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); font: 14px/1.45 ui-sans-serif, "Segoe UI", Inter, sans-serif; }
  body { display: grid; grid-template-rows: 52px 1fr; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 0 16px; border-bottom: 1px solid var(--line); background: #0c0e14; }
  header h1 { font-size: 15px; letter-spacing: 0.14em; text-transform: uppercase; margin: 0; font-weight: 600; }
  header h1 span { color: var(--accent); }
  header p { margin: 0; color: var(--muted); font-size: 12px; }
  main { display: grid; grid-template-columns: 1fr 320px; min-height: 0; }
  #stage { position: relative; min-width: 0; }
  canvas#view { width: 100%; height: 100%; display: block; }
  #minimap { position: absolute; left: 14px; bottom: 14px; width: 160px; height: 110px; border: 1px solid var(--line); border-radius: 8px; background: rgba(7,8,13,0.72); }
  #legend { position: absolute; left: 14px; top: 14px; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; font-size: 12px; backdrop-filter: blur(8px); }
  .swatch { display: inline-block; width: 9px; height: 9px; border-radius: 99px; margin-right: 6px; }
  #tip { position: absolute; pointer-events: none; display: none; max-width: 280px; background: #121722; border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; font-size: 12px; box-shadow: 0 12px 40px rgba(0,0,0,.45); }
  #hint { position: absolute; right: 16px; bottom: 16px; max-width: 280px; background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; }
  #hint strong { display: block; margin-bottom: 4px; }
  #hint button { margin-top: 8px; background: var(--accent); color: white; border: 0; border-radius: 8px; padding: 6px 10px; font: inherit; cursor: pointer; }
  aside { border-left: 1px solid var(--line); background: #0e1118; overflow: auto; padding: 12px; }
  nav { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  nav button { font: inherit; color: var(--text); background: transparent; border: 1px solid var(--line); border-radius: 999px; padding: 4px 10px; cursor: pointer; }
  nav button.active { background: var(--accent); border-color: var(--accent); }
  input, textarea { width: 100%; font: inherit; color: var(--text); background: #151922; border: 1px solid var(--line); border-radius: 8px; padding: 8px; }
  .panel { display: none; }
  .panel.active { display: block; }
  #timeline { list-style: none; padding: 0; margin: 0; }
  #timeline li { border-bottom: 1px solid var(--line); padding: 8px 0; }
  #timeline time { color: var(--muted); font-variant-numeric: tabular-nums; }
  #timeline .mem { color: #3ee0ff; }
  pre { white-space: pre-wrap; font: 12px/1.4 ui-monospace, monospace; color: #c9d0dc; }
  #labels { position: absolute; inset: 0; pointer-events: none; overflow: hidden; }
  #labels span { position: absolute; font-size: 11px; color: #f4f6fb; text-shadow: 0 1px 2px #000; transform: translate(-50%, -120%); white-space: nowrap; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } aside { max-height: 42vh; } }
</style>
</head>
<body>
<header>
  <h1>Carto<span>graph</span></h1>
  <p id="status">City map loading…</p>
</header>
<main>
  <div id="stage">
    <canvas id="view"></canvas>
    <div id="labels"></div>
    <canvas id="minimap" width="160" height="110" aria-label="Minimap"></canvas>
    <div id="legend"></div>
    <div id="tip" role="tooltip"></div>
    <div id="hint">
      <strong>This is a code city.</strong>
      Districts are communities. Taller towers are more connected. Warm towers are risky: churn, or no test.
      <div><button type="button" id="hint-ok">Got it</button></div>
    </div>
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
    </nav>
    <section id="search" class="panel active">
      <input id="q" type="search" placeholder="Fly to a symbol or file">
      <p style="color:#8b93a7">Drag to orbit. Scroll to zoom. Click a tower for callers and callees.</p>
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
      <p id="activity-summary">Agent tool calls land here and pulse on the map.</p>
      <ol id="timeline"></ol>
    </section>
  </aside>
</main>
<script>
const BOOT = /*__DATA__*/null;
const canvas = document.getElementById("view");
const gl = canvas.getContext("webgl2", {antialias: true, alpha: false});
let city = BOOT && BOOT.city;
const byId = new Map();
const cam = {yaw: 0.65, pitch: 1.02, dist: 48, tx: 0, tz: 0, fyaw: 0.65, fpitch: 1.02, fdist: 48, ftx: 0, ftz: 0};
let selected = null;
let hover = null;
let focus = new Set();
let pulses = new Map();
let dragging = false, last = null;
let built = false;
const demo = (BOOT && BOOT.activity) || [];

function showPanel(name) {
  document.querySelectorAll("nav button").forEach(b => b.classList.toggle("active", b.dataset.panel === name));
  document.querySelectorAll("aside .panel").forEach(p => { if (p.id) p.classList.toggle("active", p.id === name); });
}
document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => showPanel(b.dataset.panel)));
document.getElementById("hint-ok").onclick = () => document.getElementById("hint").remove();

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  canvas.width = Math.max(2, r.width);
  canvas.height = Math.max(2, r.height);
  if (gl) gl.viewport(0, 0, canvas.width, canvas.height);
}
window.addEventListener("resize", resize);

function persp(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,(2*far*near)*nf,0]);
}
function look(eye, target) {
  let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
  let xx = zy*0 - zz*1, xy = zz*0 - zx*0, xz = zx*1 - zy*0;
  let xl = Math.hypot(xx, xy, xz) || 1; xx/=xl; xy/=xl; xz/=xl;
  const yx = xy*zz - xz*zy, yy = xz*zx - xx*zz, yz = xx*zy - xy*zx;
  return new Float32Array([xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0, -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1]);
}
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  }
  return o;
}
function eye() {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  return [cam.tx + cam.dist * cp * Math.sin(cam.yaw), cam.dist * sp, cam.tz + cam.dist * cp * Math.cos(cam.yaw)];
}
function project(x, y, z, mvp) {
  const w = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
  if (w <= 0.05) return null;
  return [(mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12]) / w, (mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13]) / w];
}

const VS = `#version 300 es
layout(location=0) in vec3 corner;
layout(location=1) in vec4 inst;
layout(location=2) in vec3 fx;
uniform mat4 uMvp;
uniform float uTime;
out vec3 vCol;
void main() {
  float h = max(inst.z, 0.2);
  vec3 p = vec3(inst.x + corner.x * 0.28, corner.y * h, inst.y + corner.z * 0.28);
  float shade = 0.45 + 0.55 * corner.y;
  vec3 cool = vec3(0.12, 0.78, 0.62);
  vec3 hot = vec3(1.0, 0.28, 0.42);
  vec3 base = mix(cool, hot, clamp(inst.w, 0.0, 1.0));
  vCol = base * shade * fx.x;
  vCol += vec3(0.55, 0.45, 1.0) * fx.y;
  vCol += vec3(0.25, 0.9, 1.0) * fx.z;
  gl_Position = uMvp * vec4(p, 1.0);
}`;
const FS = `#version 300 es
precision highp float;
in vec3 vCol;
out vec4 o;
void main() { o = vec4(vCol, 1.0); }`;
const RVS = `#version 300 es
layout(location=0) in vec3 p;
layout(location=1) in vec3 c;
uniform mat4 uMvp;
out vec3 vC;
void main() { vC = c; gl_Position = uMvp * vec4(p, 1.0); }`;
const RFS = `#version 300 es
precision highp float;
in vec3 vC;
out vec4 o;
void main() { o = vec4(vC, 0.55); }`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  return s;
}
function program(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  return p;
}
function cube() {
  const p = [
    [-.5,0,-.5],[.5,0,-.5],[.5,1,-.5],[-.5,0,-.5],[.5,1,-.5],[-.5,1,-.5],
    [-.5,0,.5],[.5,1,.5],[.5,0,.5],[-.5,0,.5],[-.5,1,.5],[.5,1,.5],
    [-.5,0,-.5],[-.5,1,-.5],[-.5,1,.5],[-.5,0,-.5],[-.5,1,.5],[-.5,0,.5],
    [.5,0,-.5],[.5,1,.5],[.5,1,-.5],[.5,0,-.5],[.5,0,.5],[.5,1,.5],
    [-.5,1,-.5],[.5,1,-.5],[.5,1,.5],[-.5,1,-.5],[.5,1,.5],[-.5,1,.5],
    [-.5,0,-.5],[.5,0,.5],[.5,0,-.5],[-.5,0,-.5],[-.5,0,.5],[.5,0,.5]
  ];
  return new Float32Array(p.flat());
}

let lineProg, lineBuf, lineCount = 0;
const LVS = `#version 300 es
layout(location=0) in vec3 p;
uniform mat4 uMvp;
void main(){ gl_Position = uMvp * vec4(p, 1.0); }`;
const LFS = `#version 300 es
precision highp float;
uniform float uTime;
out vec4 o;
void main(){ o = vec4(0.62, 0.55, 1.0, 0.55 + 0.35 * sin(uTime * 4.0)); }`;

function upload() {
  if (!gl || !city) return;
  lineProg = program(LVS, LFS);
  lineBuf = gl.createBuffer();
  towerProg = program(VS, FS);
  regionProg = program(RVS, RFS);
  cubeBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, cubeBuf);
  gl.bufferData(gl.ARRAY_BUFFER, cube(), gl.STATIC_DRAW);
  const towers = city.buildings || [];
  towerCount = towers.length;
  const inst = new Float32Array(towerCount * 4);
  const fx = new Float32Array(towerCount * 3);
  towers.forEach((b, i) => {
    byId.set(b.id, i);
    inst.set([b.x, b.z, b.h, b.heat], i * 4);
    fx.set([1, 0, 0], i * 3);
  });
  instBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, inst, gl.DYNAMIC_DRAW);
  fxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
  gl.bufferData(gl.ARRAY_BUFFER, fx, gl.DYNAMIC_DRAW);
  const rv = [];
  (city.regions || []).forEach(r => {
    const poly = r.polygon || [];
    if (poly.length < 3) return;
    const hue = r.hue || 0.6;
    const col = [0.10 + 0.15*hue, 0.12 + 0.08*(1-hue), 0.22 + 0.25*hue];
    const cx = poly.reduce((s, p) => s + p[0], 0) / poly.length;
    const cz = poly.reduce((s, p) => s + p[1], 0) / poly.length;
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i+1)%poly.length];
      rv.push(cx, 0.02, cz, ...col, a[0], 0.02, a[1], ...col, b[0], 0.02, b[1], ...col);
    }
  });
  regionBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, regionBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(rv), gl.STATIC_DRAW);
  regionCount = rv.length / 6;
  const box = document.getElementById("legend");
  box.innerHTML = "";
  (city.legend || []).forEach(item => {
    const row = document.createElement("div");
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = item.swatch;
    row.append(sw, document.createTextNode(item.label));
    box.appendChild(row);
  });
  const xs = towers.map(b => b.x), zs = towers.map(b => b.z);
  const cx = xs.reduce((s,v)=>s+v,0) / (xs.length || 1);
  const cz = zs.reduce((s,v)=>s+v,0) / (zs.length || 1);
  cam.tx = cam.ftx = cx; cam.tz = cam.ftz = cz;
  const span = Math.max(8, Math.hypot((Math.max(...xs)-Math.min(...xs))||8, (Math.max(...zs)-Math.min(...zs))||8));
  cam.dist = cam.fdist = span * 0.85;
  applyShot(span);
  built = true;
  document.getElementById("status").textContent = towers.length + " towers · " + (city.regions||[]).length + " districts";
}

function applyShot(span) {
  const shot = new URLSearchParams(location.search).get("shot") || "";
  const az = parseFloat(new URLSearchParams(location.search).get("az") || "");
  if (!Number.isNaN(az)) { cam.yaw = az; cam.fyaw = az; }
  if (shot) { const hint = document.getElementById("hint"); if (hint) hint.remove(); }
  if (shot === "zoom" && city.regions && city.regions[0]) {
    cam.ftx = city.regions[0].x; cam.ftz = city.regions[0].z; cam.fdist = Math.max(8, span * 0.22);
  }
  if (shot === "focus" || shot === "activity") {
    const tall = [...(city.buildings||[])].sort((a,b)=>b.h-a.h)[0];
    if (tall) select(tall, false);
    cam.fdist = Math.max(10, span * 0.28);
  }
  if (shot === "activity") showPanel("activity");
  cam.dist = cam.fdist; cam.tx = cam.ftx; cam.tz = cam.ftz;
}

function syncEdges() {
  const data = [];
  if (selected) {
    const link = (city.links || {})[selected.id] || {};
    for (const id of [...(link.callers || []), ...(link.callees || [])]) {
      const other = (city.buildings || [])[byId.get(id)];
      if (!other) continue;
      data.push(selected.x, selected.h * 0.55, selected.z, other.x, other.h * 0.55, other.z);
    }
  }
  lineCount = data.length / 3;
  gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
}
function paintFx() {
  if (!fxBuf) return;
  const fx = new Float32Array(towerCount * 3);
  const now = performance.now();
  (city.buildings || []).forEach((b, i) => {
    const on = !selected || focus.has(b.id);
    const pulse = pulses.get(b.id) || 0;
    const mem = pulses.get("mem:"+b.id) || 0;
    fx.set([on ? 1 : 0.16, Math.max(0, pulse), Math.max(0, mem)], i * 3);
    if (pulse > 0) pulses.set(b.id, pulse - 0.01);
    if (mem > 0) pulses.set("mem:"+b.id, mem - 0.008);
  });
  gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, fx);
}

function draw() {
  if (!gl) { document.getElementById("status").textContent = "WebGL2 is unavailable in this browser."; return; }
  if (!built) return;
  cam.yaw += (cam.fyaw - cam.yaw) * 0.08;
  cam.pitch += (cam.fpitch - cam.pitch) * 0.08;
  cam.dist += (cam.fdist - cam.dist) * 0.08;
  cam.tx += (cam.ftx - cam.tx) * 0.08;
  cam.tz += (cam.ftz - cam.tz) * 0.08;
  paintFx();
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0.027, 0.031, 0.05, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  const aspect = canvas.width / Math.max(1, canvas.height);
  const mvp = mul(persp(0.9, aspect, 0.1, 400), look(eye(), [cam.tx, 0.4, cam.tz]));
  gl.useProgram(regionProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(regionProg, "uMvp"), false, mvp);
  gl.bindBuffer(gl.ARRAY_BUFFER, regionBuf);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  gl.drawArrays(gl.TRIANGLES, 0, regionCount);
  gl.useProgram(towerProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(towerProg, "uMvp"), false, mvp);
  gl.uniform1f(gl.getUniformLocation(towerProg, "uTime"), performance.now()/1000);
  gl.bindBuffer(gl.ARRAY_BUFFER, cubeBuf);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0); gl.vertexAttribDivisor(0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 16, 0); gl.vertexAttribDivisor(1, 1);
  gl.bindBuffer(gl.ARRAY_BUFFER, fxBuf);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 12, 0); gl.vertexAttribDivisor(2, 1);
  gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, towerCount);
  gl.vertexAttribDivisor(1, 0); gl.vertexAttribDivisor(2, 0);
  if (lineCount > 1) {
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMvp"), false, mvp);
    gl.uniform1f(gl.getUniformLocation(lineProg, "uTime"), performance.now()/1000);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.lineWidth(1);
    gl.drawArrays(gl.LINES, 0, lineCount);
  }
  labels(mvp);
  minimap();
  requestAnimationFrame(draw);
}

function labels(mvp) {
  const host = document.getElementById("labels");
  host.innerHTML = "";
  if (cam.dist > 28) return;
  const picks = (city.buildings || []).filter(b => b.h > 2.2 || (selected && focus.has(b.id))).slice(0, 18);
  for (const b of picks) {
    const p = project(b.x, b.h + 0.2, b.z, mvp);
    if (!p) continue;
    const span = document.createElement("span");
    span.textContent = b.label;
    span.style.left = ((p[0] * 0.5 + 0.5) * canvas.width) + "px";
    span.style.top = ((-p[1] * 0.5 + 0.5) * canvas.height) + "px";
    host.appendChild(span);
  }
}
function minimap() {
  const c = document.getElementById("minimap");
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  const towers = city.buildings || [];
  if (!towers.length) return;
  const xs = towers.map(b => b.x), zs = towers.map(b => b.z);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minZ = Math.min(...zs), maxZ = Math.max(...zs);
  towers.forEach(b => {
    const x = (b.x - minX) / ((maxX - minX) || 1) * (c.width - 8) + 4;
    const y = (b.z - minZ) / ((maxZ - minZ) || 1) * (c.height - 8) + 4;
    g.fillStyle = b.heat > 0.55 ? "#ff4d6d" : "#1ee0a0";
    g.fillRect(x, y, 2, 2);
  });
}
function select(b, panel) {
  selected = b;
  focus = new Set([b.id, ...((city.links[b.id]||{}).callers||[]), ...((city.links[b.id]||{}).callees||[])]);
  syncEdges();
  cam.ftx = b.x; cam.ftz = b.z; cam.fdist = Math.max(6, Math.min(cam.dist, 16));
  document.getElementById("node-body").textContent = b.why;
  const callers = ((city.links[b.id]||{}).callers||[]).map(id => (city.buildings.find(x => x.id===id)||{}).label).filter(Boolean);
  const callees = ((city.links[b.id]||{}).callees||[]).map(id => (city.buildings.find(x => x.id===id)||{}).label).filter(Boolean);
  document.getElementById("impact-body").textContent = "Callers: " + (callers.join(", ") || "none indexed") + "\nCallees: " + (callees.join(", ") || "none indexed") + "\n" + b.why;
  if (panel) showPanel("node");
}
function rayPick(ev) {
  const towers = city.buildings || [];
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = -(((ev.clientY - rect.top) / rect.height) * 2 - 1);
  const mvp = mul(persp(0.9, canvas.width/Math.max(1,canvas.height), 0.1, 400), look(eye(), [cam.tx, 0.4, cam.tz]));
  let best = null, bestD = 0.08;
  for (const b of towers) {
    const p = project(b.x, b.h * 0.5, b.z, mvp);
    if (!p) continue;
    const d = Math.hypot(p[0] - ndcX, p[1] - ndcY);
    if (d < bestD) { bestD = d; best = b; }
  }
  return best;
}
canvas.addEventListener("mousedown", ev => { dragging = true; last = [ev.clientX, ev.clientY]; });
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", ev => {
  if (dragging && last) {
    cam.fyaw += (ev.clientX - last[0]) * 0.005;
    cam.fpitch = Math.max(0.35, Math.min(1.35, cam.fpitch - (ev.clientY - last[1]) * 0.004));
    last = [ev.clientX, ev.clientY];
    return;
  }
  if (!city) return;
  const b = rayPick(ev);
  const tip = document.getElementById("tip");
  if (!b) { tip.style.display = "none"; return; }
  tip.style.display = "block";
  tip.style.left = (ev.clientX + 14) + "px";
  tip.style.top = (ev.clientY + 14) + "px";
  tip.textContent = b.why;
});
canvas.addEventListener("wheel", ev => { ev.preventDefault(); cam.fdist = Math.max(4, Math.min(120, cam.fdist * (ev.deltaY > 0 ? 1.08 : 0.92))); }, {passive:false});
canvas.addEventListener("click", ev => { const b = rayPick(ev); if (b) select(b, true); });
document.getElementById("q").addEventListener("input", () => {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const list = document.getElementById("hits");
  list.innerHTML = "";
  (city.buildings||[]).filter(b => (b.label + " " + b.file).toLowerCase().includes(q)).slice(0, 10).forEach(b => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button"; btn.textContent = b.label + "  " + b.file.split("/").slice(-2).join("/");
    btn.onclick = () => select(b, true);
    li.appendChild(btn); list.appendChild(li);
  });
});
function addActivity(event) {
  const mem = event.tool === "recall" || event.tool === "remember" || event.tool === "memories_about";
  (event.node_ids || []).forEach(id => {
    if (mem) pulses.set("mem:"+id, 1); else pulses.set(id, 1);
    const b = (city.buildings||[])[byId.get(id)];
    if (b) { cam.ftx = b.x; cam.ftz = b.z; }
  });
  const li = document.createElement("li");
  const time = document.createElement("time");
  time.textContent = (event.duration_ms || 0) + " ms ";
  const phrase = document.createElement("span");
  phrase.textContent = event.phrase || event.tool || "tool";
  if (mem) phrase.className = "mem";
  const detail = document.createElement("div");
  detail.textContent = event.summary || "";
  li.append(time, phrase, detail);
  document.getElementById("timeline").prepend(li);
}
function boot() {
  if (!city || !(city.buildings||[]).length) {
    document.getElementById("status").textContent = "No graph yet. Run graphify extract .";
    return;
  }
  if (!gl) { document.getElementById("status").textContent = "WebGL2 is unavailable."; return; }
  resize();
  upload();
  draw();
  if (BOOT && BOOT.static) {
    demo.forEach(addActivity);
    document.getElementById("activity-summary").textContent = "Static snapshot. A live server streams each tool call onto the map.";
    document.getElementById("wiki-body").textContent = "wiki.md sits next to this page.";
  } else {
    fetch("/api/activity").then(r => r.json()).then(report => {
      document.getElementById("activity-summary").textContent = report.summary || "";
      (report.sessions||[]).forEach(s => (s.events||[]).forEach(addActivity));
      if (report.enabled !== false && window.EventSource) {
        const src = new EventSource("/api/activity/stream");
        src.onmessage = msg => addActivity(JSON.parse(msg.data));
      }
    }).catch(() => {});
    fetch("/api/memories").then(r => r.json()).then(data => {
      document.getElementById("memories").textContent = (data.memories||[]).map(m => m.status + ": " + m.text).join("\n") || "No memories yet.";
    }).catch(() => {});
    fetch("/api/wiki").then(r => r.text()).then(t => { document.getElementById("wiki-body").textContent = t; }).catch(() => {});
    document.getElementById("ask-btn").onclick = async () => {
      const res = await fetch("/api/ask", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({question: document.getElementById("question").value})});
      document.getElementById("ask-body").textContent = JSON.stringify(await res.json(), null, 2);
    };
  }
}
if (city) boot();
else fetch("/api/city").then(r => r.json()).then(data => { city = data; boot(); }).catch(() => boot());
</script>
</body>
</html>

"""
