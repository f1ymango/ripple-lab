"""Self-contained HTML playback of corridor runs (no external libraries).

The page animates each run side by side: cells coloured by speed, lane count
as road width, on-ramp queues filling against their storage, metering rates,
active incidents, and a running total of vehicle-hours spent. Below, a
time-space heatmap per run with a cursor at the current time. Every value
shown comes from the simulation results passed in.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np

from .corridor import Corridor, Incident, Result

FRAME_S = 60.0


def _frames(r: Result, n_frames: int) -> dict:
    step = int(round(FRAME_S / r.dt_s))
    idx = np.arange(0, len(r.t_s), step)
    h = r.dt_s / 3600.0
    occupancy = (r.density.sum(axis=1) * r.corridor.cell_km + r.ramp_queue.sum(axis=1)
                 + r.origin_queue)
    cum = np.cumsum(occupancy) * h
    lanes = np.array(r.corridor.lanes)

    def pad(rows, fill):
        rows = list(rows)
        return rows + [fill] * (n_frames - len(rows))

    speed = pad(np.round(r.speed[idx]).astype(int).tolist(), [int(r.corridor.free_speed)] * len(lanes))
    queue = pad(np.round(r.ramp_queue[idx], 1).tolist(), [0.0] * r.ramp_queue.shape[1])
    meter = pad(np.round(r.meter_rate[idx]).astype(int).tolist(),
                [int(x.capacity) for x in r.corridor.on_ramps])
    blocked = pad([np.flatnonzero(r.lanes_open[i] < lanes).tolist() for i in idx], [])
    spent = pad(np.round(cum[idx], 1).tolist(), round(float(cum[-1]), 1))
    origin = pad(np.round(r.origin_queue[idx], 1).tolist(), 0.0)
    frames = {"speed": speed, "queue": queue, "meter": meter, "blocked": blocked,
              "spent": spent, "origin": origin}
    if r.speed_limit is not None and (r.speed_limit < r.corridor.free_speed).any():
        frames["limit"] = pad(np.round(r.speed_limit[idx]).astype(int).tolist(),
                              [int(r.corridor.free_speed)] * len(lanes))
    return frames


def write_playback(
    path: Path,
    title: str,
    corridor: Corridor,
    runs: dict[str, dict[str, Result]],
    scenario_labels: dict[str, str],
    incidents: dict[str, list[Incident]] | None = None,
    free_flow_veh_h: float | None = None,
) -> None:
    scenarios = {}
    for key, by_ctrl in runs.items():
        n_frames = max(int(np.ceil(len(r.t_s) * r.dt_s / FRAME_S)) for r in by_ctrl.values())
        scenarios[key] = {
            "label": scenario_labels.get(key, key),
            "frames": n_frames,
            "runs": {name: _frames(r, n_frames) for name, r in by_ctrl.items()},
            "final": {name: {
                "delay": None if free_flow_veh_h is None else
                round(r.metrics["total_time_spent_veh_h"] - free_flow_veh_h, 1),
                "ramp": round(r.metrics["ramp_queue_veh_h"], 1),
            } for name, r in by_ctrl.items()},
            "incidents": [{"cell": i.cell, "start": i.start_s / 60, "end": i.end_s / 60}
                          for i in (incidents or {}).get(key, [])],
        }
    data = {
        "title": title,
        "cellKm": corridor.cell_km,
        "lanes": list(corridor.lanes),
        "freeSpeed": corridor.free_speed,
        "onRamps": [{"cell": r.cell, "storage": r.max_queue, "capacity": r.capacity}
                    for r in corridor.on_ramps],
        "offRamps": [{"cell": r.cell, "split": r.split} for r in corridor.off_ramps],
        "scenarios": scenarios,
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = _TEMPLATE.replace("__TITLE__", escape(title)).replace("__DATA__", payload)
    path.write_text(html, encoding="utf-8", newline="\n")


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#fbfaf7; --fg:#1d1d1f; --muted:#6b6b70; --card:#ffffff; --line:#e3e1dc; --accent:#c8641e; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#17171a; --fg:#ececef; --muted:#9a9aa2; --card:#202024; --line:#34343a; --accent:#f08a3c; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width:1100px; margin:0 auto; padding:24px 20px 48px; }
  h1 { font-size:20px; margin:0 0 4px; }
  .sub { color:var(--muted); margin:0 0 18px; }
  .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:14px; }
  button, select { font:inherit; padding:6px 12px; border-radius:8px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }
  button.on { border-color:var(--accent); color:var(--accent); font-weight:600; }
  input[type=range] { flex:1; min-width:200px; accent-color:var(--accent); }
  .clock { font-variant-numeric:tabular-nums; font-weight:600; min-width:84px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px 14px; margin-bottom:12px; }
  .card h2 { font-size:14px; margin:0 0 6px; display:flex; justify-content:space-between; gap:12px; }
  .card h2 span { color:var(--muted); font-weight:400; font-variant-numeric:tabular-nums; }
  canvas { width:100%; display:block; }
  .race { display:grid; grid-template-columns: 150px 1fr 110px; gap:6px 10px; align-items:center; font-variant-numeric:tabular-nums; }
  .race .track { height:14px; background:var(--line); border-radius:7px; overflow:hidden; }
  .race .fill { height:100%; background:var(--accent); border-radius:7px; width:0; }
  .note { color:var(--muted); font-size:12.5px; margin-top:8px; }
  .legend { display:flex; align-items:center; gap:8px; color:var(--muted); font-size:12px; }
  .legend .grad { width:160px; height:10px; border-radius:5px; background:linear-gradient(90deg,#a50026,#f46d43,#fee08b,#a6d96a,#1a9850); }
</style>
</head>
<body>
<main>
  <h1 id="title"></h1>
  <p class="sub">Traffic flows left to right. Road width shows the lanes; colour shows speed. Orange bars under the road are on-ramp queues (outline = storage). Simulation results; not measured traffic.</p>
  <div class="bar" id="scenarios"></div>
  <div class="bar">
    <button id="play">&#9654; Play</button>
    <select id="rate"><option value="1">1&times;</option><option value="2" selected>2&times;</option><option value="4">4&times;</option><option value="8">8&times;</option></select>
    <span class="clock" id="clock">0:00</span>
    <input type="range" id="slider" min="0" value="0">
    <span class="legend"><span>0</span><span class="grad"></span><span>100 km/h</span></span>
  </div>
  <div id="roads"></div>
  <div class="card">
    <h2>Vehicle-hours spent so far <span id="gap"></span></h2>
    <div class="race" id="race"></div>
    <div class="note" id="final"></div>
  </div>
  <div id="heatmaps"></div>
</main>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
const stops = [[0,[165,0,38]],[25,[244,109,67]],[50,[254,224,139]],[75,[166,217,106]],[100,[26,152,80]]];
function color(v) {
  v = Math.max(0, Math.min(100, v * 100 / DATA.freeSpeed));
  for (let i = 1; i < stops.length; i++) {
    if (v <= stops[i][0]) {
      const [a, ca] = stops[i-1], [b, cb] = stops[i], t = (v - a) / (b - a);
      return `rgb(${ca.map((c, k) => Math.round(c + t * (cb[k] - c))).join(",")})`;
    }
  }
  return "rgb(26,152,80)";
}
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let scenario = Object.keys(DATA.scenarios)[0], frame = 0, playing = false, timer = null;

function fitCanvas(c, h) {
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth;
  c.width = w * dpr; c.height = h * dpr; c.style.height = h + "px";
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, w, h];
}

function build() {
  const sc = DATA.scenarios[scenario], names = Object.keys(sc.runs);
  $("scenarios").innerHTML = "";
  for (const key of Object.keys(DATA.scenarios)) {
    const b = document.createElement("button");
    b.textContent = DATA.scenarios[key].label; b.className = key === scenario ? "on" : "";
    b.onclick = () => { scenario = key; frame = Math.min(frame, DATA.scenarios[key].frames - 1); build(); };
    $("scenarios").appendChild(b);
  }
  $("slider").max = sc.frames - 1;
  $("roads").innerHTML = names.map((n, i) => `<div class="card"><h2>${n}<span id="stat${i}"></span></h2><canvas id="road${i}"></canvas></div>`).join("");
  $("heatmaps").innerHTML = names.map((n, i) => `<div class="card"><h2>${n}: speed over time and distance<span>time &rarr;, km &uarr;</span></h2><canvas id="heat${i}"></canvas></div>`).join("");
  $("race").innerHTML = names.map((n, i) => `<div>${n}</div><div class="track"><div class="fill" id="fill${i}"></div></div><div id="val${i}"></div>`).join("");
  const f = sc.final, parts = names.map(n => `${n}: delay ${f[n].delay?.toLocaleString()} veh-h (of which ramp queues ${f[n].ramp.toLocaleString()})`);
  $("final").textContent = "Final, once every vehicle has left: " + parts.join(" · ");
  heatCache = names.map((n, i) => drawHeat(i, sc.runs[n], sc));
  draw();
}

let heatCache = [];
function drawHeat(i, run, sc) {
  const c = $("heat" + i), [g, w, h] = fitCanvas(c, 150), n = DATA.lanes.length;
  if (w <= 0) return null;  // not laid out yet (hidden or zero-width); redrawn on resize
  const left = 34, top = 6, bottom = 18, W = w - left - 6, H = h - top - bottom;
  const fw = W / sc.frames, ch = H / n;
  for (let t = 0; t < sc.frames; t++) for (let k = 0; k < n; k++) {
    g.fillStyle = color(run.speed[t][k]); g.fillRect(left + t * fw, top + H - (k + 1) * ch, Math.ceil(fw) + 0.5, Math.ceil(ch) + 0.5);
  }
  g.fillStyle = css("--muted"); g.font = "11px system-ui";
  for (let km = 0; km <= n * DATA.cellKm; km += 2) g.fillText(km, 4, top + H - km / DATA.cellKm * ch + 4);
  for (let m = 0; m <= sc.frames; m += 60) g.fillText(m + "m", left + m * fw - 6, h - 4);
  for (const inc of sc.incidents) {
    g.strokeStyle = css("--fg"); g.lineWidth = 1.2;
    g.strokeRect(left + inc.start * fw, top + H - (inc.cell + 1) * ch, (inc.end - inc.start) * fw, ch);
  }
  return {img: g.getImageData(0, 0, c.width, c.height), left, top, H, fw};
}

function drawRoad(i, run) {
  const c = $("road" + i), [g, w, h] = fitCanvas(c, 128), n = DATA.lanes.length;
  const left = 18, W = w - 36, cw = W / n, mid = 44, lw = 9;
  g.clearRect(0, 0, w, h);
  const blocked = new Set(run.blocked[frame]);
  for (let k = 0; k < n; k++) {
    const lanes = DATA.lanes[k], ht = lanes * lw, x = left + k * cw;
    g.fillStyle = color(run.speed[frame][k]); g.fillRect(x, mid - ht / 2, cw - 1, ht);
    if (blocked.has(k)) {
      g.strokeStyle = "#d0021b"; g.lineWidth = 3;
      g.beginPath(); g.moveTo(x + 3, mid - ht / 2 - 4); g.lineTo(x + cw - 4, mid + ht / 2 + 4);
      g.moveTo(x + cw - 4, mid - ht / 2 - 4); g.lineTo(x + 3, mid + ht / 2 + 4); g.stroke();
    }
  }
  if (run.limit) for (let k = 0; k < n; k++) {
    const lim = run.limit[frame][k];
    if (lim >= DATA.freeSpeed) continue;
    const cx = left + (k + 0.5) * cw, cy = mid - DATA.lanes[k] * lw / 2 - 13, rad = Math.min(10, cw / 2 - 1);
    g.beginPath(); g.arc(cx, cy, rad, 0, 2 * Math.PI); g.fillStyle = "#fff"; g.fill();
    g.lineWidth = 2.2; g.strokeStyle = "#d0021b"; g.stroke();
    g.fillStyle = "#111"; g.font = "bold 9px system-ui"; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(lim, cx, cy + 0.5); g.textAlign = "start"; g.textBaseline = "alphabetic";
  }
  g.fillStyle = css("--muted"); g.font = "11px system-ui";
  for (let km = 0; km <= n * DATA.cellKm; km += 2) g.fillText(km + " km", left + km / DATA.cellKm * cw - 8, h - 4);
  for (const off of DATA.offRamps) {
    const x = left + (off.cell + 1) * cw, top = mid - DATA.lanes[off.cell] * lw / 2;
    g.strokeStyle = css("--muted"); g.lineWidth = 2;
    g.beginPath(); g.moveTo(x - cw * 0.6, top); g.lineTo(x, top - 16); g.stroke();
    g.fillText("exit", x - 8, top - 20);
  }
  DATA.onRamps.forEach((ramp, j) => {
    const x = left + ramp.cell * cw, bot = mid + DATA.lanes[ramp.cell] * lw / 2;
    g.strokeStyle = css("--muted"); g.lineWidth = 2;
    g.beginPath(); g.moveTo(x - cw * 0.8, bot + 14); g.lineTo(x + cw * 0.3, bot); g.stroke();
    const q = run.queue[frame][j], full = 34, qh = Math.min(q / ramp.storage, 1.6) * full;
    g.strokeStyle = css("--line"); g.lineWidth = 1; g.strokeRect(x - cw * 1.4, bot + 16, 10, full);
    g.fillStyle = q > ramp.storage ? "#d0021b" : css("--accent");
    g.fillRect(x - cw * 1.4, bot + 16 + full - Math.min(qh, full), 10, Math.min(qh, full));
    g.fillStyle = css("--fg"); g.fillText(`${Math.round(q)} veh`, x - cw * 1.4 + 14, bot + 30);
    const m = run.meter[frame][j];
    g.fillStyle = m < ramp.capacity ? css("--accent") : css("--muted");
    g.fillText(m < ramp.capacity ? `meter ${m}/h` : "open", x - cw * 1.4 + 14, bot + 44);
  });
  const jammed = run.speed[frame].filter(v => v < 50).length * DATA.cellKm;
  const ramps = run.queue[frame].reduce((a, b) => a + b, 0);
  $("stat" + i).textContent = `slow (< 50 km/h): ${jammed.toFixed(1)} km · on ramps: ${Math.round(ramps)} veh · waiting to enter: ${Math.round(run.origin[frame])} veh`;
}

function draw() {
  const sc = DATA.scenarios[scenario], names = Object.keys(sc.runs);
  $("slider").value = frame;
  $("clock").textContent = `${Math.floor(frame / 60)}:${String(frame % 60).padStart(2, "0")}`;
  names.forEach((n, i) => {
    drawRoad(i, sc.runs[n]);
    const hc = heatCache[i];
    if (!hc) return;
    const c = $("heat" + i), g = c.getContext("2d");
    g.setTransform(1, 0, 0, 1, 0, 0); g.putImageData(hc.img, 0, 0);
    const dpr = window.devicePixelRatio || 1; g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.strokeStyle = css("--fg"); g.lineWidth = 1.5;
    const x = hc.left + (frame + 0.5) * hc.fw; g.beginPath(); g.moveTo(x, hc.top); g.lineTo(x, hc.top + hc.H); g.stroke();
  });
  const spent = names.map(n => sc.runs[n].spent[frame]);
  const max = Math.max(...names.map(n => sc.runs[n].spent[sc.frames - 1]));
  names.forEach((n, i) => { $("fill" + i).style.width = (100 * spent[i] / max) + "%"; $("val" + i).textContent = spent[i].toLocaleString() + " veh-h"; });
  if (names.length === 2) {
    const d = spent[0] - spent[1];
    $("gap").textContent = Math.abs(d) < 0.5 ? "level so far" : `${names[d > 0 ? 1 : 0]} ahead by ${Math.abs(d).toFixed(0)} veh-h`;
  }
}

function tick() {
  const sc = DATA.scenarios[scenario];
  if (frame >= sc.frames - 1) { toggle(false); return; }
  frame++; draw();
}
function toggle(on) {
  playing = on ?? !playing;
  $("play").innerHTML = playing ? "&#10074;&#10074; Pause" : "&#9654; Play";
  clearInterval(timer);
  if (playing) {
    if (frame >= DATA.scenarios[scenario].frames - 1) frame = 0;
    timer = setInterval(tick, 160 / Number($("rate").value));
  }
}
$("title").textContent = DATA.title;
$("play").onclick = () => toggle();
$("rate").onchange = () => { if (playing) toggle(true); };
$("slider").oninput = e => { frame = Number(e.target.value); draw(); };
window.addEventListener("resize", build);
build();
</script>
</body>
</html>
"""
