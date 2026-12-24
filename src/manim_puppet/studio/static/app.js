// manim-puppet studio front end (no build step, no dependencies).
"use strict";

const $ = (id) => document.getElementById(id);
let S = null;              // last status from the server
let takes = [];
let selectedTake = null;
let audio = null;          // take audio being played
let drag = null;           // {limb, x, y}
let lastDragSend = 0;
const triggerKeyMap = {};  // key -> [set, option]

// ---------------------------------------------------------------- server
async function cmd(name, args = {}) {
  try {
    const r = await fetch("/api/cmd", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({cmd: name, ...args}),
    });
    const j = await r.json();
    if (!j.ok) toast(j.error || "error", true);
    return j;
  } catch (e) { toast("studio not reachable", true); return {ok: false}; }
}

function toast(text, error = false) {
  const t = $("toast");
  t.textContent = text;
  t.className = "toast show" + (error ? " error" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = "toast"), 2600);
}

// ---------------------------------------------------------------- properties
const ARM = [
  ["face", "Face"], ["eyebrows", "Eyebrows"], ["gaze", "Eye Gaze"], ["blink", "Blink"],
  ["mouth", "Mouth (camera)"], ["lipsync", "Lip Sync"], ["arms", "Arms"], ["dragger", "Dragger"],
  ["triggers", "Triggers"],
];

// [label, path, min, max, step, format]
const PROPS = [
  {title: "Face", toggle: "face.enabled", open: true, items: [
    ["Head Position Strength", "face.head_position", 0, 2, 0.05, "pct"],
    ["Head Tilt Strength", "face.head_tilt", 0, 2, 0.05, "pct"],
    ["Head Turn Strength", "face.head_turn", 0, 2, 0.05, "pct"],
    ["Head Nod Strength", "face.head_nod", 0, 2, 0.05, "pct"],
    ["Head Scale Strength", "face.head_scale", 0, 2, 0.05, "pct"],
    ["Eyebrow Strength", "face.eyebrows", 0, 3, 0.05, "pct"],
    ["Smoothing", "face.smoothing", 0, 1, 0.05, "pct"],
  ]},
  {title: "Eye Gaze", toggle: "gaze.enabled", items: [
    ["Strength", "gaze.strength", 0, 2, 0.05, "pct"],
  ]},
  {title: "Blink", items: [
    ["Blink from camera", "blink.camera", "check"],
    ["Auto blink", "blink.auto", "check"],
  ]},
  {title: "Lip Sync", toggle: "lipsync.enabled", items: [
    ["Silence threshold", "lipsync.gate_db", -70, -20, 1, "db"],
  ]},
  {title: "Head Turner", items: [
    ["Parallax", "turner.parallax", 0, 0.15, 0.005, "num"],
    ["Profile at turn", "turner.view_threshold", 0.2, 1, 0.05, "num"],
  ]},
  {title: "Limits (neck)", items: [
    ["Head side to side", "limits.head_x", 0, 0.3, 0.01, "num"],
    ["Head up / down", "limits.head_y", 0, 0.2, 0.01, "num"],
    ["Head tilt", "limits.head_tilt", 0, 45, 1, "deg"],
  ]},
  {title: "Breathe", toggle: "breathe.enabled", items: [
    ["Breaths per minute", "breathe.rate", 4, 30, 1, "num"],
    ["Max scale", "breathe.depth", 0, 0.06, 0.002, "scale"],
  ]},
  {title: "Body", items: [
    ["Follow head", "body.follow", 0, 1, 0.05, "pct"],
    ["Follow tilt", "body.follow_tilt", 0, 1, 0.05, "pct"],
    ["Follow turn", "body.follow_turn", 0, 1, 0.05, "pct"],
    ["Lag (seconds)", "body.lag", 0, 0.5, 0.01, "num"],
    ["Shoulder lift", "body.shoulder_lift", 0, 0.15, 0.005, "num"],
    ["Neck stretch", "body.neck_stretch", 0, 0.15, 0.005, "num"],
  ]},
  {title: "Arms (body tracking)", toggle: "arms.enabled", items: [
    ["Strength", "arms.strength", 0, 1.5, 0.05, "pct"],
    ["Smoothing", "arms.smoothing", 0, 1, 0.05, "pct"],
  ]},
  {title: "Dragger", items: [
    ["Hold in place after drag", "dragger.hold", "check"],
  ]},
];

const fmt = {
  pct: (v) => Math.round(v * 100) + "%",
  db: (v) => Math.round(v) + " dB",
  deg: (v) => Math.round(v) + "°",
  scale: (v) => (100 + v * 100).toFixed(1) + "%",
  num: (v) => (+v).toFixed(v < 1 ? 3 : 0).replace(/\.?0+$/, "") || "0",
};

function getSetting(path) {
  return path.split(".").reduce((o, k) => (o ? o[k] : undefined), S && S.settings);
}

const sendSetting = (() => {
  const timers = {};
  return (path, value) => {
    clearTimeout(timers[path]);
    timers[path] = setTimeout(() => cmd("setting", {path, value}), 60);
  };
})();

function buildProps() {
  const root = $("props");
  root.innerHTML = "";
  for (const g of PROPS) {
    const d = document.createElement("details");
    if (g.open) d.open = true;
    const sum = document.createElement("summary");
    sum.textContent = g.title;
    if (g.toggle) {
      const sw = document.createElement("input");
      sw.type = "checkbox"; sw.className = "sw"; sw.dataset.setting = g.toggle; sw.title = "On / off";
      sw.addEventListener("click", (e) => e.stopPropagation());
      sum.appendChild(sw);
    }
    d.appendChild(sum);
    for (const [label, path, min, max, step, kind] of g.items) {
      const row = document.createElement("div");
      if (min === "check") {
        row.className = "prop check";
        row.innerHTML = `<label>${label}</label><input type="checkbox" data-setting="${path}">`;
      } else {
        row.className = "prop";
        row.innerHTML = `<label>${label}</label><input type="range" min="${min}" max="${max}" step="${step}" data-setting="${path}" data-fmt="${kind}"><span class="val"></span>`;
      }
      d.appendChild(row);
    }
    root.appendChild(d);
  }
  const arm = $("armChips");
  arm.innerHTML = "";
  for (const [k, label] of ARM) {
    const c = document.createElement("span");
    c.className = "chip"; c.textContent = label; c.dataset.arm = k;
    c.title = "Record " + label + " into takes";
    c.onclick = () => cmd("setting", {path: "arm." + k, value: !getSetting("arm." + k)});
    arm.appendChild(c);
  }
  document.querySelectorAll("[data-setting]").forEach((el) => {
    const path = el.dataset.setting;
    const ev = el.type === "range" ? "input" : "change";
    el.addEventListener(ev, () => {
      const v = el.type === "checkbox" ? el.checked : (el.tagName === "SELECT" ? +el.value : +el.value);
      if (el.type === "range") el.nextElementSibling.textContent = fmt[el.dataset.fmt](v);
      sendSetting(path, v);
    });
  });
}

function syncProps() {
  document.querySelectorAll("[data-setting]").forEach((el) => {
    if (el === document.activeElement && el.type === "range") return;
    const v = getSetting(el.dataset.setting);
    if (v === undefined) return;
    if (el.type === "checkbox") el.checked = !!v;
    else el.value = v;
    if (el.type === "range") el.nextElementSibling.textContent = fmt[el.dataset.fmt](+v);
  });
  document.querySelectorAll("[data-arm]").forEach((c) =>
    c.classList.toggle("on", !!getSetting("arm." + c.dataset.arm)));
}

// ---------------------------------------------------------------- triggers
let triggersBuilt = "";
function buildTriggers() {
  const p = S.puppet || {};
  const sig = JSON.stringify(p.swap_sets || {});
  if (sig === triggersBuilt) return;
  triggersBuilt = sig;
  const root = $("triggers");
  root.innerHTML = "";
  const keys = S.trigger_keys || "";
  let i = 0;
  const sets = Object.entries(p.swap_sets || {});
  if (!sets.length) root.innerHTML = '<div class="muted small">This puppet has no swap sets.</div>';
  for (const [set, options] of sets) {
    const box = document.createElement("div");
    box.className = "set";
    box.innerHTML = `<div class="set-name">${(p.swap_names || {})[set] || set}</div>`;
    const opts = document.createElement("div");
    opts.className = "opts";
    options.forEach((name, idx) => {
      const key = keys[i++] || "";
      if (key) triggerKeyMap[key] = [set, idx];
      const b = document.createElement("button");
      b.dataset.set = set; b.dataset.opt = idx;
      b.innerHTML = (key ? `<kbd>${key.toUpperCase()}</kbd>` : "") + escapeHtml(name);
      b.onclick = () => cmd("trigger", {set, option: idx});
      opts.appendChild(b);
    });
    box.appendChild(opts);
    root.appendChild(box);
  }
}

function syncTriggers() {
  document.querySelectorAll("#triggers button").forEach((b) =>
    b.classList.toggle("on", S.triggers[b.dataset.set] === +b.dataset.opt));
}

const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

// ---------------------------------------------------------------- takes
function fillLayerSelect() {
  const sel = $("layerSel");
  const want = (S && S.layer_base) || "";
  sel.innerHTML = '<option value="">New take</option>' +
    takes.slice().reverse().map((t) => `<option value="${t.id}">${escapeHtml(t.name)}</option>`).join("");
  sel.value = want;
}

async function loadTakes() {
  takes = await (await fetch("/api/takes")).json();
  fillLayerSelect();
  const list = $("takeList");
  list.innerHTML = "";
  if (!takes.length) {
    list.innerHTML = '<div class="empty">No takes yet. Press <b>Record</b> (or R) and perform.</div>';
    return;
  }
  for (const t of takes.slice().reverse()) {
    const row = document.createElement("div");
    row.className = "take" + (t.id === selectedTake ? " selected" : "");
    row.dataset.id = t.id;
    row.innerHTML = `
      <button class="play" title="Play">▶</button>
      <div><span class="name" contenteditable="true" spellcheck="false">${escapeHtml(t.name)}</span>
        <div class="meta">${escapeHtml(t.recorded)}${t.audio ? " · audio" : ""}</div></div>
      <div class="meta">${t.duration.toFixed(1)} s${t.layered_over ? `<br>over ${escapeHtml(t.layered_over)}` : ""}</div>
      <div class="kinds">${t.kinds.map((k) => `<span>${k}</span>`).join("")}</div>
      <div><button class="edit" title="Edit: trim, cut, hand-tune">✎</button> <button class="code" title="Manim code">{ }</button> <button class="del" title="Delete (Ctrl+Z to undo)">✕</button></div>`;
    row.onclick = () => { selectedTake = t.id; document.querySelectorAll(".take").forEach((r) => r.classList.toggle("selected", r === row)); };
    row.querySelector(".play").onclick = (e) => { e.stopPropagation(); playTake(t); };
    row.querySelector(".del").onclick = async (e) => {
      e.stopPropagation();
      await cmd("delete_take", {take: t.id});   // undoable: Ctrl+Z brings it back
      loadTakes();
    };
    row.querySelector(".edit").onclick = (e) => { e.stopPropagation(); openEditor(t.id); };
    row.querySelector(".code").onclick = async (e) => {
      e.stopPropagation();
      $("codeText").textContent = await (await fetch(`/api/takes/${t.id}/code`)).text();
      $("codeDlg").showModal();
    };
    const name = row.querySelector(".name");
    name.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); name.blur(); } e.stopPropagation(); });
    name.addEventListener("blur", () => { if (name.textContent.trim() !== t.name) cmd("rename_take", {take: t.id, name: name.textContent}).then(loadTakes); });
    list.appendChild(row);
  }
}

async function playTake(t) {
  selectedTake = t.id;
  stopAudio();
  const r = await cmd("play", {take: t.id});
  if (r.ok && t.audio) {
    audio = new Audio(`/takes/${t.id}.wav`);
    audio.play().catch(() => toast("click the page to allow audio"));
  }
}

function stopAudio() { if (audio) { audio.pause(); audio = null; } }

async function stopAll() { stopAudio(); await cmd("stop"); }

// ---------------------------------------------------------------- take editor
const GROUPS = [
  ["Face", (k) => /^head_/.test(k)], ["Eyebrows", (k) => /^brow_/.test(k)], ["Eyes", (k) => /^(gaze|blink)_/.test(k)],
  ["Mouth", (k) => /^(mouth_open|smile)$/.test(k)], ["Arms", (k) => k.startsWith("arm.")],
  ["Dragged limbs", (k) => k.startsWith("limb.")], ["Triggers", (k) => k.startsWith("swap.")], ["Other", () => true],
];
const COLORS = ["#4fa3ff", "#f0b429", "#39c27a", "#ff6b9a", "#b38cff", "#5fd4d4", "#ff8f40", "#d4e157"];
const ED = {id: null, data: null, ticked: new Set(), focus: null, sel: null, draw: false, drag: null, version: null};

async function openEditor(id) {
  ED.id = id; ED.sel = null; ED.draw = false;
  $("edDraw").classList.remove("on");
  await loadEditor(true);
  $("takeList").hidden = true; $("editor").hidden = false;
  document.querySelector("main").classList.add("editing");
  await cmd("seek", {take: id, t: 0});
  requestAnimationFrame(drawEditor);
}

function closeEditor() {
  ED.id = null;
  $("editor").hidden = true; $("takeList").hidden = false;
  document.querySelector("main").classList.remove("editing");
  stopAll();
}

async function loadEditor(first = false) {
  const r = await fetch(`/api/takes/${ED.id}/data`);
  if (!r.ok) { closeEditor(); return; }
  ED.data = await r.json();
  const names = Object.keys(ED.data.channels);
  if (first) {
    ED.ticked = new Set(names.filter((k) => /^head_(turn|tilt|x|y)$/.test(k) || /^arm\..*\.(x|y)$/.test(k)));
    if (!ED.ticked.size) ED.ticked = new Set(names.slice(0, 3));
    ED.focus = [...ED.ticked][0] || names[0] || null;
  }
  ED.ticked = new Set([...ED.ticked].filter((k) => k in ED.data.channels));
  if (!(ED.focus in ED.data.channels)) ED.focus = [...ED.ticked][0] || names[0] || null;
  $("edName").textContent = ED.data.name;
  buildChannelList();
  drawEditor();
}

function buildChannelList() {
  const root = $("edChannels");
  root.innerHTML = "";
  const left = new Set(Object.keys(ED.data.channels));
  let ci = 0;
  for (const [title, test] of GROUPS) {
    const keys = [...left].filter(test).sort();
    if (!keys.length) continue;
    keys.forEach((k) => left.delete(k));
    const g = document.createElement("div");
    g.className = "grp"; g.textContent = title;
    root.appendChild(g);
    for (const k of keys) {
      const color = COLORS[ci++ % COLORS.length];
      ED.color = ED.color || {}; ED.color[k] = color;
      const lab = document.createElement("label");
      lab.className = k === ED.focus ? "focus" : "";
      lab.title = "Tick to show and edit; click the name to highlight (Draw uses it)";
      lab.innerHTML = `<input type="checkbox" ${ED.ticked.has(k) ? "checked" : ""}><span class="sw" style="background:${color}"></span><span>${escapeHtml(k)}</span>`;
      lab.querySelector("input").onchange = (e) => { e.target.checked ? ED.ticked.add(k) : ED.ticked.delete(k); drawEditor(); };
      lab.querySelector("span:last-child").onclick = (e) => { e.preventDefault(); ED.focus = k; ED.ticked.add(k); buildChannelList(); drawEditor(); };
      root.appendChild(lab);
    }
  }
}

const edCanvas = $("edCanvas");
const STRIP = 30;   // waveform + lip sync strip at the top

function edGeom() {
  const r = edCanvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (edCanvas.width !== Math.round(r.width * dpr) || edCanvas.height !== Math.round(r.height * dpr)) {
    edCanvas.width = Math.round(r.width * dpr); edCanvas.height = Math.round(r.height * dpr);
  }
  const dur = Math.max((ED.data && ED.data.duration) || 1, 0.01);
  return {w: r.width, h: r.height, dpr, dur, x: (t) => 8 + (t / dur) * (r.width - 16), t: (x) => Math.min(dur, Math.max(0, (x - 8) / (r.width - 16) * dur))};
}

function chanRange(k) {
  const v = ED.data.channels[k];
  let lo = Math.min(...v, ED.data.rest[k]), hi = Math.max(...v, ED.data.rest[k]);
  if (hi - lo < 0.2) { const m = (hi + lo) / 2; lo = m - 0.1; hi = m + 0.1; }
  const pad = (hi - lo) * 0.12;
  return [lo - pad, hi + pad];
}

function edY(k, v, g) {
  const [lo, hi] = ED.range && ED.range[k] || chanRange(k);
  return STRIP + 6 + (1 - (v - lo) / (hi - lo)) * (g.h - STRIP - 12);
}
function edV(k, y, g) {
  const [lo, hi] = ED.range[k];
  return lo + (1 - (y - STRIP - 6) / (g.h - STRIP - 12)) * (hi - lo);
}

function drawEditor() {
  if (!ED.id || !ED.data) return;
  const g = edGeom();
  const c = edCanvas.getContext("2d");
  c.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
  c.clearRect(0, 0, g.w, g.h);
  const d = ED.data;
  // seconds grid
  c.strokeStyle = "#2a2d31"; c.fillStyle = "#6b7178"; c.font = "10px sans-serif"; c.lineWidth = 1;
  const step = d.duration > 20 ? 5 : d.duration > 8 ? 2 : 1;
  for (let t = 0; t <= d.duration + 1e-6; t += step) {
    c.beginPath(); c.moveTo(g.x(t), STRIP); c.lineTo(g.x(t), g.h); c.stroke();
    c.fillText(t + "s", g.x(t) + 2, g.h - 3);
  }
  // waveform and lip sync
  if (d.waveform.length) {
    c.fillStyle = "#3b4a5c";
    const mid = STRIP / 2;
    for (let i = 0; i < d.waveform.length; i++) {
      const x = g.x(i / d.waveform_rate), a = d.waveform[i] * (STRIP / 2 - 2);
      c.fillRect(x, mid - a, Math.max(1, (g.w - 16) / d.duration / d.waveform_rate), 2 * a);
    }
  }
  c.fillStyle = "#c9d1d9"; c.font = "10px sans-serif";
  d.visemes.forEach(([t, v], i) => {
    const next = i + 1 < d.visemes.length ? d.visemes[i + 1][0] : d.duration;
    if (v !== "Neutral" && g.x(next) - g.x(t) > 14) c.fillText(v, g.x(t) + 2, STRIP - 4);
  });
  c.strokeStyle = "#3a3f45"; c.beginPath(); c.moveTo(0, STRIP + 0.5); c.lineTo(g.w, STRIP + 0.5); c.stroke();
  // selection
  if (ED.sel) {
    const [a, b] = ED.sel;
    c.fillStyle = "rgba(79,163,255,.14)";
    c.fillRect(g.x(a), STRIP, g.x(b) - g.x(a), g.h - STRIP);
  }
  // curves
  ED.range = {};
  for (const k of ED.ticked) ED.range[k] = chanRange(k);
  const order = [...ED.ticked].sort((a, b) => (a === ED.focus) - (b === ED.focus));
  for (const k of order) {
    const v = d.channels[k];
    c.strokeStyle = ED.color[k]; c.lineWidth = k === ED.focus ? 2.2 : 1.2;
    c.globalAlpha = k === ED.focus ? 1 : 0.75;
    c.beginPath();
    v.forEach((y, i) => { const X = g.x(d.times[i]), Y = edY(k, y, g); i ? c.lineTo(X, Y) : c.moveTo(X, Y); });
    c.stroke();
    if (k === ED.focus) {   // rest line
      c.setLineDash([3, 4]); c.globalAlpha = 0.5; c.beginPath();
      const Y = edY(k, d.rest[k], g); c.moveTo(8, Y); c.lineTo(g.w - 8, Y); c.stroke(); c.setLineDash([]);
    }
    c.globalAlpha = 1;
  }
  // the curve being drawn
  if (ED.drag && ED.drag.mode === "draw" && ED.drag.points.length > 1) {
    c.strokeStyle = "#fff"; c.lineWidth = 2; c.beginPath();
    ED.drag.points.forEach(([t, v], i) => { const X = g.x(t), Y = edY(ED.focus, v, g); i ? c.lineTo(X, Y) : c.moveTo(X, Y); });
    c.stroke();
  }
  // playhead
  const pos = S && S.playing && S.playing.name === ED.id ? S.playing.position : 0;
  c.strokeStyle = "#ff3b3b"; c.lineWidth = 1.5;
  c.beginPath(); c.moveTo(g.x(pos), 0); c.lineTo(g.x(pos), g.h); c.stroke();
  $("edTime").textContent = `${pos.toFixed(2)} / ${d.duration.toFixed(2)} s`;
  $("edSel").textContent = ED.sel ? `Selected ${ED.sel[0].toFixed(2)}–${ED.sel[1].toFixed(2)} s (${(ED.sel[1] - ED.sel[0]).toFixed(2)} s)` : "Whole take · drag on the timeline to select";
  $("edPlay").textContent = S && S.state === "playing" && S.playing && !S.playing.paused ? "❚❚" : "▶";
}

edCanvas.addEventListener("pointerdown", (ev) => {
  if (!ED.data) return;
  const g = edGeom(), r = edCanvas.getBoundingClientRect();
  const x = ev.clientX - r.left, y = ev.clientY - r.top;
  edCanvas.setPointerCapture(ev.pointerId);
  if (ED.draw) {
    if (!ED.focus) { toast("Click a channel name to draw it", true); return; }
    ED.range = ED.range || {}; ED.range[ED.focus] = ED.range[ED.focus] || chanRange(ED.focus);
    ED.drag = {mode: "draw", points: [[g.t(x), edV(ED.focus, y, g)]]};
  } else {
    ED.drag = {mode: "select", x0: x, t0: g.t(x)};
  }
});
edCanvas.addEventListener("pointermove", (ev) => {
  if (!ED.drag) return;
  const g = edGeom(), r = edCanvas.getBoundingClientRect();
  const x = ev.clientX - r.left, y = ev.clientY - r.top;
  if (ED.drag.mode === "draw") {
    const t = g.t(x), pts = ED.drag.points;
    if (t > pts[pts.length - 1][0] + 1e-3) pts.push([t, edV(ED.focus, y, g)]);   // left to right
  } else if (Math.abs(x - ED.drag.x0) > 3) {
    const t = g.t(x);
    ED.sel = [Math.min(t, ED.drag.t0), Math.max(t, ED.drag.t0)];
  }
  drawEditor();
});
edCanvas.addEventListener("pointerup", async (ev) => {
  const d = ED.drag; ED.drag = null;
  if (!d) return;
  if (d.mode === "draw") {
    if (d.points.length > 1) await edit([{op: "draw", channels: [ED.focus], points: d.points}]);
    drawEditor();
    return;
  }
  const r = edCanvas.getBoundingClientRect();
  if (Math.abs(ev.clientX - r.left - d.x0) <= 3) {   // a click: scrub there
    ED.sel = null;
    await cmd("seek", {take: ED.id, t: d.t0});
  }
  drawEditor();
});

async function edit(ops) {
  const save_as = $("edCopy").checked ? "" : undefined;
  const r = await cmd("edit_take", {take: ED.id, ops, ...(save_as !== undefined ? {save_as} : {})});
  if (!r.ok) return;
  if (r.take && r.take !== ED.id) { toast("Saved as a new take"); ED.id = r.take; }
  if (ops.some((o) => o.op === "trim" || o.op === "cut")) ED.sel = null;
  await loadEditor();
  loadTakes();
}

function edChannels() {
  if (!ED.ticked.size) { toast("Tick the channels to change", true); return null; }
  return [...ED.ticked];
}

document.querySelectorAll("[data-ed]").forEach((b) => b.onclick = () => {
  const kind = b.dataset.ed, range = ED.sel ? {start: ED.sel[0], end: ED.sel[1]} : {};
  if (kind === "trim" || kind === "cut") {
    if (!ED.sel) { toast("Drag on the timeline to select a part first", true); return; }
    return edit([{op: kind, ...range}]);
  }
  const channels = edChannels();
  if (!channels) return;
  if (kind === "delete") return edit([{op: "delete", channels}]);
  const extra = kind === "scale" ? {factor: +$("edFactor").value} : kind === "smooth" ? {seconds: +$("edSmooth").value}
    : kind === "offset" ? {amount: +$("edOffset").value} : {};
  edit([{op: kind, channels, ...range, ...extra}]);
});
$("edDraw").onclick = () => { ED.draw = !ED.draw; $("edDraw").classList.toggle("on", ED.draw); edCanvas.style.cursor = ED.draw ? "cell" : "crosshair"; };
$("edBack").onclick = closeEditor;
$("edPlay").onclick = () => edTogglePlay();
async function edTogglePlay() {
  if (S && S.state === "playing" && S.playing && !S.playing.paused) await cmd("pause");
  else {
    const pos = S && S.playing && S.playing.name === ED.id ? S.playing.position : 0;
    await cmd("seek", {take: ED.id, t: pos >= ED.data.duration - 0.02 ? 0 : pos, paused: false});
  }
}
window.addEventListener("resize", drawEditor);

// ---------------------------------------------------------------- rigging editor
const RIG = {data: null, version: null, layer: null, handle: null, limb: null,
             mode: null /* null | "add" | "chain" */, chain: [], segments: [], drag: null};
const DANGLE_PROPS = [
  ["Gravity", "gravity", 0, 15, 0.1], ["Stiffness", "stiffness", 2, 150, 1], ["Damping", "damping", 0, 10, 0.1],
  ["Wind", "wind", -5, 5, 0.1], ["Gusts", "gusts", 0, 1, 0.05], ["Root stiffness", "root_stiffness", 1, 6, 0.1],
  ["Max bend (°)", "max_bend", 10, 150, 1],
];

async function loadRig() {
  const r = await fetch("/api/rig");
  RIG.data = await r.json();
  RIG.version = RIG.data.version;
  if (RIG.limb && !(RIG.limb in RIG.data.limbs)) RIG.limb = null;
  if (RIG.handle && !(RIG.handle in RIG.data.handles)) RIG.handle = null;
  buildRigPanel();
  drawOverlay();
  checkRig();
}

function rigHelp(text) { $("rigHelp").textContent = text; }

// "manim-puppet check" on the saved puppet, shown under the layers
function checkHtml(d) {
  const n = lv => d.issues.filter(i => i.level === lv).length;
  const rows = d.issues.map(i => `<div class="is ${i.level}"><span class="lv">${i.level}</span>`
    + (i.where ? `<b>${escapeHtml(i.where)}</b>: ` : "") + escapeHtml(i.message)
    + (i.hint ? `<div class="hint">${escapeHtml(i.hint)}</div>` : "") + "</div>").join("");
  return d.issues.length
    ? `<div>${n("error")} errors, ${n("warning")} warnings, ${n("note")} notes</div>${rows}`
    : `<div class="okmsg">The rig looks complete.</div>`;
}

async function checkRig() {
  const box = $("rigCheck");
  box.innerHTML = "<i>checking…</i>";
  try {
    box.innerHTML = checkHtml(await (await fetch("/api/check")).json());
  } catch (e) {
    box.innerHTML = `<div class="is error"><span class="lv">error</span>could not check: ${escapeHtml(String(e))}</div>`;
  }
}

function setRigMode(mode) {
  RIG.mode = mode; RIG.chain = []; RIG.segments = [];
  $("rigCancel").hidden = !mode;
  $("rigChain").hidden = mode !== "chain";
  rigHelp(mode === "add" ? `Click in the scene where the new handle goes (in layer “${RIG.layer}”).`
    : mode === "chain" ? "Click handles in order, root first and the end (hand, tip) last. Click layers below to use them as rigid segments, or leave none to bend the layer as a mesh."
    : "Drag a handle to move it. Click a layer below to outline it.");
  renderChain();
  drawOverlay();
}

function renderChain() {
  const box = $("rigChain");
  if (RIG.mode !== "chain") return;
  box.innerHTML = `<div><b>Handles:</b> ${RIG.chain.map(escapeHtml).join(" → ") || "<i>none yet</i>"}</div>
    <div><b>Segments:</b> ${RIG.segments.map(escapeHtml).join(", ") || "<i>none (bend as a mesh)</i>"}</div>
    <div class="row"><input type="text" id="limbName" placeholder="limb name, e.g. tail" style="width:140px">
    <button id="limbCreate">Create limb</button></div>`;
  $("limbCreate").onclick = async () => {
    const name = $("limbName").value.trim();
    if (!name) { toast("Name the limb", true); return; }
    const r = await cmd("rig_set_limb", {name, joints: RIG.chain, segments: RIG.segments});
    if (r.ok) { RIG.limb = name.toLowerCase().replace(/[^a-z0-9_]+/g, "_"); setRigMode(null); }
  };
}

function buildRigPanel() {
  const d = RIG.data;
  if (!d) return;
  const limbs = $("rigLimbs");
  limbs.innerHTML = "";
  for (const [name, lb] of Object.entries(d.limbs)) {
    const row = document.createElement("div");
    row.className = "lr" + (name === RIG.limb ? " sel" : "");
    const tags = [lb.standard ? "standard" : lb.custom ? "puppet.toml" : "", lb.mesh ? "mesh" : `${lb.segments.length} seg`]
      .filter(Boolean).map((t) => `<span class="tag">${t}</span>`).join("");
    row.innerHTML = `<span>${escapeHtml(name)}</span>${tags}${lb.dangle ? '<span class="tag dangle">dangle</span>' : ""}` +
      (lb.custom ? '<button class="x ghost" title="Remove this limb">✕</button>' : "");
    row.onclick = () => { RIG.limb = name === RIG.limb ? null : name; buildRigPanel(); drawOverlay(); };
    const x = row.querySelector(".x");
    if (x) x.onclick = (e) => { e.stopPropagation(); cmd("rig_remove_limb", {name}); };
    limbs.appendChild(row);
  }
  // dangle settings of the selected limb
  const dg = $("rigDangle");
  dg.hidden = !RIG.limb;
  if (RIG.limb) {
    const cur = d.limbs[RIG.limb].dangle;
    dg.innerHTML = `<label class="small check"><input type="checkbox" id="dgOn" ${cur ? "checked" : ""}> <b>${escapeHtml(RIG.limb)}</b> dangles (physics)</label>`;
    if (cur) {
      for (const [label, key, min, max, step] of DANGLE_PROPS) {
        const row = document.createElement("div");
        row.className = "prop";
        row.innerHTML = `<label>${label}</label><input type="range" min="${min}" max="${max}" step="${step}" value="${cur[key]}"><span class="val">${(+cur[key]).toFixed(step < 1 ? 2 : 0)}</span>`;
        const inp = row.querySelector("input");
        inp.oninput = () => (row.querySelector(".val").textContent = (+inp.value).toFixed(step < 1 ? 2 : 0));
        inp.onchange = () => {
          const settings = {...d.limbs[RIG.limb].dangle, [key]: +inp.value};
          delete settings.enabled;
          cmd("rig_set_dangle", {limb: RIG.limb, settings});
        };
        dg.appendChild(row);
      }
    }
    $("dgOn").onchange = (e) => cmd("rig_set_dangle", {limb: RIG.limb, settings: e.target.checked ? {} : null});
  }
  // layers
  const layers = $("rigLayers");
  layers.innerHTML = "";
  for (const l of d.layers) {
    const row = document.createElement("div");
    row.className = "ly" + (l.name === RIG.layer ? " sel" : "");
    row.style.paddingLeft = 4 + l.depth * 12 + "px";
    row.innerHTML = `<span class="g">${l.group ? "▸" : "·"}</span><span>${escapeHtml(l.name)}</span>`;
    row.onclick = () => {
      if (RIG.mode === "chain") { RIG.segments.push(l.name); renderChain(); return; }
      RIG.layer = l.name === RIG.layer ? null : l.name; buildRigPanel(); drawOverlay();
    };
    layers.appendChild(row);
  }
  $("rigResetHandle").hidden = !(RIG.handle && d.handles[RIG.handle] && (d.handles[RIG.handle].moved || d.handles[RIG.handle].added));
}

function drawRig(r) {
  const d = RIG.data;
  if (!d) return;
  const P = (p) => [r.x + p[0] * r.s, r.y + p[1] * r.s];
  if (RIG.layer) {
    const l = d.layers.find((l) => l.name === RIG.layer);
    if (l && l.box) {
      const [a, b] = [P([l.box[0], l.box[1]]), P([l.box[2], l.box[3]])];
      ctx.setLineDash([5, 4]); ctx.strokeStyle = "#f0b429"; ctx.lineWidth = 1.5;
      ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); ctx.setLineDash([]);
    }
  }
  for (const [name, lb] of Object.entries(d.limbs)) {
    ctx.strokeStyle = name === RIG.limb ? "#fff" : lb.dangle ? "rgba(240,180,41,.9)" : "rgba(79,163,255,.8)";
    ctx.lineWidth = name === RIG.limb ? 3 : 2;
    ctx.beginPath();
    lb.joints.forEach((j, i) => { const [x, y] = P(j); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  }
  ctx.font = "11px sans-serif";
  for (const [name, h] of Object.entries(d.handles)) {
    const at = RIG.drag && RIG.drag.name === name ? RIG.drag.at : h.at;
    const [x, y] = P(at);
    const inChain = RIG.chain.indexOf(name);
    ctx.beginPath(); ctx.arc(x, y, name === RIG.handle ? 7 : 5, 0, Math.PI * 2);
    ctx.fillStyle = h.added ? "#39c27a" : h.moved ? "#f0b429" : "#4fa3ff";
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.fill(); ctx.stroke();
    if (inChain >= 0) { ctx.fillStyle = "#fff"; ctx.fillText(String(inChain + 1), x + 7, y - 7); }
    if (name === RIG.handle || (RIG.hover === name)) {
      ctx.fillStyle = "#000a"; const w = ctx.measureText(name).width + 8;
      ctx.fillRect(x + 8, y + 4, w, 16); ctx.fillStyle = "#fff"; ctx.fillText(name, x + 12, y + 16);
    }
  }
}

function hitHandle(ev) {
  const r = imgRect(), st = $("stage").getBoundingClientRect();
  const mx = ev.clientX - st.left, my = ev.clientY - st.top;
  let best = null, bestD = 12;
  for (const [name, h] of Object.entries((RIG.data && RIG.data.handles) || {})) {
    const dd = Math.hypot(r.x + h.at[0] * r.s - mx, r.y + h.at[1] * r.s - my);
    if (dd < bestD) { best = name; bestD = dd; }
  }
  return {name: best, at: [(mx - r.x) / r.s, (my - r.y) / r.s]};
}

function rigPointerDown(ev) {
  const h = hitHandle(ev);
  if (RIG.mode === "add") {
    const name = prompt(`Name of the new handle in “${RIG.layer}”:`);
    if (name) cmd("rig_add_handle", {name, layer: RIG.layer, x: h.at[0], y: h.at[1]}).then((r) => r.ok && setRigMode(null));
    return;
  }
  if (!h.name) { RIG.handle = null; buildRigPanel(); drawOverlay(); return; }
  if (RIG.mode === "chain") {
    if (!RIG.chain.includes(h.name)) RIG.chain.push(h.name);
    renderChain(); drawOverlay();
    return;
  }
  RIG.handle = h.name;
  overlay.setPointerCapture(ev.pointerId);
  RIG.drag = {name: h.name, at: RIG.data.handles[h.name].at.slice(), start: h.at, moved: false};
  buildRigPanel(); drawOverlay();
}
function rigPointerMove(ev) {
  const h = hitHandle(ev);
  if (!RIG.drag) {
    if (RIG.hover !== h.name) { RIG.hover = h.name; drawOverlay(); }
    overlay.style.cursor = RIG.mode === "add" ? "crosshair" : h.name ? "grab" : "default";
    return;
  }
  const d = RIG.drag, base = RIG.data.handles[d.name].at;
  d.at = [base[0] + h.at[0] - d.start[0], base[1] + h.at[1] - d.start[1]];
  d.moved = d.moved || Math.hypot(h.at[0] - d.start[0], h.at[1] - d.start[1]) > 0.004;
  drawOverlay();
}
function rigPointerUp() {
  const d = RIG.drag; RIG.drag = null;
  if (d && d.moved) cmd("rig_move_handle", {name: d.name, x: d.at[0], y: d.at[1]});
  drawOverlay();
}

$("rigBtn").onclick = () => cmd("rig_mode", {on: !(S && S.rig_mode)});
$("rigAddHandle").onclick = () => {
  if (!RIG.layer) { toast("Pick the layer the handle belongs to (Layers, below)", true); return; }
  setRigMode("add");
};
$("rigNewLimb").onclick = () => setRigMode("chain");
$("rigCancel").onclick = () => setRigMode(null);
$("rigCheckBtn").onclick = () => checkRig();
$("rigResetHandle").onclick = () => cmd("rig_reset_handle", {name: RIG.handle});

// ---------------------------------------------------------------- dragger
const overlay = $("overlay");
const ctx = overlay.getContext("2d");

function imgRect() {
  // where the square puppet image is drawn inside the stage
  const img = $("puppetImg").getBoundingClientRect();
  const st = $("stage").getBoundingClientRect();
  const side = Math.min(img.width, img.height);
  return {x: img.left - st.left + (img.width - side) / 2, y: img.top - st.top + (img.height - side) / 2, s: side};
}

function drawOverlay() {
  const st = $("stage").getBoundingClientRect();
  if (overlay.width !== Math.round(st.width) || overlay.height !== Math.round(st.height)) {
    overlay.width = Math.round(st.width); overlay.height = Math.round(st.height);
  }
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (S && S.rig_mode) { drawRig(imgRect()); return; }
  if (!S || S.state === "playing") return;
  const r = imgRect();
  for (const [limb, h] of Object.entries(S.handles || {})) {
    const active = drag && drag.limb === limb;
    const held = (S.drags || []).includes(limb);
    const p = active ? [drag.x, drag.y] : h.end;
    const x = r.x + p[0] * r.s, y = r.y + p[1] * r.s;
    ctx.beginPath();
    ctx.arc(x, y, active ? 11 : 8, 0, Math.PI * 2);
    ctx.fillStyle = active || held ? "rgba(255,190,40,.85)" : "rgba(79,163,255,.35)";
    ctx.strokeStyle = active || held ? "#fff" : "rgba(255,255,255,.7)";
    ctx.lineWidth = 1.5;
    ctx.fill(); ctx.stroke();
  }
}

function hitLimb(ev) {
  const r = imgRect();
  const st = $("stage").getBoundingClientRect();
  const mx = ev.clientX - st.left, my = ev.clientY - st.top;
  let best = null, bestD = 34;
  for (const [limb, h] of Object.entries((S && S.handles) || {})) {
    const d = Math.hypot(r.x + h.end[0] * r.s - mx, r.y + h.end[1] * r.s - my);
    if (d < bestD) { best = limb; bestD = d; }
  }
  return {limb: best, x: (mx - r.x) / r.s, y: (my - r.y) / r.s};
}

overlay.addEventListener("pointermove", (ev) => {
  if (S && S.rig_mode) return rigPointerMove(ev);
  if (!drag) { overlay.style.cursor = hitLimb(ev).limb ? "grab" : "default"; return; }
  const h = hitLimb(ev);
  drag.x = h.x; drag.y = h.y;
  const now = performance.now();
  if (now - lastDragSend > 25) { lastDragSend = now; cmd("drag", {limb: drag.limb, x: drag.x, y: drag.y}); }
  drawOverlay();
});
overlay.addEventListener("pointerdown", (ev) => {
  if (S && S.rig_mode) return rigPointerDown(ev);
  if (!S || S.state === "playing") return;
  const h = hitLimb(ev);
  if (!h.limb) return;
  overlay.setPointerCapture(ev.pointerId);
  overlay.style.cursor = "grabbing";
  drag = h;
  cmd("drag", {limb: h.limb, x: h.x, y: h.y, phase: "start"});
});
const endDrag = () => {
  if (!drag) return;
  cmd("drag", {limb: drag.limb, x: drag.x, y: drag.y}).then(() => cmd("drag", {limb: drag.limb, phase: "end"}).then(() => (drag = null)));
};
overlay.addEventListener("pointerup", (ev) => (S && S.rig_mode ? rigPointerUp(ev) : endDrag()));
overlay.addEventListener("pointercancel", endDrag);
overlay.addEventListener("dblclick", (ev) => {
  const h = hitLimb(ev);
  if (h.limb) cmd("drag", {limb: h.limb, phase: "release"});
});

// ---------------------------------------------------------------- status
let lastTake = null;
let takesVersion = null;
let layerAudio = null;   // the base take's sound while recording over it
function render() {
  if (!S) return;
  $("puppetName").textContent = (S.puppet && S.puppet.name) || "";
  const st = $("status");
  st.className = "status " + S.state;
  const txt = {live: "Live", countdown: "Get ready…", recording: "Recording", playing: "Playing"}[S.state];
  $("statusText").textContent = S.state === "playing" && S.playing
    ? `${S.playing.paused ? "Paused" : "Playing"} ${nameOf(S.playing.name)}` : S.rig_mode ? "Rigging" : txt;

  $("recordBtn").classList.toggle("on", S.state === "recording" || S.state === "countdown");
  $("recBadge").style.display = S.state === "recording" ? "block" : "none";
  $("recTime").textContent = clock(S.recording_time);
  const cd = $("countdown");
  cd.style.display = S.state === "countdown" ? "block" : "none";
  cd.textContent = Math.ceil(S.countdown);

  const cam = S.camera;
  $("camBtn").classList.toggle("on", cam.on);
  $("camBtn").classList.toggle("err", !!cam.error);
  $("cameraMsg").textContent = cam.error ? cam.error : (cam.on ? "" : "Camera off");
  $("cameraImg").style.visibility = cam.on ? "visible" : "hidden";
  const ff = $("faceFlag");
  ff.textContent = !cam.on ? "" : cam.calibrating ? "Setting rest pose…" : (cam.face ? "Face tracked" : "No face");
  ff.style.color = cam.calibrating ? "#f0b429" : (cam.face ? "#39c27a" : "#ff9a9a");

  const mic = S.mic;
  $("micBtn").classList.toggle("on", mic.on);
  $("micBtn").classList.toggle("err", !!mic.error);
  $("micName").textContent = mic.error ? mic.error : (mic.on ? mic.name : "Microphone off");
  const pct = (db) => Math.max(0, Math.min(100, (db + 70) / 70 * 100));
  $("meter").style.width = (mic.on ? pct(mic.db) : 0) + "%";
  $("meterGate").style.left = pct(S.settings.lipsync.gate_db) + "%";
  $("viseme").textContent = mic.on ? mic.viseme : "—";

  const h = S.history || {};
  $("undoBtn").disabled = !h.undo;
  $("redoBtn").disabled = !h.redo;
  $("undoBtn").title = h.undo ? `Undo ${h.undo} (Ctrl+Z)` : "Nothing to undo";
  $("redoBtn").title = h.redo ? `Redo ${h.redo} (Ctrl+Shift+Z)` : "Nothing to redo";
  const sel = $("layerSel");
  if (document.activeElement !== sel && sel.value !== (S.layer_base || "")) sel.value = S.layer_base || "";
  sel.disabled = S.state === "recording" || S.state === "countdown";

  const bc = S.body_camera || {};
  $("bodyCam").hidden = !bc.present;
  if (bc.present) {
    $("bodyImg").style.visibility = bc.on ? "visible" : "hidden";
    const bf = $("bodyFlag");
    bf.textContent = bc.error ? bc.error : !bc.on ? "Body camera off" : (cam.arms ? "Arms tracked" : "No arms");
    bf.style.color = cam.arms ? "#39c27a" : "#ff9a9a";
  }

  // recording over a take: play its sound too (use headphones if the mic is recording)
  if (S.state === "recording" && S.layering && S.layering.audio && !layerAudio) {
    layerAudio = new Audio(`/takes/${S.layering.base}.wav`);
    layerAudio.play().catch(() => toast("click the page to allow audio"));
  }
  if (S.state !== "recording" && layerAudio) { layerAudio.pause(); layerAudio = null; }

  const prog = $("progressFill");
  if (S.state === "playing" && S.playing) {
    prog.style.width = Math.min(100, (S.playing.position / Math.max(S.playing.duration, 0.01)) * 100) + "%";
  } else prog.style.width = S.state === "recording" ? "100%" : "0";
  prog.style.background = S.state === "recording" ? "var(--rec)" : "var(--accent)";

  syncProps();
  buildTriggers();
  syncTriggers();
  drawOverlay();
  for (const m of S.messages) {
    if (m.t > (render.seen || 0)) { toast(m.text, m.level === "error"); render.seen = m.t; }
  }
  if (S.last_take !== lastTake) { lastTake = S.last_take; if (lastTake) { selectedTake = lastTake; } }
  $("rigBtn").classList.toggle("on", !!S.rig_mode);
  document.body.classList.toggle("rigging", !!S.rig_mode);
  $("rigPanel").hidden = !S.rig_mode;
  if (S.rig_mode && S.rig_version !== RIG.version) loadRig();
  if (!S.rig_mode && RIG.mode) setRigMode(null);
  if (S.takes_version !== takesVersion) { takesVersion = S.takes_version; loadTakes(); if (ED.id) loadEditor(); }
  if (ED.id) drawEditor();
  if (S.state !== "playing" && audio && audio.ended) audio = null;
}

const nameOf = (id) => ((takes.find((t) => t.id === id) || {}).name || id);
const clock = (t) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;

async function poll() {
  try {
    S = await (await fetch("/api/state")).json();
    render.seen = render.seen || Math.max(0, ...S.messages.map((m) => m.t)) ;
    render();
  } catch (e) { /* server restarting */ }
  setTimeout(poll, 120);
}

// ---------------------------------------------------------------- controls
$("recordBtn").onclick = () => (S && S.state === "recording" ? stopAll() : cmd("record"));
$("stopBtn").onclick = stopAll;
$("camBtn").onclick = () => cmd("camera", {on: !S.camera.on});
$("micBtn").onclick = () => cmd("mic", {on: !S.mic.on});
$("restBtn").onclick = () => cmd("rest_pose");
$("undoBtn").onclick = () => cmd("undo");
$("redoBtn").onclick = () => cmd("redo");
$("layerSel").onchange = (e) => cmd("layer_base", {take: e.target.value});
$("saveSettings").onclick = async () => { const r = await cmd("save_settings"); if (r.ok) toast("Saved to " + r.path.split(/[\\/]/).pop()); };
$("helpBtn").onclick = () => $("helpDlg").showModal();
$("closeHelp").onclick = () => $("helpDlg").close();
$("closeCode").onclick = () => $("codeDlg").close();

// ---------------------------------------------------------------- import
$("importBtn").onclick = () => $("importFile").click();
$("importFile").onchange = async () => {
  const f = $("importFile").files[0];
  $("importFile").value = "";
  if (!f) return;
  const btn = $("importBtn");
  btn.disabled = true; btn.textContent = "Importing…";
  toast(`Converting ${f.name}…`);
  try {
    const r = await fetch("/api/import", {
      method: "POST", body: f,
      headers: {"Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(f.name)},
    });
    const j = await r.json();
    if (!j.ok) { toast(j.error || "import failed", true); return; }
    triggersBuilt = ""; takesVersion = null;
    $("importTitle").textContent = `Imported ${j.puppet}`;
    const takes = j.takes ? `<div>${j.takes} take${j.takes === 1 ? "" : "s"} converted into its library.</div>` : "";
    const skipped = (j.skipped || []).map(s => `<div class="is warning"><span class="lv">skipped</span>${escapeHtml(s)}</div>`).join("");
    $("importBody").innerHTML = `<div class="muted small">Saved as ${escapeHtml(j.folder)}</div>${takes}${skipped}`
      + `<div class="dlg-sub">Rig check</div>` + checkHtml(j.check);
    $("importDlg").showModal();
  } catch (e) {
    toast("studio not reachable", true);
  } finally {
    btn.disabled = false; btn.textContent = "Import .puppet…";
  }
};
$("closeImport").onclick = () => $("importDlg").close();
$("importRig").onclick = () => {
  $("importDlg").close();
  if (!S.rig_mode) $("rigBtn").click();
};
$("copyCode").onclick = () => { navigator.clipboard.writeText($("codeText").textContent); toast("Copied"); };

document.addEventListener("keydown", (e) => {
  if (e.target.isContentEditable || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) && e.target.type !== "range") return;
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && !e.altKey && (k === "z" || k === "y")) {
    e.preventDefault();
    cmd(k === "y" || e.shiftKey ? "redo" : "undo");
    return;
  }
  if (e.repeat) return;
  if (k === "r" && !e.altKey && !e.ctrlKey && !e.metaKey) { e.preventDefault(); if (S && S.state === "live") cmd("record"); else stopAll(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (ED.id && (k === " " || k === "escape")) {
    e.preventDefault();
    if (k === " ") edTogglePlay(); else closeEditor();
    return;
  }
  if (k === " ") {
    e.preventDefault();
    if (S && S.state !== "live") stopAll();
    else { const t = takes.find((t) => t.id === selectedTake) || takes[takes.length - 1]; if (t) playTake(t); }
  } else if (k === "escape") stopAll();
  else if (k === "p") cmd("rest_pose");
  else if (triggerKeyMap[k]) { const [set, option] = triggerKeyMap[k]; cmd("trigger", {set, option}); }
});

window.addEventListener("resize", drawOverlay);
buildProps();
poll();
loadTakes();
