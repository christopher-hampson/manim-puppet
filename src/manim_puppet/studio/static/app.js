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
      <div><button class="code" title="Manim code">{ }</button> <button class="del" title="Delete">✕</button></div>`;
    row.onclick = () => { selectedTake = t.id; document.querySelectorAll(".take").forEach((r) => r.classList.toggle("selected", r === row)); };
    row.querySelector(".play").onclick = (e) => { e.stopPropagation(); playTake(t); };
    row.querySelector(".del").onclick = async (e) => {
      e.stopPropagation();
      await cmd("delete_take", {take: t.id});   // undoable: Ctrl+Z brings it back
      loadTakes();
    };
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
  if (!drag) { overlay.style.cursor = hitLimb(ev).limb ? "grab" : "default"; return; }
  const h = hitLimb(ev);
  drag.x = h.x; drag.y = h.y;
  const now = performance.now();
  if (now - lastDragSend > 25) { lastDragSend = now; cmd("drag", {limb: drag.limb, x: drag.x, y: drag.y}); }
  drawOverlay();
});
overlay.addEventListener("pointerdown", (ev) => {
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
overlay.addEventListener("pointerup", endDrag);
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
  $("statusText").textContent = S.state === "playing" && S.playing ? `Playing ${nameOf(S.playing.name)}` : txt;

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
  if (S.takes_version !== takesVersion) { takesVersion = S.takes_version; loadTakes(); }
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
