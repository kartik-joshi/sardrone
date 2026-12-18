"use strict";
// The page only draws and collects input. All probability maths is in Python.

const $ = (id) => document.getElementById(id);
const canvas = $("map"), ctx = canvas.getContext("2d");
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const INK = "#191919", NEXT = "#f47230", PIN = "#00b894";
const SHARE = [25, 50, 75, 95];

let catalogue, state, background = null, bgImage = null, bgRev = -1;
let cells = null, prior = null, heat = null, peak = 0;
let frame = makeFrame(0, 0), view = { x: 0, y: 0, mpp: 60 }, fitted = "";
let mode = null, points = [], cursor = null, pending = null, pinDraft = null, imageDraft = null;
let spotlight = null, coloursOff = false;

// ---- small helpers -----------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
function linkButton(label, onclick) { return el("button", { className: "link", type: "button", onclick }, label); }

function percent(v) {
  const p = 100 * v;
  if (p === 0) return "0 %";
  if (p < 0.01) return "< 0.01 %";
  if (p > 99.9) return "> 99.9 %";
  return (p < 1 ? p.toFixed(2) : p < 10 ? p.toFixed(1) : p.toFixed(p > 99 ? 1 : 0)) + " %";
}
const km = (m) => (m < 1000 ? `${Math.round(m)} m` : `${(m / 1000).toFixed(1)} km`);
const when = (t) => (t ? t.replace("T", " ") : "");

function say(text) {
  $("message").hidden = !text;
  $("message").firstElementChild.textContent = text || "";
}

async function ask(path, data) {
  let response;
  try {
    response = await fetch(path, data && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
  } catch {
    say("The search map program is not answering. Is it still running in the terminal?");
    return null;
  }
  const answer = await response.json();
  if (!response.ok) { say(answer.error); return null; }
  return answer;
}

async function change(op, data = {}) {
  const answer = await ask("api/op", { op, ...data });
  if (answer) { say(""); await show(answer); }
  return answer;
}

// ---- flat map around the last known point (same formulas as prob.Frame) --------

function makeFrame(lat0, lon0) {
  const a = 6378137, e2 = 6.69437999014e-3, r = Math.PI / 180;
  const w = Math.sqrt(1 - e2 * Math.sin(lat0 * r) ** 2);
  return { lat0, lon0, kx: r * a / w * Math.cos(lat0 * r), ky: r * a * (1 - e2) / w ** 3 };
}
const mod = (v, n) => ((v % n) + n) % n;
const toXY = ([lon, lat]) => [(mod(lon - frame.lon0 + 180, 360) - 180) * frame.kx, (lat - frame.lat0) * frame.ky];
const toLonLat = ([x, y]) => [mod(frame.lon0 + x / frame.kx + 180, 360) - 180, frame.lat0 + y / frame.ky];
const toScreen = ([x, y]) => [canvas.clientWidth / 2 + (x - view.x) / view.mpp, canvas.clientHeight / 2 - (y - view.y) / view.mpp];
const fromScreen = ([u, v]) => [view.x + (u - canvas.clientWidth / 2) * view.mpp, view.y - (v - canvas.clientHeight / 2) * view.mpp];
const place = (lonlat) => toScreen(toXY(lonlat));

function useFrame(lat, lon) {
  const centre = toLonLat([view.x, view.y]);
  frame = makeFrame(lat, lon);
  [view.x, view.y] = toXY(centre);
}

function fit() {
  const size = Math.min(canvas.clientWidth, canvas.clientHeight) || 600;
  if (state.result) {
    Object.assign(view, { x: 0, y: 0, mpp: state.result.width_m / size * 1.04 });
  } else if (background) {
    const box = background.kind === "image"
      ? [[background.west, background.south], [background.east, background.north]]
      : background.data.features.flatMap((f) => flatPoints(f.geometry));
    const xy = box.map(toXY), xs = xy.map((p) => p[0]), ys = xy.map((p) => p[1]);
    const low = (v) => v.reduce((a, b) => Math.min(a, b)), high = (v) => v.reduce((a, b) => Math.max(a, b));
    view.x = (low(xs) + high(xs)) / 2; view.y = (low(ys) + high(ys)) / 2;
    view.mpp = Math.max(1, high(xs) - low(xs), high(ys) - low(ys)) / size * 1.1;
  } else if (state.doc.start) {
    Object.assign(view, { x: 0, y: 0, mpp: 10000 / size });
  }
  draw();
}

function flatPoints(g) {
  if (g.type === "Point") return [g.coordinates];
  return g.type === "MultiPolygon" ? g.coordinates.flat(2) : g.coordinates.flat(1);
}

// ---- drawing -------------------------------------------------------------------

function unpack(text) {
  const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}
const shade = (t) => t ** 0.4; // spreads out the large range between inner and outer rings

function rampColour(t) {
  const at = Math.min(0.9999, Math.max(0, t)) * (RAMP.length - 1), i = Math.floor(at), f = at - i;
  return [1, 3, 5].map((k) => Math.round(
    parseInt(RAMP[i].slice(k, k + 2), 16) * (1 - f) + parseInt(RAMP[i + 1].slice(k, k + 2), 16) * f));
}

function paintHeat() {
  const r = state.result;
  if (!r) { heat = cells = prior = null; return; }
  cells = unpack(r.cells); prior = unpack(r.prior);
  peak = cells.reduce((a, b) => Math.max(a, b), 0);
  heat = el("canvas", { width: r.n, height: r.n });
  const image = new ImageData(r.n, r.n);
  for (let row = 0; row < r.n; row++) {
    for (let col = 0; col < r.n; col++) {
      const v = cells[(r.n - 1 - row) * r.n + col];
      if (v <= 0) continue;
      const k = 4 * (row * r.n + col);
      image.data.set([...rampColour(shade(v / peak)), 255], k);
    }
  }
  heat.getContext("2d").putImageData(image, 0, 0);
  const ramp = $("ramp").getContext("2d");
  for (let i = 0; i < 200; i++) { ramp.fillStyle = `rgb(${rampColour(i / 199)})`; ramp.fillRect(i, 0, 1, 10); }
  const cellKm2 = (r.width_m / r.n / 1000) ** 2;
  $("rampLabels").replaceChildren(...[0, 0.5, 1].map((t) =>
    el("span", {}, t ? percent(peak / cellKm2 * t ** 2.5) : "0")));
}

function path(lines, close) {
  ctx.beginPath();
  for (const line of lines) {
    line.forEach((p, i) => { const [u, v] = place(p); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); });
    if (close) ctx.closePath();
  }
}

function label(text, u, v, align = "left") {
  ctx.textAlign = align;
  ctx.lineWidth = 3; ctx.strokeStyle = "#ffffffdd"; ctx.strokeText(text, u, v);
  ctx.fillStyle = INK; ctx.fillText(text, u, v);
}

function hatch() {
  const tile = el("canvas", { width: 8, height: 8 }), c = tile.getContext("2d");
  c.strokeStyle = INK; c.lineWidth = 1;
  c.beginPath(); c.moveTo(-2, 10); c.lineTo(10, -2); c.moveTo(-2, 2); c.lineTo(2, -2);
  c.moveTo(6, 10); c.lineTo(10, 6); c.stroke();
  return ctx.createPattern(tile, "repeat");
}

function drawSearchShape(geometry, halfWidth, colour, width = 1.6) {
  if (geometry.type === "MultiPolygon") {
    for (const rings of geometry.coordinates) {
      path(rings, true);
      ctx.fillStyle = hatch(); ctx.globalAlpha = 0.45; ctx.fill("evenodd"); ctx.globalAlpha = 1;
      ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke();
    }
    return;
  }
  ctx.lineCap = ctx.lineJoin = "round";
  path(geometry.coordinates, false);
  if (halfWidth) {
    ctx.strokeStyle = hatch(); ctx.globalAlpha = 0.45;
    ctx.lineWidth = Math.max(1, 2 * halfWidth / view.mpp); ctx.stroke(); ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.stroke();
}

function niceStep(target) {
  const p = 10 ** Math.floor(Math.log10(target));
  return [1, 2, 5, 10].map((k) => k * p).find((s) => s >= target);
}

function drawBackground() {
  if (!background) return;
  if (background.kind === "image") {
    if (!bgImage?.complete) return;
    const [u0, v0] = place([background.west, background.north]), [u1, v1] = place([background.east, background.south]);
    ctx.drawImage(bgImage, u0, v0, u1 - u0, v1 - v0);
    return;
  }
  const style = { water: ["#55808c", 1.6, []], road: ["#6b6257", 3, []], trail: ["#7a4a1e", 1.6, [5, 3]],
    ridge: ["#8d8d86", 1.4, [1, 3]] };
  for (const f of background.data.features) {
    const g = f.geometry;
    if (g.type === "Point") {
      const [u, v] = place(g.coordinates);
      ctx.fillStyle = "#555"; ctx.fillRect(u - 2, v - 2, 4, 4);
      continue;
    }
    const [colour, width, dash] = style[f.properties.kind] || ["#77776f", 1.4, []];
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.setLineDash(dash);
    for (const part of g.type === "MultiPolygon" ? g.coordinates : [g.coordinates]) {
      path(part, g.type === "MultiPolygon");
      if (g.type === "MultiPolygon" && f.properties.kind === "water") { ctx.fillStyle = "#55808c44"; ctx.fill("evenodd"); }
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }
}

function drawBackgroundNames() {
  if (background?.kind !== "geojson") return;
  for (const f of background.data.features) {
    if (!f.properties.name) continue;
    const all = flatPoints(f.geometry), point = f.geometry.type === "Point";
    const [u, v] = place(all[point ? 0 : Math.floor(all.length * 0.6)]);
    if (point && state.doc.start && Math.hypot(...toScreen([0, 0]).map((c, i) => c - [u, v][i])) < 25) continue;
    label(f.properties.name, u + 8, point ? v + 18 : v - 4);
  }
}

function pinMarks() {
  const marks = state.doc.pins.map((p) => ({
    at: [p.lon, p.lat], letter: p.kind === "sighting" ? "S" : "C", shape: p.kind === "sighting" ? "round" : "diamond",
    text: [p.kind === "sighting" ? "Sighting" : "Clue", when(p.time), p.note].filter(Boolean).join("\n"),
  }));
  const order = ["rejected", "unreviewed", "unsure", "confirmed"]; // several can share one spot: confirmed on top
  for (const f of [...state.doc.flags].sort((a, b) => order.indexOf(a.status) - order.indexOf(b.status))) {
    const shown = f.status === "confirmed" || f.status === "unsure";
    if (!shown && !$("showAllFlags").checked) continue;
    const camera = f.position_kind === "camera";
    marks.push({
      at: [f.lon, f.lat], shape: camera ? "square" : "round", faint: !shown, letter: f.status === "unsure" ? "?" : "P",
      text: [`Photo flag: ${f.status}`,
        camera ? "The CAMERA was here. The person is somewhere in view of it, not at this point."
          : "Estimated position on the ground.",
        f.camera, f.photo, f.confidence === null ? "" : `Detector score ${f.confidence.toFixed(2)} (not a probability)`,
        when(f.time) || "Time unknown"].filter(Boolean).join("\n"),
    });
  }
  return marks;
}

function drawMark(m) {
  const [u, v] = place(m.at), r = 9;
  ctx.globalAlpha = m.faint ? 0.5 : 1;
  ctx.beginPath();
  if (m.shape === "round") ctx.arc(u, v, r, 0, 7);
  else if (m.shape === "square") ctx.rect(u - r, v - r + 1, 2 * r, 2 * r - 2);
  else { ctx.moveTo(u, v - r - 2); ctx.lineTo(u + r + 2, v); ctx.lineTo(u, v + r + 2); ctx.lineTo(u - r - 2, v); ctx.closePath(); }
  ctx.fillStyle = m.faint ? "#fff" : PIN; ctx.fill();
  ctx.lineWidth = 4; ctx.strokeStyle = "#fff"; ctx.stroke(); ctx.fill();
  ctx.lineWidth = 1.5; ctx.strokeStyle = INK; ctx.stroke();
  ctx.fillStyle = INK; ctx.textAlign = "center"; ctx.font = "bold 11px system-ui"; ctx.fillText(m.letter, u, v + 4);
  ctx.font = "12px system-ui"; ctx.globalAlpha = 1;
}

function draw() {
  if (!state) return;
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px system-ui";
  const { doc, result: r } = state;

  if (background?.kind === "image") drawBackground();
  if (heat) {
    const half = r.width_m / 2, [u0, v0] = toScreen([-half, half]), size = r.width_m / view.mpp;
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = 0.8;
    if (background?.kind === "image") ctx.globalCompositeOperation = "multiply"; // the map's lines stay readable
    if (!coloursOff) ctx.drawImage(heat, u0, v0, size, size);
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1; ctx.imageSmoothingEnabled = true;
    ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.strokeRect(u0, v0, size, size);
    label("edge of this map", u0 + size - 6, v0 + size - 6, "right");
  }
  // grid
  const step = niceStep(80 * view.mpp), [x0, y1] = fromScreen([0, 0]), [x1, y0] = fromScreen([w, h]);
  ctx.strokeStyle = "#0000001c"; ctx.lineWidth = 1; ctx.beginPath();
  for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) { const u = toScreen([x, 0])[0]; ctx.moveTo(u, 0); ctx.lineTo(u, h); }
  for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) { const v = toScreen([0, y])[1]; ctx.moveTo(0, v); ctx.lineTo(w, v); }
  ctx.stroke();
  if (background?.kind === "geojson") drawBackground();

  if (doc.start && doc.rings) {
    const [u, v] = toScreen([0, 0]);
    doc.rings.km.forEach((d, i) => {
      const radius = d * 1000 / view.mpp;
      ctx.setLineDash([6, 4]); ctx.strokeStyle = "#444"; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.arc(u, v, radius, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      if (radius > 24) label(`${SHARE[i]} % within ${d} km`, u, v + radius - 5, "center");
    });
  }
  const editing = pending?.editId;
  for (const s of doc.searches) {
    if (s.id !== editing) drawSearchShape(s.geometry, s.half_width_m, INK, spotlight === s.id ? 3.5 : 1.6);
  }
  if (pending) {
    const chosen = chosenShapes();
    for (const s of chosen) drawSearchShape(s.geometry, Number(trackWidth.value) || 0, "#1757ac", 3);
  }
  drawBackgroundNames();
  (r?.next || []).forEach((a, i) => {
    const [u, v] = toScreen([a.x0, a.y0 + a.side_m]), size = a.side_m / view.mpp;
    ctx.lineWidth = 5; ctx.strokeStyle = "#fff"; ctx.strokeRect(u, v, size, size);
    ctx.lineWidth = 2.5; ctx.strokeStyle = NEXT; ctx.strokeRect(u, v, size, size);
    ctx.font = "bold 13px system-ui"; label(String(i + 1), u + size / 2, v + size / 2 + 5, "center"); ctx.font = "12px system-ui";
  });
  if (doc.start) {
    const [u, v] = toScreen([0, 0]);
    for (const [colour, width] of [["#fff", 6], [INK, 2.5]]) {
      ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
      ctx.moveTo(u - 9, v - 9); ctx.lineTo(u + 9, v + 9); ctx.moveTo(u + 9, v - 9); ctx.lineTo(u - 9, v + 9); ctx.stroke();
    }
    ctx.font = "bold 12px system-ui"; label("Last known point", u + 13, v - 8); ctx.font = "12px system-ui";
  }
  pinMarks().forEach(drawMark);
  if (pinDraft?.lat !== undefined) drawMark({ at: [pinDraft.lon, pinDraft.lat], letter: "?", shape: "round" });

  if (points.length) {
    const line = cursor ? [...points, toLonLat(fromScreen(cursor))] : points;
    path([line], false);
    ctx.strokeStyle = "#1757ac"; ctx.lineWidth = 2.5; ctx.stroke();
    for (const p of points) { const [u, v] = place(p); ctx.fillStyle = "#1757ac"; ctx.beginPath(); ctx.arc(u, v, 4, 0, 7); ctx.fill(); }
  }
  // scale bar and north arrow
  const bar = niceStep(60 * view.mpp), length = bar / view.mpp;
  ctx.fillStyle = "#ffffffdd"; ctx.fillRect(10, h - 44, length + 60, 36);
  ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.beginPath();
  ctx.moveTo(18, h - 20); ctx.lineTo(18, h - 14); ctx.lineTo(18 + length, h - 14); ctx.lineTo(18 + length, h - 20); ctx.stroke();
  label(bar >= 1000 ? `${bar / 1000} km` : `${bar} m`, 18 + length / 2, h - 24, "center");
  const n = 18 + length + 26;
  ctx.fillStyle = INK; ctx.beginPath(); ctx.moveTo(n, h - 41); ctx.lineTo(n + 6, h - 25); ctx.lineTo(n, h - 29); ctx.lineTo(n - 6, h - 25); ctx.fill();
  label("N", n, h - 13, "center");
}

// ---- showing the state -----------------------------------------------------------

async function show(next) {
  state = next;
  const { doc, result: r } = state;
  if (state.background_rev !== bgRev) {
    background = await ask("api/background");
    bgRev = state.background_rev;
    bgImage = null;
    if (background?.kind === "image") { bgImage = new Image(); bgImage.onload = draw; bgImage.src = background.data_url; }
  }
  if (doc.start) useFrame(doc.start.lat, doc.start.lon);
  else if (background) {
    const [lon, lat] = background.kind === "image" ? [(background.west + background.east) / 2, (background.south + background.north) / 2]
      : flatPoints(background.data.features[0].geometry)[0];
    useFrame(lat, lon);
  }
  paintHeat();

  if (document.activeElement !== $("title")) $("title").value = doc.title;
  $("invented").hidden = !doc.invented;
  $("saved").textContent = state.file ? `Saved to ${state.file}` : state.unsaved ? "Changes not saved to a file yet" : "";
  $("undo").disabled = !state.can_undo; $("redo").disabled = !state.can_redo;
  $("begin").hidden = Boolean(doc.start || state.background_name !== null || doc.searches.length);
  for (const node of document.querySelectorAll(".demoOnly")) node.hidden = !doc.invented;
  const start = state.places.start;
  if (start) $("startForm").place.value = start.degrees; else if (document.activeElement !== $("startForm").place) $("startForm").reset();
  $("startPlace").textContent = start ? `${start.minutes}\n${start.mgrs}` : "";
  showRings(doc.rings);
  $("window").value = doc.window_km ?? "";
  $("block").value = doc.block_km2;
  showNumbers(r); showSearches(doc, r); showNext(r); showPins(doc);
  $("backgroundInfo").textContent = state.background_name === null
    ? "None: plain grid. No map tiles are downloaded." : `Showing: ${state.background_name || "imported file"}`;
  $("bgRemove").disabled = state.background_name === null;
  $("export").classList.toggle("off", !r);

  const key = JSON.stringify([doc.start, r?.width_m, bgRev]);
  if (key !== fitted) { fitted = key; fit(); } else draw();
}

function showRings(rings) {
  const id = rings?.category ?? "";
  $("category").value = id;
  $("customForm").hidden = id !== "custom";
  if (id === "custom") {
    $("customForm").unit.value = "1";
    [0, 1, 2, 3].forEach((i) => { $("customForm")[`q${i}`].value = rings.km[i] ?? ""; });
    $("customForm").source.value = rings.source_note;
  }
  const info = $("ringInfo");
  if (!rings) { info.textContent = ""; return; }
  const lines = [rings.km.map((d, i) => `${SHARE[i]} % within ${d} km`).join(", ") + "."];
  const c = catalogue.categories.find((item) => item.id === id);
  if (c) {
    const s = catalogue.sources[c.source];
    lines.push(`Based on ${c.cases} cases. ${s.note}`);
    lines.push(`Source: ${s.citation} ${c.where}, “${c.source_name}”. ${s.url}`);
  } else lines.push(rings.citation);
  info.replaceChildren(...lines.map((t) => el("p", {}, t)));
}

function showNumbers(r) {
  $("numbers").hidden = $("legend").hidden = !r;
  if (!r) return;
  $("onMap").textContent = percent(r.on_map);
  $("outside").textContent = percent(r.outside);
  $("outsideNote").textContent = `not on this map (${percent(r.start_outside)} at the start). `
    + `Includes ${percent(r.beyond)} farther than the last ring.`;
  $("found").textContent = percent(r.found_by_now);
}

function showSearches(doc, r) {
  $("searches").replaceChildren(...doc.searches.map((s) => {
    const e = r?.entries[s.id];
    const facts = [`Detection ${percent(s.pod)}`, when(s.time), s.half_width_m && `track, ${s.half_width_m} m each side`].filter(Boolean).join(" · ");
    const item = el("li", { onmouseenter: () => { spotlight = s.id; draw(); }, onmouseleave: () => { spotlight = null; draw(); } },
      el("b", {}, s.name || `Searched area ${s.id}`), el("div", {}, facts));
    if (e) item.append(el("div", { className: "quiet" },
      `${e.km2.toFixed(2)} km² on the map. Chance there: ${percent(e.start_chance)} at the start, ${percent(e.chance)} now. Not cleared.`));
    if (e?.no_effect) item.append(el("div", { className: "alert" }, "No effect: this lies where the map has no estimate. Check its position."));
    else if (e?.reaches_outside) item.append(el("div", { className: "alert" }, "Part of it is off the map. That part is not counted."));
    if (s.note) item.append(el("div", {}, s.note));
    item.append(linkButton("Edit", () => editSearch(s)), linkButton("Delete", () => change("delete_search", { id: s.id })));
    return item;
  }));
}

function showNext(r) {
  const areas = r?.next || [];
  const items = areas.map((a) => el("li", { },
    el("b", {}, `${percent(a.chance)} chance in ${a.km2.toFixed(2)} km²`), ` (${percent(a.per_km2)} per km²)`,
    el("div", { className: "quiet" },
      `${a.distance_m < a.side_m / 2 ? "Around" : `${km(a.distance_m)} ${compass(a)} of`} the last known point. `
      + (a.detection < 0.005 ? "Not searched yet." : `Already searched: detection ${percent(a.detection)} so far.`)),
    el("div", { className: "place" }, `Middle: ${a.place.degrees}\n${a.place.mgrs}`),
    linkButton("Show", () => {
      Object.assign(view, { x: a.x0 + a.side_m / 2, y: a.y0 + a.side_m / 2, mpp: a.side_m * 6 / canvas.clientHeight }); draw();
    })));
  $("next").replaceChildren(...items);
  if (!areas.length) $("next").append(el("p", { className: "quiet" }, r ? "Nothing left on the map." : "Set the point and the category first."));
  const equal = areas.filter((a) => a.equal_to_first).length;
  if (equal > 1) $("next").append(el("p", { className: "quiet" },
    `The first ${equal} have the same chance, and other places may too: a ring is equally likely all around. They are listed nearest first.`));
}
function compass(a) {
  const angle = Math.atan2(a.x0 + a.side_m / 2, a.y0 + a.side_m / 2) * 180 / Math.PI;
  return ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"][mod(Math.round(angle / 45), 8)];
}

function showPins(doc) {
  $("pins").replaceChildren(...doc.pins.map((p) => el("li", {},
    el("b", {}, p.kind === "sighting" ? "Sighting (S)" : "Clue (C)"), ` ${when(p.time)}`, el("div", {}, p.note),
    el("div", { className: "place" }, `${state.places.pins[p.id].degrees}\n${state.places.pins[p.id].mgrs}`),
    linkButton("Edit", () => openPin({ ...p })), linkButton("Delete", () => change("delete_pin", { id: p.id })))));
  const count = (key, value) => doc.flags.filter((f) => f[key] === value).length;
  $("flagBox").hidden = !doc.flags.length;
  $("flagInfo").textContent = `Photo flags: ${count("status", "confirmed")} confirmed (P), ${count("status", "unsure")} unsure (?), ${count("status", "rejected")} rejected, `
    + `${count("status", "unreviewed")} unreviewed. Square: where the camera was, not the person. Round: estimated position on the ground.`;
}

// ---- map input ---------------------------------------------------------------------

const PROMPTS = {
  start: "Click the last known point.", pin: "Click where the sighting or clue is.",
  area: "Click the corners of the searched area. Double-click or Finish to end, Backspace removes a corner.",
  track: "Click along the track. Double-click or Finish to end, Backspace removes a point.",
};
function setMode(next) {
  mode = next; points = [];
  $("mode").hidden = !mode;
  $("modeText").textContent = PROMPTS[mode] || "";
  $("modeDone").hidden = mode !== "area" && mode !== "track";
  canvas.classList.toggle("aim", Boolean(mode));
  if (mode) canvas.focus();
  draw();
}

function finishShape() {
  const least = mode === "area" ? 3 : 2;
  const line = points.filter((p, i) => !i || Math.hypot(...place(p).map((v, k) => v - place(points[i - 1])[k])) > 2);
  if (line.length < least) { say(`Click at least ${least} points.`); return; }
  const geometry = mode === "area" ? { type: "MultiPolygon", coordinates: [[[...line, line[0]]]] }
    : { type: "MultiLineString", coordinates: [line] };
  setMode(null);
  if (pending?.editId) { pending.shapes = [{ name: "", geometry }]; refreshShapeRows(); $("searchForm").hidden = false; draw(); }
  else openSearch([{ name: "", geometry }]);
}

function mapClick(at) {
  const [lon, lat] = toLonLat(fromScreen(at));
  if (mode === "start") { setMode(null); change("set_start", { lat, lon }); }
  else if (mode === "pin") { setMode(null); openPin({ lat, lon, kind: "sighting", time: "", note: "" }); }
  else if (mode) { points.push([lon, lat]); draw(); }
}

let drag = null;
const at = (e) => [e.offsetX, e.offsetY];
canvas.addEventListener("pointerdown", (e) => {
  if (e.button) return;
  drag = { from: at(e), x: view.x, y: view.y, moved: false };
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  cursor = at(e);
  if (drag) {
    const du = cursor[0] - drag.from[0], dv = cursor[1] - drag.from[1];
    if (Math.hypot(du, dv) > 4) drag.moved = true;
    if (drag.moved) { view.x = drag.x - du * view.mpp; view.y = drag.y + dv * view.mpp; draw(); }
  } else if (points.length) draw();
  hover();
});
canvas.addEventListener("pointerup", (e) => {
  if (drag && !drag.moved) mapClick(at(e));
  drag = null;
});
canvas.addEventListener("pointercancel", () => { drag = null; });
canvas.addEventListener("pointerleave", () => { cursor = null; $("tip").hidden = true; $("readout").textContent = ""; if (points.length) draw(); });
canvas.addEventListener("dblclick", () => { if (mode === "area" || mode === "track") finishShape(); });
canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * 0.004), at(e)); }, { passive: false });
function zoom(factor, where = [canvas.clientWidth / 2, canvas.clientHeight / 2]) {
  const before = fromScreen(where);
  view.mpp = Math.min(2000, Math.max(0.2, view.mpp * factor));
  const after = fromScreen(where);
  view.x += before[0] - after[0]; view.y += before[1] - after[1];
  draw();
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && mode) { cancelMode(); return; }
  if (e.target !== canvas) return;
  if (e.key === "Enter" && (mode === "area" || mode === "track")) finishShape();
  else if (e.key === "Backspace" && points.length) { e.preventDefault(); points.pop(); draw(); }
  else if (e.key === "+" || e.key === "=") zoom(0.8);
  else if (e.key === "-") zoom(1.25);
});
function cancelMode() { setMode(null); if (pending?.editId) $("searchForm").hidden = false; }

function hover() {
  if (!cursor || !state) return;
  const xy = fromScreen(cursor), [lon, lat] = toLonLat(xy), r = state.result;
  let text = `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
  if (state.doc.start) text += ` · ${km(Math.hypot(...xy))} from the last known point`;
  if (r) {
    const size = r.width_m / r.n, col = Math.floor((xy[0] + r.width_m / 2) / size), row = Math.floor((xy[1] + r.width_m / 2) / size);
    const inside = col >= 0 && row >= 0 && col < r.n && row < r.n, k = row * r.n + col, area = (size / 1000) ** 2;
    if (!inside) text += " · off this map";
    else if (prior[k] <= 0) text += " · beyond the last ring, no estimate";
    else text += ` · ${percent(cells[k] / area)} per km² (${percent(prior[k] / area)} at the start)`;
  }
  $("readout").textContent = text;
  const near = pinMarks().filter((m) => { const [u, v] = place(m.at); return Math.hypot(u - cursor[0], v - cursor[1]) < 13; });
  $("tip").hidden = !near.length;
  if (near.length) {
    $("tip").textContent = near.map((m) => m.text).join("\n\n");
    $("tip").style.left = `${Math.min(cursor[0] + 14, canvas.clientWidth - 290)}px`;
    $("tip").style.top = `${cursor[1] + 14}px`;
  }
}

// ---- searched areas -------------------------------------------------------------------

const form = $("searchForm");
const trackWidth = form.elements.width;

function chosenShapes() {
  const pick = form.shape.value;
  const chosen = pick === "all" ? pending.shapes : [pending.shapes[Number(pick)]];
  return chosen.map((s) => (form.outline.checked && s.geometry.type === "MultiLineString"
    ? { ...s, geometry: { type: "MultiPolygon", coordinates: s.geometry.coordinates.filter((l) => l.length > 2).map((l) => [[...l, l[0]]]) } } : s));
}

function openSearch(shapes, entry = null) {
  pending = { shapes, editId: entry?.id };
  form.reset();
  $("searchFormTitle").textContent = entry ? "Edit searched area" : "New searched area";
  $("searchSubmit").textContent = entry ? "Save changes" : "Add";
  $("searchRedraw").hidden = !entry;
  form.elements.name.value = entry ? entry.name : shapes.length === 1 ? shapes[0].name : "";
  if (entry) {
    form.time.value = entry.time; form.note.value = entry.note; trackWidth.value = entry.half_width_m ?? "";
    const ready = [...form.pod].find((radio) => Number(radio.value) === entry.pod);
    if (ready) ready.checked = true;
    else { form.pod.value = "typed"; form.podTyped.value = Number((entry.pod * 100).toFixed(4)); }
  }
  refreshShapeRows();
  form.hidden = false;
  form.scrollIntoView({ block: "nearest" });
  draw();
}
const editSearch = (s) => openSearch([{ name: s.name, geometry: s.geometry }], s);

function refreshShapeRows(keep = false) {
  const many = pending.shapes.length > 1;
  if (!keep) {
    form.shape.replaceChildren(
      ...(many ? [el("option", { value: "all" }, `All ${pending.shapes.length}, each as its own search`)] : []),
      ...pending.shapes.map((s, i) => el("option", { value: i }, s.name || `Shape ${i + 1}`)));
  }
  $("shapeRow").hidden = !many;
  const pick = form.shape.value, shapes = pick === "all" ? pending.shapes : [pending.shapes[Number(pick)]];
  const anyTrack = shapes.some((s) => s.geometry.type === "MultiLineString");
  $("closeRow").hidden = !anyTrack;
  if (!anyTrack) form.outline.checked = false;
  $("widthRow").hidden = !anyTrack || form.outline.checked;
  trackWidth.required = anyTrack && !form.outline.checked;
}
form.shape.onchange = form.outline.onchange = () => { refreshShapeRows(true); draw(); };
trackWidth.oninput = draw;
form.podTyped.oninput = () => { form.pod.value = "typed"; };

function closeSearch() { pending = null; form.hidden = true; draw(); }
$("searchCancel").onclick = closeSearch;
$("searchRedraw").onclick = () => {
  const track = chosenShapes()[0].geometry.type === "MultiLineString";
  form.hidden = true; setMode(track ? "track" : "area");
};
form.onsubmit = async (e) => {
  e.preventDefault();
  const pod = form.pod.value === "typed" ? Number(form.podTyped.value) / 100 : Number(form.pod.value);
  if (!(pod >= 0.01 && pod <= 0.99)) { say("Type a detection between 1 and 99 %. A search never makes an area certain."); return; }
  const common = { pod, time: form.time.value, note: form.note.value, half_width_m: trackWidth.value ? Number(trackWidth.value) : null };
  const picked = form.shape.value, name = form.elements.name.value;
  const entries = chosenShapes().map((s) => ({ ...common, geometry: s.geometry, name: picked === "all" ? [name, s.name].filter(Boolean).join(": ") : name }));
  const left = picked === "all" ? [] : pending.shapes.filter((_, i) => i !== Number(picked));
  const edit = pending.editId;
  const done = edit ? await change("edit_search", { id: edit, changes: entries[0] }) : await change("add_searches", { searches: entries });
  if (!done) return;
  if (left.length && !edit) openSearch(left); else closeSearch();
};

async function importShapes(name, text) {
  const found = await ask("api/parse", { name, text });
  if (!found) return;
  say(found.skipped ? `${found.skipped} item(s) that are not an area or track were skipped.` : "");
  openSearch(found.shapes);
}
async function importFlags(text) {
  const done = await change("import_flags", { text });
  if (!done) return;
  const skipped = Object.entries(done.skipped).map(([why, n]) => `${n} skipped (${why})`);
  say([`${done.imported} photo flags read`, ...skipped].join(", ") + ". The probabilities did not change.");
}

// ---- pins ------------------------------------------------------------------------------

function openPin(pin) {
  pinDraft = pin;
  const f = $("pinForm");
  $("pinFormTitle").textContent = pin.id ? "Edit pin" : "New pin";
  f.place.value = pin.lat === undefined ? "" : `${pin.lat.toFixed(6)}, ${pin.lon.toFixed(6)}`;
  f.kind.value = pin.kind; f.time.value = pin.time; f.note.value = pin.note;
  f.hidden = false; f.scrollIntoView({ block: "nearest" }); (pin.lat === undefined ? f.place : f.note).focus();
  draw();
}
function closePin() { pinDraft = null; $("pinForm").hidden = true; draw(); }
$("pinCancel").onclick = closePin;
$("pinForm").onsubmit = async (e) => {
  e.preventDefault();
  const f = e.target, values = { place: f.place.value, kind: f.kind.value, time: f.time.value, note: f.note.value };
  const done = pinDraft.id ? await change("edit_pin", { id: pinDraft.id, changes: values })
    : await change("add_pin", values);
  if (done) closePin();
};

// ---- buttons -----------------------------------------------------------------------------

function pickFile(accept, use) {
  const input = $("file");
  input.accept = accept; input.value = "";
  input.onchange = () => { if (input.files[0]) use(input.files[0]); };
  input.click();
}
function dropDrafts() { setMode(null); pending = null; form.hidden = true; closePin(); $("imageForm").hidden = true; }

$("demo").onclick = () => { dropDrafts(); change("demo"); };
$("new").onclick = () => { dropDrafts(); change("new"); };
$("open").onclick = () => pickFile(".json", async (f) => { const text = await f.text(); dropDrafts(); change("open", { text }); });
for (const step of ["undo", "redo"]) {
  $(step).onclick = async () => { dropDrafts(); const answer = await ask(`api/${step}`, {}); if (answer) { say(""); show(answer); } };
}
$("title").onchange = (e) => change("set_title", { title: e.target.value });
$("startForm").onsubmit = (e) => { e.preventDefault(); change("set_start", { place: e.target.place.value }); };
$("pickStart").onclick = () => {
  if (!background && !state.doc.start) say("There is no map background yet, so check the coordinates at the bottom, or type them.");
  setMode("start");
};
$("category").onchange = (e) => {
  if (e.target.value === "custom") { $("customForm").hidden = false; $("ringInfo").textContent = ""; }
  else if (e.target.value) change("set_rings", { category: e.target.value });
};
$("customForm").onsubmit = (e) => {
  e.preventDefault();
  const values = [0, 1, 2, 3].map((i) => e.target[`q${i}`].value).filter(Boolean).map((v) => Number((v * e.target.unit.value).toFixed(3)));
  change("set_rings", { category: "custom", km: values, source_note: e.target.source.value });
};
$("window").onchange = (e) => change("set_view", { window_km: e.target.value ? Number(e.target.value) : null });
$("block").onchange = (e) => change("set_view", { block_km2: Number(e.target.value) });
function startDrawing(kind) { closeSearch(); setMode(kind); }
$("drawArea").onclick = () => startDrawing("area");
$("drawTrack").onclick = () => startDrawing("track");
$("addPin").onclick = () => { closePin(); setMode("pin"); };
$("typePin").onclick = () => { setMode(null); openPin({ kind: "sighting", time: "", note: "" }); };
$("importSearch").onclick = () => pickFile(".geojson,.json,.gpx", async (f) => importShapes(f.name, await f.text()));
$("importFlags").onclick = () => pickFile(".geojson,.json", async (f) => importFlags(await f.text()));
for (const button of document.querySelectorAll("[data-demo]")) {
  button.onclick = async () => {
    const name = button.dataset.demo, text = await (await fetch(`demo/${name}`)).text();
    if (name.startsWith("photo")) importFlags(text); else importShapes(name, text);
  };
}
$("showAllFlags").onchange = draw;
$("clearFlags").onclick = () => change("clear_flags");
$("save").onclick = () => setTimeout(async () => { const s = await ask("api/state"); if (s) show(s); }, 500);
$("export").onclick = (e) => { if (!state.result) { e.preventDefault(); say("Set the last known point and the category first."); } };
$("exportCells").onchange = (e) => { $("export").href = e.target.checked ? "api/export?cells=1" : "api/export"; };
$("bgGeojson").onclick = () => pickFile(".geojson,.json", async (f) =>
  change("set_background", { background: { kind: "geojson", name: f.name, data: await f.text() } }));
$("bgImage").onclick = () => pickFile("image/png,image/jpeg", (f) => {
  const reader = new FileReader();
  reader.onload = () => { imageDraft = { kind: "image", name: f.name, data_url: reader.result }; $("imageForm").hidden = false; };
  reader.readAsDataURL(f);
});
$("imageCancel").onclick = () => { $("imageForm").hidden = true; };
$("imageForm").onsubmit = async (e) => {
  e.preventDefault();
  const edges = Object.fromEntries(["north", "south", "west", "east"].map((k) => [k, Number(e.target[k].value)]));
  if (await change("set_background", { background: { ...imageDraft, ...edges } })) $("imageForm").hidden = true;
};
$("bgRemove").onclick = () => change("set_background", { background: null });
$("modeDone").onclick = finishShape;
$("modeCancel").onclick = cancelMode;
$("zoomIn").onclick = () => zoom(0.7); $("zoomOut").onclick = () => zoom(1.4); $("fit").onclick = fit;
$("colours").onclick = () => {
  coloursOff = !coloursOff;
  $("colours").textContent = coloursOff ? "Show colours" : "Hide colours";
  draw();
};
$("message").lastElementChild.onclick = () => say("");
new ResizeObserver(draw).observe(canvas);

(async () => {
  catalogue = await ask("api/catalogue");
  if (!catalogue) return;
  $("category").append(el("option", { value: "" }, "Choose…"));
  for (const s of Object.values(catalogue.sources)) {
    $("category").append(el("optgroup", { label: s.id === "au2006" ? "Australia (2006)" : "Norway (2016)" },
      ...catalogue.categories.filter((c) => c.source === s.id).map((c) => el("option", { value: c.id }, `${c.label} (${c.cases} cases)`))));
  }
  $("category").append(el("option", { value: "custom" }, "Type my own distances"));
  const first = await ask("api/state");
  if (first) await show(first);
})();
