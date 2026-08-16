/* LithoLens console — application logic. No dependencies. */
"use strict";

/* ------------------------------------------------------------------ utils */

const $ = (id) => document.getElementById(id);

const els = {
  modelDot: $("model-dot"), modelLabel: $("model-label"),
  dropzone: $("dropzone"), fileInput: $("file-input"), samples: $("samples"),
  presetRow: $("preset-row"), applyDegrade: $("apply-degrade"),
  sBlur: $("s-blur"), sPhotons: $("s-photons"), sGauss: $("s-gauss"),
  sScan: $("s-scan"), sJpeg: $("s-jpeg"), segDown: $("seg-down"),
  oBlur: $("o-blur"), oDown: $("o-down"), oPhotons: $("o-photons"),
  oGauss: $("o-gauss"), oScan: $("o-scan"), oJpeg: $("o-jpeg"),
  method: $("method"), segScale: $("seg-scale"), hqToggle: $("hq-toggle"),
  restoreBtn: $("restore-btn"),
  viewer: $("viewer"), canvas: $("canvas"), viewerEmpty: $("viewer-empty"),
  viewerLoading: $("viewer-loading"), loadingText: $("loading-text"),
  splitTags: $("split-tags"), tagA: $("tag-a"), tagB: $("tag-b"),
  zoomLabel: $("zoom-label"), pulse: $("pulse"), stState: $("st-state"),
  stMid: $("st-mid"), stRight: $("st-right"),
  fidelityMode: $("fidelity-mode"), metricNote: $("metric-note"),
  mPsnr: $("m-psnr"), mPsnrSub: $("m-psnr-sub"), mPsnrDelta: $("m-psnr-delta"),
  mSsim: $("m-ssim"), mSsimSub: $("m-ssim-sub"), mSsimDelta: $("m-ssim-delta"),
  sigNoiseA: $("sig-noise-a"), sigNoiseB: $("sig-noise-b"), sigCorr: $("sig-corr"),
  hist: $("hist"), rdEngine: $("rd-engine"), rdLatency: $("rd-latency"),
  rdTiles: $("rd-tiles"), rdOutput: $("rd-output"), rdDevice: $("rd-device"),
  dlRestored: $("dl-restored"), dlReport: $("dl-report"), toast: $("toast"),
};

let toastTimer = null;
function toast(msg, kind = "error") {
  els.toast.textContent = msg;
  els.toast.classList.toggle("info", kind === "info");
  els.toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove("show"), 4200);
}

async function dataUrlToBlob(dataUrl) {
  return await (await fetch(dataUrl)).blob();
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image decode failed"));
    img.src = src;
  });
}

async function apiJson(url, init) {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* keep */ }
    throw new Error(detail);
  }
  return res.json();
}

const fmt = {
  db: (v) => (v == null ? "—" : v >= 99 ? "∞" : v.toFixed(2)),
  ssim: (v) => (v == null ? "—" : v.toFixed(4)),
  sigma: (v) => (v == null ? "—" : v.toFixed(4)),
  sharp: (v) => (v == null ? "—" : v >= 10 ? v.toFixed(1) : v.toFixed(3)),
};

/* ------------------------------------------------------------------ state */

const state = {
  clean: null,        // { blob, name }               ground-truth frame
  input: null,        // { blob, img, name }          frame sent to the engine
  restored: null,     // { dataUrl, img }
  busy: false,
  labTouched: false,
};

const view = { zoom: 1, ox: 0, oy: 0, split: 0.5, holdInput: false };

/* ------------------------------------------------------------- lab presets */

const PRESETS = {
  mild:   { blur: 0.6, down: 1, photons: 22, gauss: 0.02, scan: 0,     jpeg: 0 },
  medium: { blur: 1.2, down: 2, photons: 45, gauss: 0.05, scan: 0,     jpeg: 0 },
  severe: { blur: 1.8, down: 3, photons: 78, gauss: 0.09, scan: 0.02,  jpeg: 0 },
};

function photonsFromSlider(v) {
  if (v <= 0) return 0; // off
  return Math.round(300 * Math.pow(15 / 300, (v - 1) / 99));
}

function jpegFromSlider(v) {
  return v <= 0 ? 0 : 100 - v * 10; // 90..30
}

function labParams() {
  return {
    blur_sigma: parseFloat(els.sBlur.value),
    down: parseInt(els.segDown.querySelector(".is-active").dataset.v, 10),
    photons: photonsFromSlider(parseInt(els.sPhotons.value, 10)),
    gauss_sigma: parseFloat(els.sGauss.value),
    scan_amp: parseFloat(els.sScan.value),
    jpeg_q: jpegFromSlider(parseInt(els.sJpeg.value, 10)),
  };
}

function syncLabOutputs() {
  const p = labParams();
  els.oBlur.textContent = p.blur_sigma > 0 ? `${p.blur_sigma.toFixed(1)} px` : "off";
  els.oDown.textContent = `${p.down}×`;
  els.oPhotons.textContent = p.photons > 0 ? `${p.photons} e⁻/px` : "off";
  els.oGauss.textContent = p.gauss_sigma > 0 ? `σ ${p.gauss_sigma.toFixed(3)}` : "off";
  els.oScan.textContent = p.scan_amp > 0 ? p.scan_amp.toFixed(3) : "off";
  els.oJpeg.textContent = p.jpeg_q > 0 ? `q ${p.jpeg_q}` : "off";
}

function applyPreset(name) {
  const p = PRESETS[name];
  els.sBlur.value = p.blur;
  els.sPhotons.value = p.photons;
  els.sGauss.value = p.gauss;
  els.sScan.value = p.scan;
  els.sJpeg.value = p.jpeg;
  els.segDown.querySelectorAll("button").forEach((b) =>
    b.classList.toggle("is-active", parseInt(b.dataset.v, 10) === p.down));
  els.presetRow.querySelectorAll(".preset").forEach((b) =>
    b.classList.toggle("is-active", b.dataset.preset === name));
  syncLabOutputs();
}

function markCustomPreset() {
  els.presetRow.querySelectorAll(".preset").forEach((b) => b.classList.remove("is-active"));
  syncLabOutputs();
}

/* ------------------------------------------------------------------ viewer */

const ctx = els.canvas.getContext("2d");
let dpr = window.devicePixelRatio || 1;

function canvasSize() {
  const r = els.viewer.getBoundingClientRect();
  return { w: r.width, h: r.height };
}

function resizeCanvas() {
  dpr = window.devicePixelRatio || 1;
  const { w, h } = canvasSize();
  els.canvas.width = Math.round(w * dpr);
  els.canvas.height = Math.round(h * dpr);
  draw();
}

function contentImage() {
  return state.restored ? state.restored.img : state.input ? state.input.img : null;
}

function baseScale() {
  const img = contentImage();
  if (!img) return 1;
  const { w, h } = canvasSize();
  return Math.min(w / img.width, h / img.height) * 0.97;
}

function effScale() { return baseScale() * view.zoom; }

function imageRect() {
  const img = contentImage();
  const { w, h } = canvasSize();
  const s = effScale();
  const iw = img.width * s, ih = img.height * s;
  return { x: w / 2 + view.ox - iw / 2, y: h / 2 + view.oy - ih / 2, w: iw, h: ih };
}

function draw() {
  const { w, h } = canvasSize();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const img = contentImage();
  if (!img) { updateZoomLabel(); return; }

  const r = imageRect();
  const smooth = effScale() < 2;
  ctx.imageSmoothingEnabled = smooth;
  ctx.imageSmoothingQuality = "high";

  const a = state.input ? state.input.img : null;
  const b = state.restored ? state.restored.img : null;
  const showSplit = a && b && !view.holdInput;

  // frame shadow
  ctx.fillStyle = "rgba(0,0,0,0.45)";
  ctx.fillRect(r.x + 3, r.y + 4, r.w, r.h);

  if (showSplit) {
    const sx = r.x + r.w * view.split;
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x, r.y, Math.max(0, sx - r.x), r.h); ctx.clip();
    ctx.drawImage(a, r.x, r.y, r.w, r.h);
    ctx.restore();
    ctx.save();
    ctx.beginPath(); ctx.rect(sx, r.y, Math.max(0, r.x + r.w - sx), r.h); ctx.clip();
    ctx.drawImage(b, r.x, r.y, r.w, r.h);
    ctx.restore();

    // divider
    ctx.strokeStyle = "rgba(70,200,220,0.9)";
    ctx.lineWidth = 1.25;
    ctx.beginPath(); ctx.moveTo(sx, r.y); ctx.lineTo(sx, r.y + r.h); ctx.stroke();
    // handle
    const hy = r.y + r.h / 2;
    ctx.fillStyle = "#10141b";
    ctx.strokeStyle = "rgba(70,200,220,0.9)";
    ctx.beginPath(); ctx.arc(sx, hy, 11, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = "#e8edf4";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sx - 4.5, hy - 3.5); ctx.lineTo(sx - 7.5, hy); ctx.lineTo(sx - 4.5, hy + 3.5);
    ctx.moveTo(sx + 4.5, hy - 3.5); ctx.lineTo(sx + 7.5, hy); ctx.lineTo(sx + 4.5, hy + 3.5);
    ctx.stroke();
  } else {
    const single = view.holdInput && a ? a : (b || a);
    ctx.drawImage(single, r.x, r.y, r.w, r.h);
  }

  // hairline border around the frame
  ctx.strokeStyle = "rgba(46,57,71,0.9)";
  ctx.lineWidth = 1;
  ctx.strokeRect(r.x - 0.5, r.y - 0.5, r.w + 1, r.h + 1);

  updateZoomLabel();
  updateTags();
}

function updateZoomLabel() {
  const img = contentImage();
  els.zoomLabel.textContent = img ? `${Math.round(effScale() * 100)}%` : "fit";
}

function updateTags() {
  const hasA = !!state.input, hasB = !!state.restored;
  els.splitTags.hidden = !hasA;
  els.tagA.textContent = view.holdInput ? "INPUT · HELD" : "INPUT";
  els.tagA.style.display = hasA ? "" : "none";
  els.tagB.style.display = hasB && !view.holdInput ? "" : "none";
}

function resetView() {
  view.zoom = 1; view.ox = 0; view.oy = 0;
  draw();
}

function zoomAt(cx, cy, factor) {
  const img = contentImage();
  if (!img) return;
  const { w, h } = canvasSize();
  const prev = effScale();
  view.zoom = Math.min(Math.max(view.zoom * factor, 0.35), 40 / baseScale() * 0.5);
  const next = effScale();
  // keep the point under the cursor stationary
  const px = cx - w / 2 - view.ox, py = cy - h / 2 - view.oy;
  view.ox -= px * (next / prev - 1);
  view.oy -= py * (next / prev - 1);
  draw();
}

/* viewer interactions */
let pointer = null;

els.viewer.addEventListener("pointerdown", (e) => {
  const img = contentImage();
  if (!img) return;
  const rect = els.viewer.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top;
  const r = imageRect();
  const sx = r.x + r.w * view.split;
  const onSplit = state.restored && Math.abs(x - sx) < 12 && y > r.y && y < r.y + r.h;
  pointer = { x, y, mode: onSplit ? "split" : "pan" };
  els.viewer.setPointerCapture(e.pointerId);
  if (pointer.mode === "pan") els.viewer.classList.add("is-panning");
});

els.viewer.addEventListener("pointermove", (e) => {
  const rect = els.viewer.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top;
  if (!pointer) {
    if (state.restored) {
      const r = imageRect();
      const sx = r.x + r.w * view.split;
      els.viewer.classList.toggle("on-split",
        Math.abs(x - sx) < 12 && y > r.y && y < r.y + r.h);
    }
    return;
  }
  if (pointer.mode === "split") {
    const r = imageRect();
    view.split = Math.min(Math.max((x - r.x) / r.w, 0.02), 0.98);
  } else {
    view.ox += x - pointer.x;
    view.oy += y - pointer.y;
  }
  pointer.x = x; pointer.y = y;
  draw();
});

["pointerup", "pointercancel"].forEach((ev) =>
  els.viewer.addEventListener(ev, () => {
    pointer = null;
    els.viewer.classList.remove("is-panning");
  }));

els.viewer.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = els.viewer.getBoundingClientRect();
  zoomAt(e.clientX - rect.left, e.clientY - rect.top, Math.exp(-e.deltaY * 0.0016));
}, { passive: false });

els.viewer.addEventListener("dblclick", resetView);

$("zoom-in").addEventListener("click", () => {
  const { w, h } = canvasSize(); zoomAt(w / 2, h / 2, 1.3);
});
$("zoom-out").addEventListener("click", () => {
  const { w, h } = canvasSize(); zoomAt(w / 2, h / 2, 1 / 1.3);
});
$("zoom-fit").addEventListener("click", resetView);
$("zoom-100").addEventListener("click", () => {
  view.zoom = 1 / baseScale(); view.ox = 0; view.oy = 0; draw();
});

new ResizeObserver(resizeCanvas).observe(els.viewer);

/* ------------------------------------------------------------- histograms */

function luminanceHistogram(img, bins = 64) {
  const c = document.createElement("canvas");
  const maxSide = 256; // sample down for speed
  const s = Math.min(1, maxSide / Math.max(img.width, img.height));
  c.width = Math.max(1, Math.round(img.width * s));
  c.height = Math.max(1, Math.round(img.height * s));
  const cc = c.getContext("2d", { willReadFrequently: true });
  cc.drawImage(img, 0, 0, c.width, c.height);
  const data = cc.getImageData(0, 0, c.width, c.height).data;
  const hist = new Float32Array(bins);
  for (let i = 0; i < data.length; i += 4) {
    hist[Math.min(bins - 1, (data[i] * bins) >> 8)]++;
  }
  return hist;
}

function drawHistogram() {
  const hc = els.hist;
  const hctx = hc.getContext("2d");
  const W = hc.width, H = hc.height;
  hctx.clearRect(0, 0, W, H);
  if (!state.input) return;

  const histA = luminanceHistogram(state.input.img);
  const histB = state.restored ? luminanceHistogram(state.restored.img) : null;
  const norm = Math.max(
    Math.max(...histA),
    histB ? Math.max(...histB) : 0
  ) || 1;
  const bins = histA.length, bw = W / bins;
  const yOf = (v) => H - Math.sqrt(v / norm) * (H - 4);

  if (histB) {
    hctx.beginPath();
    hctx.moveTo(0, H);
    for (let i = 0; i < bins; i++) hctx.lineTo(i * bw + bw / 2, yOf(histB[i]));
    hctx.lineTo(W, H);
    hctx.closePath();
    hctx.fillStyle = "rgba(70,200,220,0.22)";
    hctx.fill();
    hctx.strokeStyle = "rgba(70,200,220,0.85)";
    hctx.lineWidth = 1.2;
    hctx.beginPath();
    for (let i = 0; i < bins; i++) {
      const x = i * bw + bw / 2, y = yOf(histB[i]);
      i === 0 ? hctx.moveTo(x, y) : hctx.lineTo(x, y);
    }
    hctx.stroke();
  }
  hctx.strokeStyle = "rgba(109,122,140,0.9)";
  hctx.lineWidth = 1;
  hctx.beginPath();
  for (let i = 0; i < bins; i++) {
    const x = i * bw + bw / 2, y = yOf(histA[i]);
    i === 0 ? hctx.moveTo(x, y) : hctx.lineTo(x, y);
  }
  hctx.stroke();
}

/* ------------------------------------------------------------ UI updates */

function setBusy(busy, label) {
  state.busy = busy;
  els.viewerLoading.hidden = !busy;
  if (busy) els.loadingText.textContent = label || "Working";
  els.restoreBtn.disabled = busy || !state.input;
  els.applyDegrade.disabled = busy || !state.input;
  els.pulse.className = "pulse " + (busy ? "busy" : "ok");
  els.stState.textContent = busy ? (label || "WORKING").toUpperCase() : "READY";
}

function setDelta(el, delta, digits, suffix) {
  if (delta == null || !isFinite(delta)) { el.hidden = true; return; }
  el.hidden = false;
  el.textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(digits)}${suffix}`;
  el.className = "delta " + (delta >= 0 ? "up" : "down");
}

function renderMetrics(m) {
  const inp = m ? m.input : null, out = m ? m.output : null;
  const gt = out && out.psnr != null;

  els.fidelityMode.textContent = gt ? "vs ground truth" : "no reference";
  els.fidelityMode.className = "badge " + (gt ? "" : "badge-dim");
  els.metricNote.style.display = gt ? "none" : "";

  els.mPsnr.textContent = gt ? fmt.db(out.psnr) : "—";
  els.mPsnrSub.textContent = gt ? `input ${fmt.db(inp.psnr)} dB` : "input —";
  setDelta(els.mPsnrDelta, gt ? out.psnr - inp.psnr : null, 1, " dB");

  els.mSsim.textContent = gt ? fmt.ssim(out.ssim) : "—";
  els.mSsimSub.textContent = gt ? `input ${fmt.ssim(inp.ssim)}` : "input —";
  setDelta(els.mSsimDelta, gt ? out.ssim - inp.ssim : null, 3, "");

  els.sigNoiseA.textContent = inp ? fmt.sigma(inp.noise_sigma) : "—";
  els.sigNoiseB.textContent = out ? fmt.sigma(out.noise_sigma) : "—";
  const corr = state.lastResponse ? state.lastResponse.correction_rms : null;
  els.sigCorr.textContent = corr != null ? `${(corr * 100).toFixed(1)}% RMS` : "—";
}

function renderRun(method, timing) {
  const names = { lithonet: "LithoNet v1", nlm: "Non-local means", bilateral: "Bilateral" };
  els.rdEngine.textContent = timing ? `${names[method] || method}${timing.ensemble ? " · HQ" : ""}` : "—";
  els.rdLatency.textContent = timing ? `${Math.round(timing.elapsed_ms)} ms` : "—";
  els.rdTiles.textContent = timing ? `${timing.tiles}` : "—";
  els.rdOutput.textContent = timing ? `${timing.width}×${timing.height}` : "—";
  els.rdDevice.textContent = timing ? timing.device.toUpperCase() : "—";
  els.stMid.textContent = timing
    ? `${timing.width}×${timing.height} · ${timing.tiles} tile${timing.tiles > 1 ? "s" : ""} · ${Math.round(timing.elapsed_ms)} ms`
    : (state.input ? `${state.input.img.width}×${state.input.img.height}` : "—");
}

/* --------------------------------------------------------------- loading */

async function setInput(blob, name, { asClean = false, fromLab = false } = {}) {
  const url = URL.createObjectURL(blob);
  try {
    const img = await loadImage(url);
    state.input = { blob, img, name };
    if (asClean) state.clean = { blob, name };
    if (!fromLab && !asClean) state.clean = null;
    state.restored = null;
    state.lastResponse = null;
    view.split = 0.5; view.holdInput = false;
    resetView();
    els.viewerEmpty.style.display = "none";
    renderMetrics(null);
    renderRun(null, null);
    drawHistogram();
    els.dlRestored.disabled = true;
    els.dlReport.disabled = true;
    els.restoreBtn.disabled = state.busy;
    els.applyDegrade.disabled = state.busy;
    els.stMid.textContent = `${img.width}×${img.height}`;
    updateTags();
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
}

async function loadSample(id, btn) {
  try {
    setBusy(true, "Loading frame");
    const res = await fetch(`/api/samples/${id}`);
    if (!res.ok) throw new Error("sample fetch failed");
    const blob = await res.blob();
    document.querySelectorAll(".sample").forEach((b) => b.classList.remove("is-active"));
    if (btn) btn.classList.add("is-active");
    await setInput(blob, `${id}.png`, { asClean: true });
    await applyDegradation(); // corrupt with current lab recipe
  } catch (err) {
    toast(`Could not load sample — ${err.message}`);
  } finally {
    setBusy(false);
  }
}

async function applyDegradation() {
  if (!state.input) return;
  if (!state.clean) state.clean = { blob: state.input.blob, name: state.input.name };
  try {
    setBusy(true, "Corrupting frame");
    const p = labParams();
    const fd = new FormData();
    fd.append("file", state.clean.blob, "clean.png");
    Object.entries(p).forEach(([k, v]) => fd.append(k, String(v)));
    fd.append("seed", String((Math.random() * 1e9) | 0));
    const res = await apiJson("/api/simulate", { method: "POST", body: fd });
    const blob = await dataUrlToBlob(res.image);
    await setInput(blob, "degraded.png", { fromLab: true });
    els.mPsnrSub.textContent = `input ${fmt.db(res.metrics.vs_clean.psnr)} dB`;
    els.mSsimSub.textContent = `input ${fmt.ssim(res.metrics.vs_clean.ssim)}`;
    els.fidelityMode.textContent = "ground truth ready";
    els.fidelityMode.className = "badge";
    els.metricNote.style.display = "none";
  } catch (err) {
    toast(`Degradation failed — ${err.message}`);
  } finally {
    setBusy(false);
  }
}

async function restore() {
  if (!state.input || state.busy) return;
  const method = els.method.value;
  const scale = parseInt(els.segScale.querySelector(".is-active").dataset.v, 10);
  const hq = els.hqToggle.getAttribute("aria-pressed") === "true";
  try {
    setBusy(true, "Restoring");
    const fd = new FormData();
    fd.append("file", state.input.blob, state.input.name || "input.png");
    if (state.clean) fd.append("reference", state.clean.blob, "reference.png");
    fd.append("method", method);
    fd.append("scale", String(scale));
    fd.append("ensemble", String(hq));
    const t0 = performance.now();
    const res = await apiJson("/api/restore", { method: "POST", body: fd });
    const img = await loadImage(res.restored);
    state.restored = { dataUrl: res.restored, img };
    state.lastResponse = res;
    view.holdInput = false;
    draw();
    renderMetrics(res.metrics);
    renderRun(res.method, res.timing);
    drawHistogram();
    els.dlRestored.disabled = false;
    els.dlReport.disabled = false;
    const rtt = Math.round(performance.now() - t0);
    els.stRight.textContent = `${els.method.selectedOptions[0].text.split(" ·")[0]} · ${scale}× · rtt ${rtt} ms`;
  } catch (err) {
    toast(`Restore failed — ${err.message}`);
  } finally {
    setBusy(false);
  }
}

/* --------------------------------------------------------------- exports */

function download(name, href) {
  const a = document.createElement("a");
  a.href = href; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
}

function exportReport() {
  if (!state.input || !state.restored) return;
  const a = state.input.img, b = state.restored.img;
  const iw = b.width, ih = b.height;
  const pad = 24, gap = 16, header = 64, footer = 56;
  const c = document.createElement("canvas");
  c.width = pad * 2 + iw * 2 + gap;
  c.height = header + ih + footer;
  const g = c.getContext("2d");

  g.fillStyle = "#0b0e13";
  g.fillRect(0, 0, c.width, c.height);

  g.fillStyle = "#e8edf4";
  g.font = "600 20px system-ui, sans-serif";
  g.fillText("LithoLens — restoration report", pad, 38);

  g.font = "500 12px ui-monospace, monospace";
  g.fillStyle = "#6d7a8c";
  const engine = els.rdEngine.textContent;
  g.fillText(`${new Date().toISOString().slice(0, 10)} · ${engine} · ${iw}×${ih}`,
    c.width - pad - g.measureText(`${new Date().toISOString().slice(0, 10)} · ${engine} · ${iw}×${ih}`).width, 38);

  g.imageSmoothingEnabled = false;
  g.drawImage(a, pad, header, iw, ih);
  g.drawImage(b, pad + iw + gap, header, iw, ih);

  g.strokeStyle = "#2e3947";
  g.strokeRect(pad - 0.5, header - 0.5, iw + 1, ih + 1);
  g.strokeRect(pad + iw + gap - 0.5, header - 0.5, iw + 1, ih + 1);

  g.font = "600 11px ui-monospace, monospace";
  g.fillStyle = "#a7b2c2";
  g.fillText("INPUT", pad, header - 8);
  g.fillStyle = "#46c8dc";
  g.fillText("RESTORED", pad + iw + gap, header - 8);

  g.font = "500 13px ui-monospace, monospace";
  g.fillStyle = "#a7b2c2";
  const m = state.lastResponse ? state.lastResponse.metrics : null;
  let line = "";
  if (m && m.output.psnr != null) {
    line = `PSNR ${fmt.db(m.input.psnr)} → ${fmt.db(m.output.psnr)} dB    SSIM ${fmt.ssim(m.input.ssim)} → ${fmt.ssim(m.output.ssim)}`;
  } else if (m) {
    line = `noise σ ${fmt.sigma(m.input.noise_sigma)} → ${fmt.sigma(m.output.noise_sigma)}    (no ground truth)`;
  }
  g.fillText(line, pad, header + ih + 34);

  download("litholens_report.png", c.toDataURL("image/png"));
}

els.dlRestored.addEventListener("click", () => {
  if (state.restored) download("litholens_restored.png", state.restored.dataUrl);
});
els.dlReport.addEventListener("click", exportReport);

/* ------------------------------------------------------------ file intake */

function acceptFiles(files) {
  if (!files || !files.length) return;
  const f = files[0];
  if (!/\.(png|jpe?g|bmp|tiff?)$/i.test(f.name) && !f.type.startsWith("image/")) {
    toast("Unsupported file — use PNG, JPEG, BMP or TIFF");
    return;
  }
  setInput(f, f.name).then(() => {
    document.querySelectorAll(".sample").forEach((b) => b.classList.remove("is-active"));
    toast("Frame loaded. Press R to restore — or corrupt it first in the lab.", "info");
  }).catch((e) => toast(`Could not read file — ${e.message}`));
}

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); }
});
els.fileInput.addEventListener("change", (e) => acceptFiles(e.target.files));

["dragenter", "dragover"].forEach((ev) =>
  document.addEventListener(ev, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("is-over");
  }));
["dragleave", "drop"].forEach((ev) =>
  document.addEventListener(ev, (e) => {
    e.preventDefault();
    if (ev === "drop") acceptFiles(e.dataTransfer.files);
    els.dropzone.classList.remove("is-over");
  }));

/* ----------------------------------------------------------- wire the UI */

els.presetRow.addEventListener("click", (e) => {
  const b = e.target.closest(".preset");
  if (b) applyPreset(b.dataset.preset);
});

[els.sBlur, els.sPhotons, els.sGauss, els.sScan, els.sJpeg].forEach((s) =>
  s.addEventListener("input", markCustomPreset));

els.segDown.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  els.segDown.querySelectorAll("button").forEach((x) => x.classList.remove("is-active"));
  b.classList.add("is-active");
  markCustomPreset();
});

els.segScale.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  els.segScale.querySelectorAll("button").forEach((x) => x.classList.remove("is-active"));
  b.classList.add("is-active");
});

els.hqToggle.addEventListener("click", () => {
  const on = els.hqToggle.getAttribute("aria-pressed") === "true";
  els.hqToggle.setAttribute("aria-pressed", String(!on));
});

els.applyDegrade.addEventListener("click", applyDegradation);
els.restoreBtn.addEventListener("click", restore);

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.key === "r" || e.key === "R") { e.preventDefault(); restore(); }
  if (e.code === "Space" && state.restored) {
    e.preventDefault();
    if (!view.holdInput) { view.holdInput = true; draw(); }
  }
});
document.addEventListener("keyup", (e) => {
  if (e.code === "Space" && view.holdInput) {
    view.holdInput = false; draw();
  }
});

/* ------------------------------------------------------------- bootstrap */

async function boot() {
  applyPreset("medium");
  resizeCanvas();
  renderRun(null, null);

  try {
    const h = await apiJson("/api/health");
    if (h.model_loaded) {
      els.modelDot.className = "dot ok";
      els.modelLabel.textContent = `LithoNet v1 · ${h.params_m}M · ${h.device.toUpperCase()}`;
      els.stRight.textContent = `LithoNet v1 · val ${h.val_psnr} dB`;
    } else {
      els.modelDot.className = "dot err";
      els.modelLabel.textContent = "weights missing";
      toast("Model weights not found — classical engines still available", "info");
    }
    els.pulse.className = "pulse ok";
    els.stState.textContent = "READY";
  } catch (err) {
    els.modelDot.className = "dot err";
    els.modelLabel.textContent = "offline";
    els.stState.textContent = "OFFLINE";
  }

  try {
    const samples = await apiJson("/api/samples");
    els.samples.innerHTML = "";
    samples.forEach((s) => {
      const b = document.createElement("button");
      b.className = "sample";
      b.type = "button";
      b.title = s.description;
      b.innerHTML = `<img src="/api/samples/${s.id}" alt="" loading="lazy">
                     <span class="sample-name">${s.name}</span>`;
      b.addEventListener("click", () => loadSample(s.id, b));
      els.samples.appendChild(b);
    });
  } catch (err) {
    els.samples.innerHTML = `<p class="block-note">Samples unavailable.</p>`;
  }
}

boot();
