import { makeRng } from './rng.js?v=2';
import { randomPatient, simulateDeflation } from './sim.js?v=2';
import { renderDial, renderFrame, angleFor } from './gauge.js?v=2';
import { makeCalibration, readNeedle } from './vision.js?v=2';
import { analyse, ratioMethod } from './osc.js?v=2';
import { fromJSON, predictBP, createNet, train, toJSON } from './nn.js?v=2';
import { makeExamples, fitRatios, ratioQuick } from './dataset.js?v=2';

const $ = (id) => document.getElementById(id);
const view = $('view'), vctx = view.getContext('2d', { willReadFrequently: true });
const strip = $('strip'), sctx = strip.getContext('2d');
const nf = (v, d = 0) => (v == null || !isFinite(v) ? '-' : v.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }));
const INK = '#1d1b18', MUTED = '#6b655c', ACC = '#b8322a', LINE = 'rgba(29,27,24,0.16)';

let model = null, net = null;
fetch('model/net.json?v=2').then((r) => r.json()).then((m) => { model = m; net = fromJSON(m.net); showEval(m.eval); });

let mode = null;           // 'demo' | 'cam' | 'video'
let run = null;            // current recording
let cal = null, calPts = [];
let stopFlag = false;

function resetLive() {
  run = { t: [], p: [], conf: [], prev: null, t0: null };
  $('now').textContent = '-'; $('confTxt').textContent = '-'; $('confBar').style.width = '0';
  drawStrip();
}

// ---------- drawing helpers ----------
function drawOverlay(res) {
  if (!cal) return;
  vctx.save();
  vctx.lineWidth = 1;
  if (res && res.scan) { // scan fan: each ray's score as a short tick outside the needle area
    const { from, step, scores } = res.scan;
    let mx = 0, mn = Infinity;
    for (const s of scores) { if (s > mx) mx = s; if (s < mn) mn = s; }
    for (let i = 0; i < scores.length; i += 2) {
      const a = (from + i * step) * Math.PI / 180, k = (scores[i] - mn) / (mx - mn + 1e-6);
      const r1 = cal.r * 1.02, r2 = cal.r * (1.02 + 0.12 * k);
      vctx.strokeStyle = `rgba(245,241,232,${0.25 + 0.6 * k})`;
      vctx.beginPath(); vctx.moveTo(cal.cx + r1 * Math.cos(a), cal.cy + r1 * Math.sin(a));
      vctx.lineTo(cal.cx + r2 * Math.cos(a), cal.cy + r2 * Math.sin(a)); vctx.stroke();
    }
  }
  if (res) {
    const a = res.angle * Math.PI / 180;
    vctx.strokeStyle = ACC; vctx.lineWidth = 2;
    vctx.beginPath(); vctx.moveTo(cal.cx + cal.r * 0.2 * Math.cos(a), cal.cy + cal.r * 0.2 * Math.sin(a));
    vctx.lineTo(cal.cx + cal.r * 0.78 * Math.cos(a), cal.cy + cal.r * 0.78 * Math.sin(a)); vctx.stroke();
  }
  vctx.restore();
}

function drawCalPoints() {
  vctx.save();
  calPts.forEach((pt, i) => {
    vctx.strokeStyle = ACC; vctx.lineWidth = 2;
    vctx.beginPath(); vctx.arc(pt.x, pt.y, 7, 0, Math.PI * 2); vctx.stroke();
    vctx.fillStyle = ACC; vctx.font = '13px system-ui'; vctx.fillText(['tengah', '0', '300'][i], pt.x + 10, pt.y - 8);
  });
  vctx.restore();
}

function drawStrip() {
  const W = strip.width, H = strip.height;
  sctx.clearRect(0, 0, W, H);
  sctx.strokeStyle = LINE; sctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) { const y = 10 + k * (H - 20) / 4; sctx.beginPath(); sctx.moveTo(0, y); sctx.lineTo(W, y); sctx.stroke(); }
  if (!run || run.t.length < 2) return;
  const n = run.t.length, tEnd = run.t[n - 1], span = 10;
  let i0 = n - 1; while (i0 > 0 && run.t[i0 - 1] > tEnd - span) i0--;
  const X = (t) => W - (tEnd - t) / span * W;
  const pMax = Math.max(160, ...run.p.slice(i0)) + 10;
  const Y = (p) => H - 10 - (p / pMax) * (H - 20);
  sctx.strokeStyle = INK; sctx.lineWidth = 1.2; sctx.beginPath();
  for (let i = i0; i < n; i++) { const x = X(run.t[i]), y = Y(run.p[i]); i === i0 ? sctx.moveTo(x, y) : sctx.lineTo(x, y); }
  sctx.stroke();
  // live wiggle: value minus a 1.2 s moving average, magnified
  sctx.strokeStyle = ACC; sctx.lineWidth = 1.5; sctx.beginPath();
  let first = true;
  for (let i = i0; i < n; i++) {
    let s = 0, c = 0;
    for (let k = i; k >= 0 && run.t[k] > run.t[i] - 1.2; k--) { s += run.p[k]; c++; }
    const w = (run.p[i] - s / c) * 10;
    const y = H / 2 - w;
    const x = X(run.t[i]);
    first ? sctx.moveTo(x, y) : sctx.lineTo(x, y); first = false;
  }
  sctx.stroke();
  sctx.fillStyle = MUTED; sctx.font = '12px ui-monospace, monospace';
  sctx.fillText(`${Math.round(pMax)} mmHg`, 6, 22); sctx.fillText('10 detik terakhir', W - 120, H - 14);
}

function pushReading(t, res) {
  if (run.t0 === null) run.t0 = t;
  run.t.push(t - run.t0); run.p.push(res.pressure); run.conf.push(res.conf);
  run.prev = res;
  $('now').textContent = nf(res.pressure);
  const c = Math.max(0, Math.min(1, (res.conf - 2) / 18));
  $('confBar').style.width = `${Math.round(c * 100)}%`;
  $('confTxt').textContent = c > 0.6 ? 'tinggi' : c > 0.3 ? 'sedang' : 'rendah';
}

// ---------- demo: simulated patient rendered as a video ----------
let dial = null, demo = null;
function newPatient() {
  const rng = makeRng((Math.random() * 1e9) | 0);
  const p = randomPatient(rng);
  const rs = $('rateSel').value;
  if (rs !== 'acak') p.rate = +rs;
  demo = { p, sim: simulateDeflation(p), rng: makeRng(p.seed + 5) };
}

async function startDemo() {
  stopFlag = true; await new Promise((r) => setTimeout(r, 30)); stopFlag = false;
  stopCamera();
  mode = 'demo';
  $('demoControls').hidden = false; $('recControls').hidden = true; $('results').hidden = true;
  view.width = 360; view.height = 360;
  dial = dial || renderDial(360);
  const R = dial.R * 0.95, a0 = angleFor(0) * Math.PI / 180, aM = angleFor(300) * Math.PI / 180;
  cal = makeCalibration({ cx: dial.cx, cy: dial.cy, x0: dial.cx + R * Math.cos(a0), y0: dial.cy + R * Math.sin(a0), xM: dial.cx + R * Math.cos(aM), yM: dial.cy + R * Math.sin(aM) });
  calPts = [];
  newPatient();
  resetLive();
  $('hint').textContent = 'Pasien simulasi: manset dipompa, lalu dikempiskan. Garis merah adalah jarum yang ditemukan AI.';
  const { sim } = demo;
  let i = 0, wall0 = performance.now();
  const speed = () => +$('speed').value;
  let simT0 = 0, lastSpeed = speed();
  const step = () => {
    if (stopFlag || mode !== 'demo') return;
    if (speed() !== lastSpeed) { simT0 = sim.t[i] ?? 0; wall0 = performance.now(); lastSpeed = speed(); }
    const target = simT0 + (performance.now() - wall0) / 1000 * speed();
    let drew = false;
    while (i < sim.t.length && sim.t[i] <= target) {
      // camera shake: slow drift under a pixel
      const sh = { dx: 0.5 * Math.sin(sim.t[i] * 0.7), dy: 0.4 * Math.cos(sim.t[i] * 0.9), noise: 7 };
      const fr = renderFrame(dial, sim.needle[i], demo.rng, sh);
      const res = readNeedle(fr, cal, run.prev);
      pushReading(sim.t[i], res);
      if (sim.t[i] + 1 / sim.fps > target || i === sim.t.length - 1) { vctx.putImageData(new ImageData(fr.data, fr.width, fr.height), 0, 0); drawOverlay(res); drew = true; }
      i++;
    }
    if (drew) drawStrip();
    if (i < sim.t.length) requestAnimationFrame(step);
    else finish();
  };
  requestAnimationFrame(step);
}

// ---------- camera and uploaded video ----------
let stream = null;
const vid = $('vid');
const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });

function stopCamera() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  vid.pause();
}

function sizeFor(w, h) {
  const s = Math.min(1, 480 / Math.max(w, h));
  return [Math.round(w * s), Math.round(h * s)];
}

function grabFrame() {
  const [w, h] = sizeFor(vid.videoWidth, vid.videoHeight);
  if (view.width !== w || view.height !== h) { view.width = w; view.height = h; work.width = w; work.height = h; }
  wctx.drawImage(vid, 0, 0, w, h);
  return wctx.getImageData(0, 0, w, h);
}

function beginCalibration() {
  cal = null; calPts = [];
  $('btnRec').disabled = true;
  $('hint').textContent = 'Kalibrasi: ketuk titik tengah jarum (poros).';
}

view.addEventListener('click', (e) => {
  if (mode !== 'cam' && mode !== 'video') return;
  if (calPts.length >= 3) return;
  const r = view.getBoundingClientRect();
  calPts.push({ x: (e.clientX - r.left) * view.width / r.width, y: (e.clientY - r.top) * view.height / r.height });
  if (calPts.length === 1) $('hint').textContent = 'Sekarang ketuk angka 0 di skala.';
  if (calPts.length === 2) $('hint').textContent = 'Sekarang ketuk angka 300 di skala.';
  if (calPts.length === 3) {
    cal = makeCalibration({ cx: calPts[0].x, cy: calPts[0].y, x0: calPts[1].x, y0: calPts[1].y, xM: calPts[2].x, yM: calPts[2].y });
    $('btnRec').disabled = false;
    $('hint').textContent = mode === 'cam'
      ? 'Siap. Tekan Mulai rekam, pompa manset, lalu kempiskan pelan. Tekan Selesai saat jarum sudah di bawah diastolik.'
      : 'Siap. Tekan Mulai rekam untuk memutar dan membaca video.';
  }
  if (mode === 'video' || !recording) paintStill();
});

let recording = false;
function paintStill() {
  if (!vid.videoWidth) return;
  const img = grabFrame();
  vctx.putImageData(img, 0, 0);
  if (cal) drawOverlay(readNeedle(img, cal, null));
  drawCalPoints();
}

function loopPreview() {
  if (mode !== 'cam' || stopFlag) return;
  if (vid.readyState >= 2) {
    const img = grabFrame();
    vctx.putImageData(img, 0, 0);
    if (cal) {
      const res = readNeedle(img, cal, recording ? run.prev : null);
      if (recording) { pushReading(performance.now() / 1000, res); drawStrip(); autoStop(); }
      else $('now').textContent = nf(res.pressure);
      drawOverlay(res);
    }
    drawCalPoints();
  }
  requestAnimationFrame(loopPreview);
}

function autoStop() {
  const n = run.p.length;
  if (n < 60) return;
  const top = Math.max(...run.p);
  if (top > 100 && run.p[n - 1] < 25) stopRecording();
}

async function startCamera() {
  stopFlag = true; await new Promise((r) => setTimeout(r, 30)); stopFlag = false;
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (err) {
    $('hint').textContent = 'Kamera tidak bisa dibuka. Periksa izin kamera di peramban, atau unggah video.';
    return;
  }
  mode = 'cam';
  $('demoControls').hidden = true; $('recControls').hidden = false; $('results').hidden = true;
  vid.srcObject = stream; await vid.play();
  resetLive(); beginCalibration();
  requestAnimationFrame(loopPreview);
}

async function startVideo(file) {
  stopFlag = true; await new Promise((r) => setTimeout(r, 30)); stopFlag = false;
  stopCamera();
  mode = 'video';
  $('demoControls').hidden = true; $('recControls').hidden = false; $('results').hidden = true;
  vid.srcObject = null; vid.src = URL.createObjectURL(file);
  await new Promise((r) => { vid.onloadeddata = r; });
  vid.currentTime = 0;
  await new Promise((r) => { vid.onseeked = r; });
  resetLive(); beginCalibration(); paintStill();
}

function playVideoAnalysis() {
  recording = true; resetLive();
  $('btnStop').disabled = false; $('btnRec').disabled = true;
  vid.playbackRate = 1;
  const onFrame = (now, meta) => {
    if (!recording || mode !== 'video') return;
    const img = grabFrame();
    const res = readNeedle(img, cal, run.prev);
    pushReading(meta ? meta.mediaTime : vid.currentTime, res);
    vctx.putImageData(img, 0, 0); drawOverlay(res); drawStrip();
    if (vid.ended) { stopRecording(); return; }
    schedule();
  };
  const schedule = () => {
    if ('requestVideoFrameCallback' in vid) vid.requestVideoFrameCallback(onFrame);
    else requestAnimationFrame(() => onFrame(0, null));
  };
  vid.onended = () => { if (recording) stopRecording(); };
  vid.play(); schedule();
}

function stopRecording() {
  if (!recording) return;
  recording = false;
  $('btnStop').disabled = true; $('btnRec').disabled = false;
  if (mode === 'video') vid.pause();
  finish();
}

// ---------- results ----------
function finish() {
  const a = analyse(run.t, run.p);
  $('results').hidden = false;
  const truth = mode === 'demo' ? demo.sim.truth : null;
  $('truthRow').hidden = !truth;
  if (!a.ok) {
    ['nnS', 'nnD', 'raS', 'raD', 'rMap', 'rHr'].forEach((id) => { $(id).textContent = '-'; });
    $('rateMsg').textContent = a.reason; $('rateMsg').className = 'note bad';
    drawEnvelope(null);
    return;
  }
  const rr = model ? ratioQuick(a, model.ratios.sys, model.ratios.dia) : ratioMethod(a, 0.55, 0.75);
  const nn = net ? predictBP(net, a) : { sys: null, dia: null };
  $('nnS').textContent = nf(nn.sys); $('nnD').textContent = nf(nn.dia);
  $('raS').textContent = nf(rr.sys); $('raD').textContent = nf(rr.dia);
  $('rMap').textContent = nf(a.map); $('rHr').textContent = nf(a.hr);
  if (truth) { $('trS').textContent = nf(truth.sys); $('trD').textContent = nf(truth.dia); $('trM').textContent = nf(truth.map); $('trH').textContent = nf(truth.hr); }
  const rate = a.rate;
  let msg = `Laju kempis rata-rata ${nf(rate, 1)} mmHg per detik. `;
  let bad = false;
  if (rate > 3.5) { msg += 'Terlalu cepat: pedoman meminta 2 sampai 3 mmHg per detik. Dengan stetoskop, bunyi pertama bisa terlewat dan sistolik terbaca lebih rendah.'; bad = true; }
  else if (rate < 1.5) msg += 'Pelan sekali. Lengan pasien bisa kesemutan dan bacaan jadi lebih tinggi.';
  else msg += 'Sudah sesuai pedoman 2 sampai 3 mmHg per detik.';
  const per = rate * 60 / a.hr;
  msg += ` Itu sekitar ${nf(per, 1)} mmHg per denyut.`;
  $('rateMsg').textContent = msg; $('rateMsg').className = bad ? 'note bad' : 'note';
  lastResult = { a, nn };
  drawEnvelope(a, nn, truth);
}
let lastResult = null;

function drawEnvelope(a, nn, truth) {
  const c = $('envelope'), ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!a) return;
  const pad = 36;
  const lo = Math.floor((a.grid[0] - 5) / 10) * 10, hi = Math.ceil((a.grid[a.grid.length - 1] + 5) / 10) * 10;
  const amax = Math.max(...a.beats.map((b) => b.amp)) * 1.1;
  const X = (p) => pad + (p - lo) / (hi - lo) * (W - pad - 10);
  const Y = (v) => H - 28 - v / amax * (H - 48);
  ctx.strokeStyle = LINE; ctx.fillStyle = MUTED; ctx.font = '12px ui-monospace, monospace'; ctx.lineWidth = 1;
  for (let p = lo; p <= hi; p += 20) { ctx.beginPath(); ctx.moveTo(X(p), 10); ctx.lineTo(X(p), H - 28); ctx.stroke(); ctx.fillText(String(p), X(p) - 10, H - 10); }
  ctx.fillText('mmHg manset', W - 100, 22);
  ctx.fillStyle = INK;
  for (const b of a.beats) { ctx.beginPath(); ctx.arc(X(b.cuff), Y(b.amp), 2.5, 0, Math.PI * 2); ctx.fill(); }
  ctx.strokeStyle = INK; ctx.lineWidth = 1.5; ctx.beginPath();
  a.grid.forEach((p, i) => { i ? ctx.lineTo(X(p), Y(a.env[i])) : ctx.moveTo(X(p), Y(a.env[i])); }); ctx.stroke();
  const vline = (p, col, label, dash) => {
    if (p == null || !isFinite(p)) return;
    ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.setLineDash(dash || []); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(X(p), 12); ctx.lineTo(X(p), H - 28); ctx.stroke();
    ctx.font = '12px system-ui'; ctx.fillText(label, X(p) + 4, 24); ctx.restore();
  };
  if (truth) { vline(truth.sys, MUTED, '', [3, 3]); vline(truth.dia, MUTED, '', [3, 3]); }
  vline(nn.sys, ACC, 'sistolik'); vline(nn.dia, ACC, 'diastolik'); vline(a.map, INK, 'MAP');
}

$('cmp').addEventListener('submit', (e) => {
  e.preventDefault();
  const s = parseFloat($('earS').value), d = parseFloat($('earD').value);
  if (!lastResult || !isFinite(s) || !isFinite(d)) { $('cmpOut').textContent = 'Isi kedua angka setelah ada hasil.'; return; }
  const { nn } = lastResult;
  let t = `Selisih dengan perkiraan AI: sistolik ${nf(s - nn.sys)} mmHg, diastolik ${nf(d - nn.dia)} mmHg.`;
  if (s % 5 === 0 && d % 5 === 0) t += ' Kedua angkamu berakhiran 0 atau 5. Ini kebiasaan membulatkan yang umum; skala tensimeter bisa dibaca sampai 2 mmHg.';
  if (Math.abs(s - nn.sys) > 10) t += ' Selisih sistolik lebih dari 10 mmHg: cek lagi laju kempis dan posisi stetoskop.';
  $('cmpOut').textContent = t;
});

// ---------- evaluation + retraining in the browser ----------
function showEval(ev) {
  $('evN').textContent = nf(ev.n);
  $('evNs').textContent = `${nf(ev.net.sys.mae, 1)}`; $('evNd').textContent = `${nf(ev.net.dia.mae, 1)}`; $('evNw').textContent = `${nf(ev.net.sys.within5)}%`;
  $('evRs').textContent = `${nf(ev.ratio.sys.mae, 1)}`; $('evRd').textContent = `${nf(ev.ratio.dia.mae, 1)}`; $('evRw').textContent = `${nf(ev.ratio.sys.within5)}%`;
}

const pause = () => new Promise((r) => setTimeout(r, 0));
$('btnTrain').addEventListener('click', async () => {
  const btn = $('btnTrain'); btn.disabled = true;
  const msg = $('trainMsg'), lc = $('loss'); lc.hidden = false;
  const N = 600, M = 200;
  const ex = [];
  const rng = makeRng((Math.random() * 1e9) | 0);
  for (let k = 0; k < N + M; k += 20) {
    ex.push(...makeExamples(20, (rng.next() * 1e9) | 0));
    msg.textContent = `Membuat pasien simulasi: ${ex.length} dari ${N + M}`;
    await pause();
  }
  const tr = ex.slice(0, N), te = ex.slice(N);
  const ratios = fitRatios(tr);
  const fresh = createNet([tr[0].x.length, 24, 12, 2], (rng.next() * 1e6) | 0);
  const losses = [];
  const epochs = 60;
  for (let ep = 0; ep < epochs; ep++) {
    const h = train(fresh, tr.map((e) => e.x), tr.map((e) => e.y), { epochs: 1, lr: 0.003, seed: ep + 1 });
    losses.push(h[0]); drawLoss(losses, epochs);
    msg.textContent = `Melatih: putaran ${ep + 1} dari ${epochs}, galat ${nf(h[0], 4)}`;
    await pause();
  }
  const mae = (f) => te.reduce((s, e) => s + Math.abs(f(e)), 0) / te.length;
  const ns = mae((e) => predictBP(fresh, e.a).sys - e.p.S), nd = mae((e) => predictBP(fresh, e.a).dia - e.p.D);
  const rs = mae((e) => (ratioQuick(e.a, ratios.sr, ratios.dr).sys ?? e.a.map + 60) - e.p.S);
  const rd = mae((e) => (ratioQuick(e.a, ratios.sr, ratios.dr).dia ?? e.a.map - 60) - e.p.D);
  net = fresh; model = { ...model, ratios: { sys: ratios.sr, dia: ratios.dr } };
  msg.textContent = `Selesai. Pada ${M} pasien uji baru: jaringan saraf meleset ${nf(ns, 1)} / ${nf(nd, 1)} mmHg, rasio tetap ${nf(rs, 1)} / ${nf(rd, 1)} mmHg (sistolik / diastolik). Model baru ini dipakai sampai halaman dimuat ulang.`;
  btn.disabled = false;
  if (lastResult && mode) finish();
});

function drawLoss(l, total) {
  const c = $('loss'), ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const mx = Math.max(...l);
  ctx.strokeStyle = ACC; ctx.lineWidth = 1.5; ctx.beginPath();
  l.forEach((v, i) => { const x = 10 + i / (total - 1) * (W - 20), y = H - 10 - v / mx * (H - 20); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
  ctx.fillStyle = MUTED; ctx.font = '12px ui-monospace, monospace'; ctx.fillText('galat latihan', 14, 18);
}

// ---------- wiring ----------
$('btnDemo').addEventListener('click', startDemo);
$('btnNewPatient').addEventListener('click', startDemo);
$('btnCam').addEventListener('click', startCamera);
$('fileIn').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) startVideo(f); });
$('btnRec').addEventListener('click', () => {
  if (!cal) return;
  if (mode === 'video') playVideoAnalysis();
  else { recording = true; resetLive(); $('btnStop').disabled = false; $('btnRec').disabled = true; $('results').hidden = true; }
});
$('btnStop').addEventListener('click', stopRecording);
$('btnRecal').addEventListener('click', () => { beginCalibration(); if (mode === 'video') paintStill(); });

// first paint: an idle dial so the page is not empty
dial = renderDial(360);
vctx.putImageData(new ImageData(renderFrame(dial, 0, makeRng(1), {}).data, 360, 360), 0, 0);
drawStrip();
