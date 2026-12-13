// Geometry of a standard 0-300 mmHg aneroid dial and a small software renderer used for
// the simulated "video" (so the same pixels can be tested in node and shown in the browser).
// Angles are screen angles in degrees: 0 = right, 90 = down (clockwise).
import { makeRng } from './rng.js';

export const DIAL = { a0: 120, sweep: 300, vMax: 300 };

export function angleFor(p, d = DIAL) { return d.a0 + (p / d.vMax) * d.sweep; }

const DIGITS = {
  '0': ['111', '101', '101', '101', '111'], '1': ['010', '110', '010', '010', '111'],
  '2': ['111', '001', '111', '100', '111'], '3': ['111', '001', '111', '001', '111'],
  '4': ['101', '101', '111', '001', '001'], '5': ['111', '100', '111', '001', '111'],
  '6': ['111', '100', '111', '101', '111'], '7': ['111', '001', '010', '010', '010'],
  '8': ['111', '101', '111', '101', '111'], '9': ['111', '101', '111', '001', '111'],
};

function blendPx(buf, w, x, y, r, g, b, a) {
  if (x < 0 || y < 0 || x >= w || y * w + x >= buf.length / 4) return;
  const i = (y * w + x) * 4;
  buf[i] = buf[i] * (1 - a) + r * a;
  buf[i + 1] = buf[i + 1] * (1 - a) + g * a;
  buf[i + 2] = buf[i + 2] * (1 - a) + b * a;
}

function drawSegment(buf, w, h, x1, y1, x2, y2, width, col) {
  const minX = Math.max(0, Math.floor(Math.min(x1, x2) - width - 1));
  const maxX = Math.min(w - 1, Math.ceil(Math.max(x1, x2) + width + 1));
  const minY = Math.max(0, Math.floor(Math.min(y1, y2) - width - 1));
  const maxY = Math.min(h - 1, Math.ceil(Math.max(y1, y2) + width + 1));
  const dx = x2 - x1, dy = y2 - y1, L2 = dx * dx + dy * dy || 1;
  for (let y = minY; y <= maxY; y++) for (let x = minX; x <= maxX; x++) {
    const px = x + 0.5, py = y + 0.5;
    let t = ((px - x1) * dx + (py - y1) * dy) / L2;
    t = Math.max(0, Math.min(1, t));
    const d = Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
    const cov = Math.max(0, Math.min(1, width / 2 + 0.5 - d));
    if (cov > 0) blendPx(buf, w, x, y, col[0], col[1], col[2], cov);
  }
}

function fillCircle(buf, w, h, cx, cy, r, col, ring = 0) {
  for (let y = Math.max(0, Math.floor(cy - r - 1)); y <= Math.min(h - 1, Math.ceil(cy + r + 1)); y++)
    for (let x = Math.max(0, Math.floor(cx - r - 1)); x <= Math.min(w - 1, Math.ceil(cx + r + 1)); x++) {
      const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      let cov = Math.max(0, Math.min(1, r + 0.5 - d));
      if (ring) cov *= Math.max(0, Math.min(1, d - (r - ring) + 0.5));
      if (cov > 0) blendPx(buf, w, x, y, col[0], col[1], col[2], cov);
    }
}

function drawText(buf, w, h, text, cx, cy, scale, col) {
  const cw = 3 * scale, gap = scale;
  const total = text.length * cw + (text.length - 1) * gap;
  let x0 = Math.round(cx - total / 2), y0 = Math.round(cy - 2.5 * scale);
  for (const ch of text) {
    const g = DIGITS[ch];
    for (let r = 0; r < 5; r++) for (let c = 0; c < 3; c++) if (g[r][c] === '1')
      for (let yy = 0; yy < scale; yy++) for (let xx = 0; xx < scale; xx++)
        blendPx(buf, w, x0 + c * scale + xx, y0 + r * scale + yy, col[0], col[1], col[2], 1);
    x0 += cw + gap;
  }
}

// Static dial picture (no needle). size = canvas size in px.
export function renderDial(size = 360) {
  const w = size, h = size;
  const buf = new Uint8ClampedArray(w * h * 4);
  const rng = makeRng(11);
  for (let i = 0; i < w * h; i++) { // fabric-ish background (the cuff/arm)
    const n = rng.gauss() * 6;
    buf[i * 4] = 176 + n; buf[i * 4 + 1] = 150 + n; buf[i * 4 + 2] = 120 + n; buf[i * 4 + 3] = 255;
  }
  const cx = w / 2, cy = h / 2, R = size * 0.44;
  fillCircle(buf, w, h, cx, cy, R + 7, [40, 40, 44]);
  fillCircle(buf, w, h, cx, cy, R, [244, 242, 234]);
  for (let p = 0; p <= 300; p += 2) {
    const a = angleFor(p) * Math.PI / 180, major = p % 10 === 0;
    const r1 = R * (major ? 0.8 : 0.87), r2 = R * 0.95;
    drawSegment(buf, w, h, cx + r1 * Math.cos(a), cy + r1 * Math.sin(a), cx + r2 * Math.cos(a), cy + r2 * Math.sin(a),
      major ? 2.2 : 1.1, [30, 30, 34]);
  }
  for (let p = 0; p <= 300; p += 20) {
    const a = angleFor(p) * Math.PI / 180, rr = R * 0.66;
    drawText(buf, w, h, String(p), cx + rr * Math.cos(a), cy + rr * Math.sin(a), Math.max(2, Math.round(size / 150)), [30, 30, 34]);
  }
  // mmHg label as a small dark bar block under the hub (stand-in for printed text)
  drawSegment(buf, w, h, cx - R * 0.14, cy + R * 0.36, cx + R * 0.14, cy + R * 0.36, 4, [90, 90, 96]);
  return { buf, w, h, cx, cy, R };
}

// One video frame: dial + needle at pressure p + glare + camera noise + small shake.
export function renderFrame(dial, p, rng, opts = {}) {
  const { w, h, R } = dial;
  const out = new Uint8ClampedArray(dial.buf);
  const shake = opts.shake ?? 0.6;
  const cx = dial.cx + (opts.dx ?? 0), cy = dial.cy + (opts.dy ?? 0);
  const a = angleFor(p) * Math.PI / 180;
  const col = [24, 24, 28];
  drawSegment(out, w, h, cx - 0.22 * R * Math.cos(a), cy - 0.22 * R * Math.sin(a),
    cx + 0.86 * R * Math.cos(a), cy + 0.86 * R * Math.sin(a), Math.max(2.2, R / 55), col);
  fillCircle(out, w, h, cx, cy, R * 0.07, [60, 60, 66]);
  // glare spot
  const gx = cx - R * 0.35, gy = cy - R * 0.45, gr = R * 0.32;
  for (let y = Math.floor(gy - gr); y < gy + gr; y++) for (let x = Math.floor(gx - gr); x < gx + gr; x++) {
    const d = Math.hypot(x - gx, y - gy) / gr;
    if (d < 1 && x >= 0 && y >= 0 && x < w && y < h) blendPx(out, w, x, y, 255, 255, 255, 0.35 * (1 - d * d) * (opts.glare ?? 1));
  }
  const noise = opts.noise ?? 7, gain = 1 + (opts.light ?? 0);
  for (let i = 0; i < w * h; i++) {
    const n = rng.gauss() * noise;
    out[i * 4] = out[i * 4] * gain + n; out[i * 4 + 1] = out[i * 4 + 1] * gain + n; out[i * 4 + 2] = out[i * 4 + 2] * gain + n;
  }
  return { data: out, width: w, height: h, shake };
}
