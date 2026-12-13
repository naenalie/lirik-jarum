// Needle reader: finds the needle angle in a camera frame by scanning rays from the dial
// centre. A needle is dark along the whole ray; printed numbers and ticks are dark only on
// part of it, so each ray gets a robust score (mean of its least-dark samples).

export function makeCalibration({ cx, cy, x0, y0, xM, yM, vMax = 300 }) {
  const a0 = Math.atan2(y0 - cy, x0 - cx) * 180 / Math.PI;
  const aM = Math.atan2(yM - cy, xM - cx) * 180 / Math.PI;
  let sweep = ((aM - a0) % 360 + 360) % 360;   // clockwise span from 0-mark to max-mark
  if (vMax >= 250 && sweep < 200) sweep += 360; // the 300 mark sits past a full half turn
  const r = (Math.hypot(x0 - cx, y0 - cy) + Math.hypot(xM - cx, yM - cy)) / 2;
  return { cx, cy, r, a0, sweep, vMax };
}

function lumAt(data, w, h, x, y) {
  x -= 0.5; y -= 0.5; // pixel centres sit at +0.5
  const xi = Math.floor(x), yi = Math.floor(y);
  if (xi < 0 || yi < 0 || xi >= w - 1 || yi >= h - 1) return 255;
  const fx = x - xi, fy = y - yi;
  const L = (i) => 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  const i00 = (yi * w + xi) * 4, i10 = i00 + 4, i01 = i00 + w * 4, i11 = i01 + 4;
  return L(i00) * (1 - fx) * (1 - fy) + L(i10) * fx * (1 - fy) + L(i01) * (1 - fx) * fy + L(i11) * fx * fy;
}

const NR = 22;
function rayScore(img, cal, angDeg, tmp) {
  const a = angDeg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  for (let k = 0; k < NR; k++) {
    const rr = cal.r * (0.2 + 0.55 * k / (NR - 1));
    tmp[k] = 255 - lumAt(img.data, img.width, img.height, cal.cx + rr * c, cal.cy + rr * s);
  }
  tmp.sort((p, q) => p - q);
  let m = 0; const keep = Math.round(NR * 0.6);
  for (let k = 0; k < keep; k++) m += tmp[k];
  return m / keep;
}

export function pressureFromAngle(cal, ang) {
  let d = ((ang - cal.a0) % 360 + 360) % 360;
  if (d > cal.sweep + (360 - cal.sweep) / 2) d -= 360; // just below zero
  return (d / cal.sweep) * cal.vMax;
}

// prev: last result (for tracking). Returns { pressure, angle, conf, scan }.
export function readNeedle(img, cal, prev = null) {
  const tmp = new Float32Array(NR);
  const step = 0.5;
  let from, to;
  if (prev && prev.conf > 4) { from = prev.angle - 25; to = prev.angle + 25; }
  else { from = cal.a0 - 8; to = cal.a0 + cal.sweep + 8; }
  const n = Math.floor((to - from) / step) + 1;
  const scores = new Float32Array(n);
  let best = -1, bi = 0;
  for (let i = 0; i < n; i++) {
    scores[i] = rayScore(img, cal, from + i * step, tmp);
    if (scores[i] > best) { best = scores[i]; bi = i; }
  }
  // sub-step refine with a parabola through the peak and neighbours
  let off = 0;
  if (bi > 0 && bi < n - 1) {
    const l = scores[bi - 1], c = scores[bi], r = scores[bi + 1];
    const den = l - 2 * c + r;
    if (den < 0) off = Math.max(-0.5, Math.min(0.5, 0.5 * (l - r) / den));
  }
  const angle = from + (bi + off) * step;
  // confidence: how far the peak stands above the typical ray (robust z)
  const sorted = Array.from(scores).sort((p, q) => p - q);
  const med = sorted[Math.floor(n / 2)];
  const mad = sorted.map((v) => Math.abs(v - med)).sort((p, q) => p - q)[Math.floor(n / 2)] * 1.4826 + 1;
  const conf = (best - med) / mad;
  return { pressure: pressureFromAngle(cal, angle), angle, conf, scan: { from, step, scores } };
}
