// From a needle pressure trace to an oscillometric envelope and blood pressure estimates.

function movingMean(x, half) {
  const n = x.length, out = new Float64Array(n), cs = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) cs[i + 1] = cs[i] + x[i];
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - half), b = Math.min(n - 1, i + half);
    out[i] = (cs[b + 1] - cs[a]) / (b - a + 1);
  }
  return out;
}

// local linear fit over a window: follows the deflation ramp without bending into beats
function localLinear(t, x, halfSec) {
  const n = x.length, out = new Float64Array(n);
  let a = 0, b = 0;
  for (let i = 0; i < n; i++) {
    while (t[a] < t[i] - halfSec) a++;
    while (b < n - 1 && t[b + 1] <= t[i] + halfSec) b++;
    let st = 0, sx = 0, stt = 0, stx = 0; const m = b - a + 1;
    for (let k = a; k <= b; k++) { const tk = t[k] - t[i]; st += tk; sx += x[k]; stt += tk * tk; stx += tk * x[k]; }
    const den = m * stt - st * st;
    const slope = den > 1e-9 ? (m * stx - st * sx) / den : 0;
    out[i] = (sx - slope * st) / m;
  }
  return out;
}

export function analyse(t, p, opts = {}) {
  const n = t.length;
  if (n < 40) return { ok: false, reason: 'Rekaman terlalu pendek.' };
  const fps = (n - 1) / (t[n - 1] - t[0]);
  // deflation part: from the highest smoothed point onward
  const sm = movingMean(p, Math.max(1, Math.round(fps * 0.25)));
  let top = 0;
  for (let i = 1; i < n; i++) if (sm[i] > sm[top]) top = i;
  let endI = n - 1;
  const st = top + Math.round(fps * 0.6);
  if (st >= n - 20) return { ok: false, reason: 'Jarum belum turun. Buka katup pelan-pelan.' };
  const T = t.slice(st, endI + 1), P = p.slice(st, endI + 1);
  const trend = localLinear(T, P, 1.1);
  const osc = P.map((v, i) => v - trend[i]);
  // light smoothing to kill frame noise, keep beats (beats are 0.5-1.2 s long)
  const os = movingMean(osc, Math.max(1, Math.round(fps * 0.04)));
  // beat peaks: local maxima at least 0.33 s apart, then amplitude = peak - min before it
  // dominant beat period from autocorrelation of the high-passed wiggle (0.4-1.5 s), so needle
  // ringing and slow drift are not counted as beats. First strong peak wins (not a multiple).
  const lp = movingMean(os, Math.max(1, Math.round(fps * 0.3)));
  const hp = os.map((v, i) => v - lp[i]);
  const lags = [], rs = [];
  for (let lag = Math.round(fps * 0.4); lag <= Math.round(fps * 1.5); lag++) {
    let r = 0, e0 = 0, e1 = 0;
    for (let i = 0; i + lag < hp.length; i++) { r += hp[i] * hp[i + lag]; e0 += hp[i] * hp[i]; e1 += hp[i + lag] * hp[i + lag]; }
    lags.push(lag); rs.push(r / Math.sqrt(e0 * e1 + 1e-12));
  }
  const rMax = Math.max(...rs);
  let bestLag = lags[rs.indexOf(rMax)];
  for (let i = 1; i < rs.length - 1; i++) if (rs[i] >= rs[i - 1] && rs[i] >= rs[i + 1] && rs[i] > 0.6 * rMax) { bestLag = lags[i]; break; }
  const minGap = Math.max(2, Math.round(bestLag * 0.6));
  const peaks = [];
  for (let i = 2; i < os.length - 2; i++) {
    let isMax = true;
    for (let k = Math.max(0, i - minGap); k <= Math.min(os.length - 1, i + minGap); k++) if (os[k] > os[i]) { isMax = false; break; }
    if (isMax) peaks.push(i);
  }
  const beats = [];
  for (let j = 1; j < peaks.length; j++) {
    let lo = Infinity;
    for (let k = peaks[j - 1]; k <= peaks[j]; k++) lo = Math.min(lo, os[k]);
    beats.push({ t: T[peaks[j]], cuff: trend[peaks[j]], amp: os[peaks[j]] - lo });
  }
  if (beats.length < 6) return { ok: false, reason: 'Getaran denyut tidak cukup terlihat.' };
  // envelope on a 1 mmHg grid (kernel smoothing over cuff pressure)
  const pMin = Math.ceil(Math.min(...beats.map((b) => b.cuff)));
  const pMax = Math.floor(Math.max(...beats.map((b) => b.cuff)));
  const grid = [], env = [];
  const bw = opts.bandwidth ?? 4;
  for (let q = pMin; q <= pMax; q++) {
    let ws = 0, s = 0;
    for (const b of beats) { const w = Math.exp(-0.5 * ((b.cuff - q) / bw) ** 2); ws += w; s += w * b.amp; }
    grid.push(q); env.push(ws > 1e-6 ? s / ws : 0);
  }
  let mi = 0;
  for (let i = 1; i < env.length; i++) if (env[i] > env[mi]) mi = i;
  const map = grid[mi], amax = env[mi];
  const ibi = [];
  for (let j = 1; j < beats.length; j++) ibi.push(beats[j].t - beats[j - 1].t);
  ibi.sort((a, b) => a - b);
  const hr = 60 / ibi[Math.floor(ibi.length / 2)];
  // no clear pulse (flat trace, cuff not on an arm, or only noise): refuse rather than guess
  if (!(amax >= 0.12) || !(hr >= 30 && hr <= 200)) return { ok: false, reason: 'Getaran denyut tidak terlihat jelas. Pastikan manset terpasang di lengan dan ponsel diam.' };
  // deflation rate over the useful range
  const k0 = 0, k1 = T.length - 1;
  const rate = (trend[k0] - trend[k1]) / (T[k1] - T[k0]);
  const res = { ok: true, beats, grid, env, map, amax, hr, rate, fps, trace: { T, P, trend: Array.from(trend), osc: Array.from(os) } };
  res.ratio = ratioMethod(res, opts.sysRatio ?? 0.55, opts.diaRatio ?? 0.75);
  res.features = features(res);
  return res;
}

function crossing(grid, env, from, dir, level) {
  for (let i = from; i >= 0 && i < env.length; i += dir) {
    if (env[i] < level) {
      const j = i - dir; // last point above
      const f = (env[j] - level) / (env[j] - env[i] || 1);
      return grid[j] + f * (grid[i] - grid[j]);
    }
  }
  return null; // envelope never fell that low on this side
}

export function ratioMethod(a, sr, dr) {
  const mi = a.grid.indexOf(a.map);
  const sys = crossing(a.grid, a.env, mi, +1, sr * a.amax);
  const dia = crossing(a.grid, a.env, mi, -1, dr * a.amax);
  return { sys, dia, map: a.map };
}

// 25 envelope samples around MAP (normalised) + MAP, heart rate, deflation rate
export const FEAT_N = 25;
export function features(a) {
  const f = [];
  for (let k = 0; k < FEAT_N; k++) {
    const q = a.map + (k - (FEAT_N - 1) / 2) * 4;
    let v = 0;
    if (q >= a.grid[0] && q <= a.grid[a.grid.length - 1]) {
      const i = Math.min(a.grid.length - 2, Math.floor(q - a.grid[0]));
      const fr = q - a.grid[i];
      v = (a.env[i] * (1 - fr) + a.env[i + 1] * fr) / a.amax;
    } else v = -0.2; // outside what was recorded
    f.push(v);
  }
  f.push(a.map / 100 - 1, a.hr / 100 - 0.8, a.rate / 4 - 0.8);
  return f;
}
