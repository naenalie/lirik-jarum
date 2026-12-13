// Builds training / test examples from simulated patients.
import { makeRng } from './rng.js';
import { randomPatient, simulateDeflation } from './sim.js';
import { analyse } from './osc.js';
import { SCALE } from './nn.js';

export function makeExamples(n, seed, onProgress) {
  const rng = makeRng(seed);
  const out = [];
  let tries = 0;
  while (out.length < n && tries < n * 2) {
    tries++;
    const p = randomPatient(rng);
    const s = simulateDeflation(p);
    // extra reading noise like the camera reader gives on a real phone (~0.15-0.4 mmHg)
    const nr = makeRng(p.seed + 1), sd = 0.1 + 0.3 * nr.next();
    const needle = s.needle.map((v) => v + nr.gauss() * sd);
    const a = analyse(s.t, needle);
    if (!a.ok) continue;
    out.push({ p, a, x: a.features, y: [(p.S - a.map) / SCALE, (a.map - p.D) / SCALE] });
    if (onProgress && out.length % 50 === 0) onProgress(out.length / n);
  }
  return out;
}

// best fixed ratios for this simulated population (fair baseline for the network)
export function fitRatios(ex) {
  let best = null;
  for (let sr = 0.3; sr <= 0.85; sr += 0.025) for (let dr = 0.5; dr <= 0.95; dr += 0.025) {
    let e = 0, cnt = 0;
    for (const { a, p } of ex) {
      const r = ratioQuick(a, sr, dr);
      if (r.sys == null || r.dia == null) { e += 400; cnt++; continue; }
      e += Math.abs(r.sys - p.S) + Math.abs(r.dia - p.D); cnt++;
    }
    if (!best || e / cnt < best.err) best = { sr: +sr.toFixed(3), dr: +dr.toFixed(3), err: e / cnt };
  }
  return best;
}

function ratioQuick(a, sr, dr) {
  const mi = a.grid.indexOf(a.map);
  const cross = (dir, lvl) => {
    for (let i = mi; i >= 0 && i < a.env.length; i += dir) if (a.env[i] < lvl) {
      const j = i - dir, f = (a.env[j] - lvl) / (a.env[j] - a.env[i] || 1);
      return a.grid[j] + f * (a.grid[i] - a.grid[j]);
    }
    return null;
  };
  return { sys: cross(1, sr * a.amax), dia: cross(-1, dr * a.amax) };
}
export { ratioQuick };
