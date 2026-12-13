// Simulated patient + manual cuff deflation, as the needle of an aneroid gauge would show it.
//
// Model:
//  - Brachial pressure p_a(t) between diastolic D and systolic S with a pulse shape.
//  - Arterial volume under the cuff vs transmural pressure x = p_a - Pc is an asymmetric
//    sigmoid: steep collapse side (width c1) and a slower distension side (width c2).
//    Stiffer arteries (bigger c2) change the shape of the oscillation envelope, which is
//    why a fixed-ratio rule gets systolic and diastolic wrong for some people.
//  - Cuff pressure falls as the user opens the valve: roughly linear, with wobble.
//  - Needle = cuff pressure + gain * volume change, passed through a 2nd-order needle
//    mechanism (it has mass and damping), plus small tremor noise.
import { makeRng } from './rng.js';

export function pulseShape(phase) {
  // phase in [0,1): fast upstroke, decay, small dicrotic bump. Returns ~[0,1].
  const up = 0.14;
  if (phase < up) return Math.sin((Math.PI / 2) * (phase / up));
  const t = phase - up;
  const decay = Math.exp(-t / 0.32);
  const notch = 0.07 * Math.exp(-(((phase - 0.42) / 0.035) ** 2));
  const end = Math.exp(-(1 - up) / 0.32);
  return Math.max(0, (decay - end) / (1 - end) + notch);
}

// mean of pulseShape over a beat (for mean arterial pressure of the simulated waveform)
let _meanShape = null;
export function meanPulseShape() {
  if (_meanShape !== null) return _meanShape;
  let s = 0; const n = 2000;
  for (let i = 0; i < n; i++) s += pulseShape(i / n);
  _meanShape = s / n;
  return _meanShape;
}

export function arterialVolume(x, c1, c2) {
  // normalised lumen volume, 0 = collapsed, 1 = fully open
  return x >= 0 ? 1 - 0.5 * Math.exp(-x / c2) : 0.5 * Math.exp(x / c1);
}

export function randomPatient(rng) {
  const S = rng.range(95, 190);
  const pp = rng.range(28, Math.min(90, S - 45)); // pulse pressure
  const D = S - pp;
  return {
    S, D,
    hr: rng.range(52, 115),
    c1: rng.range(2.5, 9),          // collapse side width (mmHg)
    c2: rng.range(6, 32),           // distension side width; bigger = stiffer, older artery
    ampMax: rng.range(1.4, 4.2),    // largest needle wiggle in mmHg
    rate: rng.range(1.6, 5.5),      // deflation speed mmHg/s
    tremor: rng.range(0.05, 0.35),  // hand/bulb noise mmHg
    seed: Math.floor(rng.next() * 1e9),
  };
}

export function patientMAP(p) {
  return p.D + (p.S - p.D) * meanPulseShape();
}

// Simulate the needle reading sampled at fps. Returns { t, needle, cuff, truth }.
export function simulateDeflation(p, opts = {}) {
  const fps = opts.fps ?? 30;
  const rng = makeRng(p.seed ?? 7);
  const start = opts.start ?? Math.min(280, p.S + rng.range(22, 40));
  const end = opts.end ?? Math.max(15, p.D - 30);
  const inflate = opts.inflateSeconds ?? 2.0; // needle climbs before deflation
  const dt = 0.001;
  // gain chosen so the largest peak-to-peak wiggle is about ampMax
  let best = 0;
  for (let pc = end; pc <= start; pc += 0.5) {
    const a = arterialVolume(p.S - pc, p.c1, p.c2) - arterialVolume(p.D - pc, p.c1, p.c2);
    if (a > best) best = a;
  }
  const gain = p.ampMax / best;
  const beat = 60 / p.hr;
  // needle mechanism: natural frequency ~9 Hz, damping 0.55
  const wn = 2 * Math.PI * 9, zeta = 0.55;
  let y = 0, v = 0; // needle position (mmHg) and velocity
  let cuff = 0;
  let phase0 = rng.next();
  let rateNow = p.rate;
  let hrJit = 0, wob = 0;
  const t = [], needle = [], cuffArr = [];
  let nextFrame = 0;
  let tt = 0;
  let deflating = false, done = false, tailT = 0;
  let vol0 = null;
  while (!done) {
    // cuff pressure path
    if (tt < inflate) {
      cuff = start * Math.min(1, (tt / inflate) ** 0.8);
    } else {
      deflating = true;
      // valve wobble: slow random drift of the opening (Ornstein-Uhlenbeck), and tiny beat-to-beat jitter
      wob += (-wob / 1.5) * dt + 0.12 * Math.sqrt(dt) * rng.gauss();
      rateNow = Math.max(0.8, p.rate * (1 + wob));
      hrJit += (-hrJit / 2) * dt + 0.01 * Math.sqrt(dt) * rng.gauss();
      cuff -= rateNow * dt * (0.75 + 0.25 * cuff / start);
      if (cuff <= end) { tailT += dt; if (tailT > 1.0) done = true; cuff = Math.max(cuff, end); }
    }
    const ph = (phase0 + tt / (beat * (1 + hrJit))) % 1;
    const pa = p.D + (p.S - p.D) * pulseShape(ph);
    const vol = arterialVolume(pa - cuff, p.c1, p.c2);
    if (vol0 === null) vol0 = vol;
    // the cuff only feels volume changes while it is sealed on the arm
    const target = cuff + gain * (vol - 0.5) + p.tremor * 0.15 * rng.gauss();
    const acc = wn * wn * (target - y) - 2 * zeta * wn * v;
    v += acc * dt; y += v * dt;
    if (tt >= nextFrame) {
      t.push(tt); needle.push(y + p.tremor * 0.4 * rng.gauss()); cuffArr.push(cuff);
      nextFrame += 1 / fps;
    }
    tt += dt;
    if (tt > 200) done = true;
  }
  return {
    t, needle, cuff: cuffArr, fps, inflate,
    truth: { sys: p.S, dia: p.D, map: patientMAP(p), hr: p.hr, rate: p.rate },
  };
}
