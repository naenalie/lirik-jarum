// End to end on simulated video: render every frame, read the needle from pixels, analyse, predict.
// node test/eval-video.mjs [patients]
import { readFileSync } from 'node:fs';
import { makeRng } from '../src/rng.js';
import { randomPatient, simulateDeflation } from '../src/sim.js';
import { renderDial, renderFrame, angleFor } from '../src/gauge.js';
import { makeCalibration, readNeedle } from '../src/vision.js';
import { analyse } from '../src/osc.js';
import { fromJSON, predictBP } from '../src/nn.js';
const model = JSON.parse(readFileSync(new URL('../model/net.json', import.meta.url)));
const net = fromJSON(model.net);
const N = +(process.argv[2] ?? 30);
const dial = renderDial(360);
const R = dial.R * 0.95, a0 = angleFor(0) * Math.PI / 180, aM = angleFor(300) * Math.PI / 180;
// calibration taps a little off on purpose (1.5 px), like a finger would be
const cal = makeCalibration({ cx: dial.cx + 1.5, cy: dial.cy - 1, x0: dial.cx + R * Math.cos(a0) + 1, y0: dial.cy + R * Math.sin(a0), xM: dial.cx + R * Math.cos(aM), yM: dial.cy + R * Math.sin(aM) - 1.5 });
const rng = makeRng(77);
const read = [], es = [], ed = [];
for (let k = 0; k < N; k++) {
  const p = randomPatient(rng); const s = simulateDeflation(p); const fr = makeRng(p.seed + 9);
  let prev = null; const P = [];
  s.t.forEach((t, i) => {
    const f = renderFrame(dial, s.needle[i], fr, { dx: 0.5 * Math.sin(t * 0.7), dy: 0.4 * Math.cos(t * 0.9), noise: 9 });
    const r = readNeedle(f, cal, prev); prev = r; P.push(r.pressure); read.push(r.pressure - s.needle[i]);
  });
  const a = analyse(s.t, P);
  if (!a.ok) { console.log('fail', a.reason); continue; }
  const nn = predictBP(net, a); es.push(nn.sys - p.S); ed.push(nn.dia - p.D);
}
const mae = (e) => e.reduce((x, y) => x + Math.abs(y), 0) / e.length;
const m = (e) => e.reduce((x, y) => x + y, 0) / e.length;
const sd = (e) => Math.sqrt(e.reduce((x, y) => x + (y - m(e)) ** 2, 0) / e.length);
console.log(JSON.stringify({ patients: N, frames: read.length, needleReadErr: { mean: +m(read).toFixed(2), sd: +sd(read).toFixed(2) }, net: { sysMAE: +mae(es).toFixed(2), diaMAE: +mae(ed).toFixed(2) } }));
