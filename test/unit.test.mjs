// node --test test/  (no dependencies)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { makeRng } from '../src/rng.js';
import { randomPatient, simulateDeflation } from '../src/sim.js';
import { renderDial, renderFrame, angleFor } from '../src/gauge.js';
import { makeCalibration, readNeedle, pressureFromAngle } from '../src/vision.js';
import { analyse, ratioMethod, features, FEAT_N } from '../src/osc.js';
import { createNet, forward, train, toJSON, fromJSON, predictBP } from '../src/nn.js';

const dial = renderDial(360);
const R = dial.R * 0.95;
const rad = (p) => angleFor(p) * Math.PI / 180;
const exactCal = makeCalibration({
  cx: dial.cx, cy: dial.cy,
  x0: dial.cx + R * Math.cos(rad(0)), y0: dial.cy + R * Math.sin(rad(0)),
  xM: dial.cx + R * Math.cos(rad(300)), yM: dial.cy + R * Math.sin(rad(300)),
});

test('rng is deterministic', () => {
  const a = makeRng(5), b = makeRng(5);
  for (let i = 0; i < 10; i++) assert.equal(a.next(), b.next());
});

test('calibration maps the 0 and 300 marks back to 0 and 300 mmHg', () => {
  for (const p of [0, 120, 300]) assert.ok(Math.abs(pressureFromAngle(exactCal, angleFor(p)) - p) < 0.5, `p=${p}`);
});

test('needle reader averages under 0.25 mmHg on noisy, shaken frames', () => {
  const rng = makeRng(11);
  let worst = 0, sum = 0;
  for (let i = 0; i < 60; i++) {
    const p = rng.range(5, 290);
    const f = renderFrame(dial, p, rng, { noise: 9, dx: rng.range(-0.5, 0.5), dy: rng.range(-0.5, 0.5) });
    const r = readNeedle(f, exactCal, null);
    worst = Math.max(worst, Math.abs(r.pressure - p)); sum += Math.abs(r.pressure - p);
    assert.ok(r.conf > 4, 'confident reading');
  }
  assert.ok(sum / 60 < 0.25, `mean error ${sum / 60}`);
  assert.ok(worst < 0.6, `worst error ${worst}`);
});

test('oscillometric analysis finds heart rate and a MAP between D and S', () => {
  const rng = makeRng(3);
  for (let k = 0; k < 8; k++) {
    const p = randomPatient(rng);
    const s = simulateDeflation(p);
    const a = analyse(s.t, s.needle);
    assert.ok(a.ok, a.reason);
    assert.ok(Math.abs(a.hr - p.hr) < 0.15 * p.hr, `hr ${a.hr} vs ${p.hr}`);
    assert.ok(a.map > p.D && a.map < p.S, `map ${a.map} outside ${p.D}..${p.S}`);
    assert.equal(features(a).length, FEAT_N + 3);
  }
});

test('analysis refuses a flat trace instead of guessing', () => {
  const t = Array.from({ length: 300 }, (_, i) => i / 30);
  assert.equal(analyse(t, t.map(() => 0)).ok, false);
  // a cuff that deflates smoothly with no pulse at all
  assert.equal(analyse(t, t.map((x) => 180 - 3 * x)).ok, false);
});

test('network round-trips through JSON and can fit a toy target', () => {
  const net = createNet([2, 8, 1], 1);
  const X = [], Y = [];
  const rng = makeRng(2);
  for (let i = 0; i < 200; i++) { const x = [rng.range(-1, 1), rng.range(-1, 1)]; X.push(x); Y.push([0.5 * x[0] - 0.3 * x[1]]); }
  let last;
  for (let e = 0; e < 40; e++) last = train(net, X, Y, { epochs: 1, lr: 0.01, seed: e });
  const copy = fromJSON(toJSON(net));
  assert.ok(Math.abs(forward(copy, [0.2, -0.4])[0] - forward(net, [0.2, -0.4])[0]) < 1e-4);
  const err = X.reduce((s, x, i) => s + Math.abs(forward(net, x)[0] - Y[i][0]), 0) / X.length;
  assert.ok(err < 0.05, `toy error ${err}`);
});

test('shipped model beats the fixed-ratio baseline on fresh simulated patients', () => {
  const model = JSON.parse(readFileSync(new URL('../model/net.json', import.meta.url)));
  const net = fromJSON(model.net);
  const rng = makeRng(424242);
  let nn = 0, ra = 0, n = 0;
  for (let k = 0; k < 40; k++) {
    const p = randomPatient(rng);
    const a = analyse(...Object.values((({ t, needle }) => ({ t, needle }))(simulateDeflation(p))));
    if (!a.ok) continue;
    const pr = predictBP(net, a);
    const rr = ratioMethod(a, model.ratios.sys, model.ratios.dia);
    nn += Math.abs(pr.sys - p.S);
    ra += Math.abs((rr.sys ?? a.map + 60) - p.S);
    n++;
  }
  assert.ok(n >= 35);
  assert.ok(nn / n < 4, `net systolic MAE ${nn / n}`);
  assert.ok(nn < ra, `net ${nn / n} vs ratio ${ra / n}`);
});
