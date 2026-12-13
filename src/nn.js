// Tiny multilayer perceptron (tanh hidden layers, linear output) with Adam, written out
// by hand so it runs the same in node and in the browser with no library.
import { makeRng } from './rng.js';

export function createNet(sizes, seed = 1) {
  const rng = makeRng(seed);
  const layers = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const nin = sizes[l], nout = sizes[l + 1];
    const W = new Float64Array(nin * nout), b = new Float64Array(nout);
    const sc = Math.sqrt(1 / nin);
    for (let i = 0; i < W.length; i++) W[i] = rng.gauss() * sc;
    layers.push({ nin, nout, W, b });
  }
  return { sizes, layers };
}

export function forward(net, x, keep = false) {
  let a = Float64Array.from(x);
  const acts = keep ? [a] : null;
  net.layers.forEach((L, li) => {
    const z = new Float64Array(L.nout);
    for (let j = 0; j < L.nout; j++) {
      let s = L.b[j];
      for (let i = 0; i < L.nin; i++) s += L.W[j * L.nin + i] * a[i];
      z[j] = li < net.layers.length - 1 ? Math.tanh(s) : s;
    }
    a = z;
    if (keep) acts.push(a);
  });
  return keep ? acts : a;
}

export function train(net, X, Y, opts = {}) {
  const epochs = opts.epochs ?? 200, lr = opts.lr ?? 0.003, batch = opts.batch ?? 32, l2 = opts.l2 ?? 1e-5;
  const rng = makeRng(opts.seed ?? 3);
  const m = net.layers.map((L) => ({ W: new Float64Array(L.W.length), b: new Float64Array(L.b.length) }));
  const v = net.layers.map((L) => ({ W: new Float64Array(L.W.length), b: new Float64Array(L.b.length) }));
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  let step = 0;
  const idx = X.map((_, i) => i);
  const history = [];
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rng.next() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    let lossSum = 0;
    for (let s0 = 0; s0 < idx.length; s0 += batch) {
      const gW = net.layers.map((L) => new Float64Array(L.W.length));
      const gb = net.layers.map((L) => new Float64Array(L.b.length));
      const bs = Math.min(batch, idx.length - s0);
      for (let k = 0; k < bs; k++) {
        const n = idx[s0 + k];
        const acts = forward(net, X[n], true);
        const out = acts[acts.length - 1];
        let delta = new Float64Array(out.length);
        for (let j = 0; j < out.length; j++) { const e = out[j] - Y[n][j]; delta[j] = 2 * e / out.length; lossSum += e * e / out.length; }
        for (let l = net.layers.length - 1; l >= 0; l--) {
          const L = net.layers[l], ain = acts[l];
          for (let j = 0; j < L.nout; j++) {
            gb[l][j] += delta[j];
            for (let i = 0; i < L.nin; i++) gW[l][j * L.nin + i] += delta[j] * ain[i];
          }
          if (l > 0) {
            const nd = new Float64Array(L.nin);
            for (let i = 0; i < L.nin; i++) {
              let s = 0;
              for (let j = 0; j < L.nout; j++) s += L.W[j * L.nin + i] * delta[j];
              nd[i] = s * (1 - ain[i] * ain[i]);
            }
            delta = nd;
          }
        }
      }
      step++;
      const c1 = 1 - b1 ** step, c2 = 1 - b2 ** step;
      net.layers.forEach((L, l) => {
        for (let i = 0; i < L.W.length; i++) {
          const g = gW[l][i] / bs + l2 * L.W[i];
          m[l].W[i] = b1 * m[l].W[i] + (1 - b1) * g; v[l].W[i] = b2 * v[l].W[i] + (1 - b2) * g * g;
          L.W[i] -= lr * (m[l].W[i] / c1) / (Math.sqrt(v[l].W[i] / c2) + eps);
        }
        for (let i = 0; i < L.b.length; i++) {
          const g = gb[l][i] / bs;
          m[l].b[i] = b1 * m[l].b[i] + (1 - b1) * g; v[l].b[i] = b2 * v[l].b[i] + (1 - b2) * g * g;
          L.b[i] -= lr * (m[l].b[i] / c1) / (Math.sqrt(v[l].b[i] / c2) + eps);
        }
      });
    }
    const loss = lossSum / idx.length;
    history.push(loss);
    if (opts.onEpoch && opts.onEpoch(ep, loss) === false) break;
  }
  return history;
}

export function toJSON(net) {
  return { sizes: net.sizes, layers: net.layers.map((L) => ({ W: Array.from(L.W, (x) => +x.toFixed(6)), b: Array.from(L.b, (x) => +x.toFixed(6)) })) };
}
export function fromJSON(j) {
  return { sizes: j.sizes, layers: j.layers.map((L, i) => ({ nin: j.sizes[i], nout: j.sizes[i + 1], W: Float64Array.from(L.W), b: Float64Array.from(L.b) })) };
}

// convenience: predict sys/dia from an analysis result (see osc.features)
export const SCALE = 40;
export function predictBP(net, a) {
  const y = forward(net, a.features);
  return { sys: a.map + y[0] * SCALE, dia: a.map - y[1] * SCALE };
}
