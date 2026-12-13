// node test/train.mjs  -> trains the network on simulated patients and writes model/net.json
import { writeFileSync } from 'node:fs';
import { makeExamples, fitRatios, ratioQuick } from '../src/dataset.js';
import { createNet, train, toJSON, predictBP } from '../src/nn.js';
const N = +(process.argv[2] ?? 4000);
let t0 = Date.now();
const trainEx = makeExamples(N, 101);
const testEx = makeExamples(800, 202);
console.log('examples', trainEx.length, testEx.length, 'in', (Date.now() - t0) / 1000, 's');
const ratios = fitRatios(trainEx);
console.log('best fixed ratios', ratios);
const net = createNet([trainEx[0].x.length, 24, 12, 2], 7);
t0 = Date.now();
train(net, trainEx.map((e) => e.x), trainEx.map((e) => e.y), { epochs: +(process.argv[3] ?? 150), lr: 0.002, onEpoch: (ep, l) => { if (ep % 25 === 0) console.log('epoch', ep, 'loss', l.toFixed(5)); } });
console.log('train time', (Date.now() - t0) / 1000, 's');
const stats = (errs) => {
  const m = errs.reduce((a, b) => a + b, 0) / errs.length;
  const sd = Math.sqrt(errs.reduce((a, b) => a + (b - m) ** 2, 0) / errs.length);
  const mae = errs.reduce((a, b) => a + Math.abs(b), 0) / errs.length;
  const w5 = errs.filter((e) => Math.abs(e) <= 5).length / errs.length;
  return { mean: +m.toFixed(2), sd: +sd.toFixed(2), mae: +mae.toFixed(2), within5: +(w5 * 100).toFixed(1) };
};
const er = { rs: [], rd: [], ns: [], nd: [] };
for (const { a, p } of testEx) {
  const r = ratioQuick(a, ratios.sr, ratios.dr);
  er.rs.push((r.sys ?? a.map + 60) - p.S); er.rd.push((r.dia ?? a.map - 60) - p.D);
  const nn = predictBP(net, a);
  er.ns.push(nn.sys - p.S); er.nd.push(nn.dia - p.D);
}
const evalRes = { n: testEx.length, ratio: { sys: stats(er.rs), dia: stats(er.rd) }, net: { sys: stats(er.ns), dia: stats(er.nd) } };
console.log(JSON.stringify(evalRes, null, 1));
writeFileSync(new URL('../model/net.json', import.meta.url), JSON.stringify({ net: toJSON(net), ratios: { sys: ratios.sr, dia: ratios.dr }, eval: evalRes, trainedOn: trainEx.length }));
