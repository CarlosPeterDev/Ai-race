import { ActorCritic, makeLayout, initTheta } from '../src/rl/policy';
import { RNG } from '../src/core/util';
const D = 9, lay = makeLayout(D, [12, 10]);
const th = initTheta(lay, 5, -0.5);
const rng = new RNG(2);
for (let i = 0; i < th.length; i++) th[i] += rng.normal() * 0.15; // make everything non-trivial
const n = 7;
const X = new Float32Array(n * D).map(() => rng.normal());
const A = new Float32Array(n * 2).map(() => rng.normal() * 0.8);
const LP = new Float32Array(n).map(() => -2 + rng.normal() * 0.2);
const ADV = new Float32Array(n).map(() => rng.normal());
const RET = new Float32Array(n).map(() => rng.normal());
const h = { clip: 50, entropy: 0.01, vf: 0.5 }; // huge clip => smooth objective
const net = new ActorCritic(lay, th);
const loss = (t: Float32Array) => {
  net.setTheta(t); let L = 0;
  for (let i = 0; i < n; i++) {
    const mu = net.act(X, i * D); let logp = 0, ent = 0;
    for (let k = 0; k < 2; k++) { const ls = t[lay.logStdOff + k], sd = Math.exp(ls), e = (A[i * 2 + k] - mu[k]) / sd; logp += -0.5 * e * e - ls - 0.5 * Math.log(2 * Math.PI); ent += ls + 0.5 + 0.5 * Math.log(2 * Math.PI); }
    const ratio = Math.exp(logp - LP[i]); const v = net.value(X, i * D);
    L += (-ratio * ADV[i] + h.vf * 0.5 * (v - RET[i]) ** 2 - h.entropy * ent) / n;
  }
  return L;
};
const g = new Float32Array(th.length), st = new Float64Array(5);
net.setTheta(th);
for (let i = 0; i < n; i++) net.ppoSample(g, X, i * D, A, i * 2, LP[i], ADV[i], RET[i], h, 1 / n, st);
let maxRel = 0, worst = -1;
const idxs = Array.from({ length: th.length }, (_, i) => i).filter((i) => i % 3 === 0 || i >= lay.logStdOff && i < lay.logStdOff + 2);
for (const i of idxs) {
  const e = 1e-3; const t1 = Float32Array.from(th), t2 = Float32Array.from(th);
  t1[i] += e; t2[i] -= e;
  const num = (loss(t1) - loss(t2)) / (2 * e);
  const rel = Math.abs(num - g[i]) / Math.max(1e-3, Math.abs(num) + Math.abs(g[i]));
  if (rel > maxRel) { maxRel = rel; worst = i; }
}
{ const i = worst; const e = 1e-3; const t1 = Float32Array.from(th), t2 = Float32Array.from(th); t1[i] += e; t2[i] -= e; console.log("worst param: analytic", g[i].toExponential(3), "numeric", ((loss(t1) - loss(t2)) / (2 * e)).toExponential(3)); }
console.log(`checked ${idxs.length} params, max relative error ${maxRel.toExponential(2)} at ${worst}`);
console.log(maxRel < 2e-2 ? 'PASS gradient matches finite differences' : 'FAIL gradient mismatch');
process.exit(maxRel < 2e-2 ? 0 : 1);
