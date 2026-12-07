import { RNG } from '../core/util';
import { ACTION_DIM } from '../core/settings';

/**
 * Actor-critic multilayer perceptron with a single flat parameter vector `theta`
 * (so it can be shipped between workers, averaged, saved and loaded cheaply).
 *
 *   actor : obs -> h1 -> h2 ... -> mean(2)      (tanh hidden)
 *   critic: obs -> h1 -> h2 ... -> value(1)     (tanh hidden)
 *   logStd: 2 state independent parameters
 */
export interface Layout {
  obsDim: number;
  hidden: number[];
  actorSizes: number[];
  criticSizes: number[];
  actorW: number[];
  actorB: number[];
  criticW: number[];
  criticB: number[];
  logStdOff: number;
  actorEnd: number; // [0, actorEnd) is the actor MLP; logStd follows
  total: number;
}

export function makeLayout(obsDim: number, hidden: number[]): Layout {
  const actorSizes = [obsDim, ...hidden, ACTION_DIM];
  const criticSizes = [obsDim, ...hidden, 1];
  let off = 0;
  const lay = (sizes: number[]) => {
    const W: number[] = [];
    const B: number[] = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      W.push(off);
      off += sizes[l] * sizes[l + 1];
      B.push(off);
      off += sizes[l + 1];
    }
    return { W, B };
  };
  const a = lay(actorSizes);
  const actorEnd = off;
  const logStdOff = off;
  off += ACTION_DIM;
  const c = lay(criticSizes);
  return {
    obsDim,
    hidden,
    actorSizes,
    criticSizes,
    actorW: a.W,
    actorB: a.B,
    criticW: c.W,
    criticB: c.B,
    logStdOff,
    actorEnd: logStdOff + ACTION_DIM,
    total: off,
  };
}

export function initTheta(lay: Layout, seed: number, logStd0: number): Float32Array {
  const rng = new RNG(seed);
  const th = new Float32Array(lay.total);
  const fill = (sizes: number[], W: number[], outGain: number) => {
    for (let l = 0; l < sizes.length - 1; l++) {
      const gain = l === sizes.length - 2 ? outGain : 1.0;
      const sd = gain / Math.sqrt(sizes[l]);
      const n = sizes[l] * sizes[l + 1];
      for (let i = 0; i < n; i++) th[W[l] + i] = rng.normal() * sd;
    }
  };
  fill(lay.actorSizes, lay.actorW, 0.01);
  fill(lay.criticSizes, lay.criticW, 1.0);
  for (let k = 0; k < ACTION_DIM; k++) th[lay.logStdOff + k] = logStd0;
  return th;
}

/** Scratch buffers for one network evaluated on a single sample. */
class Scratch {
  a: Float32Array[]; // activations per layer (post-activation); a[0] = input
  d: Float32Array[]; // gradient wrt pre-activation per layer (index l -> layer l+1)
  constructor(sizes: number[]) {
    this.a = sizes.map((s) => new Float32Array(s));
    this.d = sizes.slice(1).map((s) => new Float32Array(s));
  }
}

function forward(th: Float32Array, sizes: number[], W: number[], B: number[], s: Scratch, x: ArrayLike<number>, xo = 0) {
  const a0 = s.a[0];
  for (let i = 0; i < a0.length; i++) a0[i] = x[xo + i];
  const L = sizes.length - 1;
  for (let l = 0; l < L; l++) {
    const inp = s.a[l];
    const out = s.a[l + 1];
    const nin = sizes[l];
    const nout = sizes[l + 1];
    const wo = W[l];
    const bo = B[l];
    const hidden = l < L - 1;
    for (let j = 0; j < nout; j++) {
      let z = th[bo + j];
      const row = wo + j * nin;
      for (let i = 0; i < nin; i++) z += th[row + i] * inp[i];
      out[j] = hidden ? Math.tanh(z) : z;
    }
  }
}

function backward(
  th: Float32Array,
  g: Float32Array,
  sizes: number[],
  W: number[],
  B: number[],
  s: Scratch,
  dOut: ArrayLike<number>,
) {
  const L = sizes.length - 1;
  const dl = s.d[L - 1];
  for (let j = 0; j < dl.length; j++) dl[j] = dOut[j];
  for (let l = L - 1; l >= 0; l--) {
    const nin = sizes[l];
    const nout = sizes[l + 1];
    const dz = s.d[l];
    const inp = s.a[l];
    const wo = W[l];
    const bo = B[l];
    const dprev = l > 0 ? s.d[l - 1] : null;
    if (dprev) dprev.fill(0);
    for (let j = 0; j < nout; j++) {
      const dj = dz[j];
      g[bo + j] += dj;
      const row = wo + j * nin;
      if (dprev) {
        for (let i = 0; i < nin; i++) {
          g[row + i] += dj * inp[i];
          dprev[i] += dj * th[row + i];
        }
      } else {
        for (let i = 0; i < nin; i++) g[row + i] += dj * inp[i];
      }
    }
    if (dprev) {
      const act = s.a[l]; // post-tanh activation of layer l (hidden)
      for (let i = 0; i < nin; i++) dprev[i] *= 1 - act[i] * act[i];
    }
  }
}

const LOG2PI = Math.log(2 * Math.PI);

export interface PPOHyper {
  clip: number;
  entropy: number;
  vf: number;
}

export class ActorCritic {
  lay: Layout;
  th: Float32Array;
  private sa: Scratch;
  private sc: Scratch;
  private dOutA = new Float32Array(ACTION_DIM);
  private dOutC = new Float32Array(1);
  mean = new Float32Array(ACTION_DIM);

  constructor(lay: Layout, th?: Float32Array) {
    this.lay = lay;
    this.th = th ?? new Float32Array(lay.total);
    this.sa = new Scratch(lay.actorSizes);
    this.sc = new Scratch(lay.criticSizes);
  }

  setTheta(th: Float32Array) {
    this.th = th;
  }

  /** Actor mean for one observation (written to this.mean). */
  act(x: ArrayLike<number>, xo = 0) {
    const l = this.lay;
    forward(this.th, l.actorSizes, l.actorW, l.actorB, this.sa, x, xo);
    const out = this.sa.a[this.sa.a.length - 1];
    for (let k = 0; k < ACTION_DIM; k++) this.mean[k] = out[k];
    return this.mean;
  }

  value(x: ArrayLike<number>, xo = 0): number {
    const l = this.lay;
    forward(this.th, l.criticSizes, l.criticW, l.criticB, this.sc, x, xo);
    return this.sc.a[this.sc.a.length - 1][0];
  }

  logStd(k: number): number {
    return this.th[this.lay.logStdOff + k];
  }

  /**
   * Accumulate the PPO gradient for one sample into g. Returns diagnostics
   * through the provided stats array: [policyLoss, valueLoss, entropy, kl, clipped].
   */
  ppoSample(
    g: Float32Array,
    x: ArrayLike<number>,
    xo: number,
    act: ArrayLike<number>,
    ao: number,
    logpOld: number,
    adv: number,
    ret: number,
    h: PPOHyper,
    invN: number,
    st: Float64Array,
  ) {
    const l = this.lay;
    const th = this.th;
    // actor forward
    forward(th, l.actorSizes, l.actorW, l.actorB, this.sa, x, xo);
    const mu = this.sa.a[this.sa.a.length - 1];
    let logp = 0;
    let ent = 0;
    const dMu = this.dOutA;
    const dLogStd = [0, 0];
    const z = [0, 0];
    for (let k = 0; k < ACTION_DIM; k++) {
      const ls = th[l.logStdOff + k];
      const sd = Math.exp(ls);
      const e = (act[ao + k] - mu[k]) / sd;
      z[k] = e;
      logp += -0.5 * e * e - ls - 0.5 * LOG2PI;
      ent += ls + 0.5 + 0.5 * LOG2PI;
    }
    const logr = Math.max(-20, Math.min(20, logp - logpOld));
    const ratio = Math.exp(logr);
    const clipped = (adv >= 0 && ratio > 1 + h.clip) || (adv < 0 && ratio < 1 - h.clip);
    const surr1 = ratio * adv;
    const surr2 = Math.max(1 - h.clip, Math.min(1 + h.clip, ratio)) * adv;
    const pl = -Math.min(surr1, surr2);
    // d(loss)/d(logp)
    const dLogp = clipped ? 0 : -adv * ratio;
    for (let k = 0; k < ACTION_DIM; k++) {
      const sd = Math.exp(th[l.logStdOff + k]);
      dMu[k] = (dLogp * z[k] / sd) * invN;
      dLogStd[k] = (dLogp * (z[k] * z[k] - 1) - h.entropy) * invN;
    }
    backward(th, g, l.actorSizes, l.actorW, l.actorB, this.sa, dMu);
    for (let k = 0; k < ACTION_DIM; k++) g[l.logStdOff + k] += dLogStd[k];
    // critic
    forward(th, l.criticSizes, l.criticW, l.criticB, this.sc, x, xo);
    const v = this.sc.a[this.sc.a.length - 1][0];
    const verr = v - ret;
    this.dOutC[0] = h.vf * verr * invN;
    backward(th, g, l.criticSizes, l.criticW, l.criticB, this.sc, this.dOutC);
    st[0] += pl;
    st[1] += 0.5 * verr * verr;
    st[2] += ent;
    st[3] += logpOld - logp;
    st[4] += clipped ? 1 : 0;
  }
}

/** Gaussian log-prob + sample helper used during rollouts. */
export function sampleGaussian(
  mean: ArrayLike<number>,
  th: Float32Array,
  lay: Layout,
  rng: RNG,
  out: Float32Array,
  oo: number,
): number {
  let logp = 0;
  for (let k = 0; k < ACTION_DIM; k++) {
    const ls = th[lay.logStdOff + k];
    const sd = Math.exp(ls);
    const e = rng.normal();
    out[oo + k] = mean[k] + sd * e;
    logp += -0.5 * e * e - ls - 0.5 * LOG2PI;
  }
  return logp;
}

/* ------------------------------------------------------------------ */
/* Running statistics (observation / return normalisation)            */
/* ------------------------------------------------------------------ */

export class RunningStat {
  n = 1e-4;
  mean: Float64Array;
  m2: Float64Array;
  constructor(public dim: number) {
    this.mean = new Float64Array(dim);
    this.m2 = new Float64Array(dim).fill(1e-4);
  }
  /** merge moments (count, mean, M2) from a batch */
  merge(n: number, mean: ArrayLike<number>, m2: ArrayLike<number>) {
    if (n <= 0) return;
    const tot = this.n + n;
    for (let i = 0; i < this.dim; i++) {
      const d = mean[i] - this.mean[i];
      this.mean[i] += (d * n) / tot;
      this.m2[i] += m2[i] + (d * d * this.n * n) / tot;
    }
    this.n = tot;
  }
  variance(i: number): number {
    return Math.max(1e-6, this.m2[i] / this.n);
  }
  toJSON() {
    return { n: this.n, mean: Array.from(this.mean), m2: Array.from(this.m2) };
  }
  static from(o: { n: number; mean: number[]; m2: number[] }): RunningStat {
    const r = new RunningStat(o.mean.length);
    r.n = o.n;
    r.mean.set(o.mean);
    r.m2.set(o.m2);
    return r;
  }
}

/** Welford accumulator for a batch of vectors. */
export class Moments {
  n = 0;
  mean: Float64Array;
  m2: Float64Array;
  constructor(public dim: number) {
    this.mean = new Float64Array(dim);
    this.m2 = new Float64Array(dim);
  }
  add(x: ArrayLike<number>, xo = 0) {
    this.n++;
    for (let i = 0; i < this.dim; i++) {
      const v = x[xo + i];
      const d = v - this.mean[i];
      this.mean[i] += d / this.n;
      this.m2[i] += d * (v - this.mean[i]);
    }
  }
}

export interface NormState {
  mean: Float32Array;
  invStd: Float32Array;
}

export function normState(rs: RunningStat): NormState {
  const mean = new Float32Array(rs.dim);
  const invStd = new Float32Array(rs.dim);
  for (let i = 0; i < rs.dim; i++) {
    mean[i] = rs.mean[i];
    invStd[i] = 1 / Math.sqrt(rs.variance(i));
  }
  return { mean, invStd };
}

export class Adam {
  m: Float32Array;
  v: Float32Array;
  t = 0;
  constructor(n: number) {
    this.m = new Float32Array(n);
    this.v = new Float32Array(n);
  }
  step(th: Float32Array, g: Float32Array, lr: number, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
    this.t++;
    const c1 = 1 - Math.pow(b1, this.t);
    const c2 = 1 - Math.pow(b2, this.t);
    const m = this.m;
    const v = this.v;
    for (let i = 0; i < th.length; i++) {
      const gi = g[i];
      m[i] = b1 * m[i] + (1 - b1) * gi;
      v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      th[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
    }
  }
}
