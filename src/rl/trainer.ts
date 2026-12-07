import { RNG, b64ToF32, checksumF32, deepClone, f32ToB64 } from '../core/util';
import { obsDimFor, type Settings } from '../core/settings';
import type { MapDef } from '../core/track';
import { NC } from '../core/sim';
import { Adam, RunningStat, makeLayout, initTheta, normState, type Layout, type NormState } from './policy';
import {
  RolloutWorker,
  type CollectResult,
  type EvalResult,
  type MapRef,
  type MapStat,
  resolveMap,
} from './rollout';

/* ------------------------------------------------------------------ */
/* Worker pool abstraction                                            */
/* ------------------------------------------------------------------ */

export interface WorkerPool {
  size: number;
  call<T = any>(i: number, method: string, args: any[]): Promise<T>;
  terminate(): void;
}

/** Runs the workers in the calling thread (Node tests, or tiny devices). */
export class LocalPool implements WorkerPool {
  workers: RolloutWorker[];
  constructor(public size: number, seed = 1) {
    this.workers = Array.from({ length: size }, (_, i) => new RolloutWorker(i, seed));
  }
  async call<T = any>(i: number, method: string, args: any[]): Promise<T> {
    const w = this.workers[i] as any;
    return w[method](...args);
  }
  terminate() {}
}

/* ------------------------------------------------------------------ */
/* Types                                                              */
/* ------------------------------------------------------------------ */

export interface MapChoice {
  mode: 'curriculum' | 'manual';
  ids: string[]; // manual mode / or restriction
}

export interface HistoryPoint {
  it: number;
  steps: number;
  t: number; // seconds of training
  reward: number;
  progress: number;
  completion: number;
  crash: number;
  sps: number;
  kl: number;
  entropy: number;
  std: number;
  lr: number;
  evalScore: number;
  bestLap: number;
  vexp: number;
}

export interface IterReport {
  it: number;
  steps: number;
  episodes: number;
  reward: number;
  length: number;
  progress: number;
  completion: number;
  crash: number;
  timeout: number;
  wrong: number;
  stalled: number;
  avgSpeed: number;
  maxSpeed: number;
  bestLap: number;
  lr: number;
  policyLoss: number;
  valueLoss: number;
  entropy: number;
  kl: number;
  clipFrac: number;
  vexp: number;
  std: number;
  sps: number;
  collectMs: number;
  updateMs: number;
  comps: number[]; // per episode averages of every reward component
  mapStats: MapStat[];
  unlocked: number;
  totalMaps: number;
  mode: string;
  note?: string;
}

export interface EvalSummary {
  it: number;
  score: number;
  results: EvalResult[];
  completionRate: number;
  isBest: boolean;
}

export interface Checkpoint {
  v: 1;
  savedAt: number;
  obsDim: number;
  hidden: number[];
  theta: string;
  thetaSum: string;
  adam: { t: number; m: string; v: string };
  obsStat: { n: number; mean: number[]; m2: number[] };
  ret: { n: number; mean: number; m2: number };
  it: number;
  steps: number;
  lr: number;
  elapsed: number;
  unlocked: number;
  mastery: Record<string, number>;
  history: HistoryPoint[];
  best: { score: number; theta: string; obsStat: { n: number; mean: number[]; m2: number[] }; results: EvalResult[]; it: number } | null;
  lastEval: EvalResult[];
  records: Record<string, number>;
}

/* ------------------------------------------------------------------ */
/* Trainer                                                            */
/* ------------------------------------------------------------------ */

export class Trainer {
  s: Settings;
  lay: Layout;
  theta: Float32Array;
  adam: Adam;
  obsStat: RunningStat;
  ret = { n: 1e-4, mean: 0, m2: 1e-4 };
  it = 0;
  steps = 0;
  lr: number;
  elapsed = 0;
  unlocked = 2;
  unlockIt = 0; // iteration of the last curriculum unlock
  mastery: Record<string, number> = {};
  history: HistoryPoint[] = [];
  best: { score: number; theta: Float32Array; obsStat: RunningStat; results: EvalResult[]; it: number } | null = null;
  lastEval: EvalResult[] = [];
  records: Record<string, number> = {};
  lastEvalScore = 0;
  lastGood: { theta: Float32Array; m: Float32Array; v: Float32Array; t: number; obs: RunningStat; ret: { n: number; mean: number; m2: number } } | null = null;
  catalogue: MapDef[] = [];
  choice: MapChoice = { mode: 'curriculum', ids: [] };
  private rng = new RNG(Date.now() & 0xffff);
  private esSeedCounter = 1;
  private bestLapSeen = 0;

  constructor(public pool: WorkerPool, settings: Settings, maps: MapDef[], seed = 1) {
    this.s = deepClone(settings);
    const obsDim = obsDimFor(this.s.sensors);
    this.lay = makeLayout(obsDim, this.s.net.hidden);
    this.theta = initTheta(this.lay, seed, this.s.ppo.logStd0);
    this.adam = new Adam(this.lay.total);
    this.obsStat = new RunningStat(obsDim);
    this.lr = this.s.ppo.lr;
    this.setMaps(maps);
  }

  setMaps(maps: MapDef[]) {
    this.catalogue = [...maps].sort((a, b) => a.difficulty - b.difficulty || a.points.length - b.points.length);
    this.unlocked = Math.min(Math.max(this.unlocked, 2), Math.max(1, this.catalogue.length));
  }

  /** Update settings that may change during a run without resetting the network. */
  async updateSettings(s: Settings) {
    const newDim = obsDimFor(s.sensors);
    if (newDim !== this.lay.obsDim || JSON.stringify(s.net.hidden) !== JSON.stringify(this.s.net.hidden)) {
      throw new Error('Sensor layout or network size changed: start a new run for that.');
    }
    this.s = deepClone(s);
    this.lr = Math.min(this.lr, this.s.ppo.lr * 3);
    await this.configureWorkers();
  }

  async configureWorkers() {
    await Promise.all(
      Array.from({ length: this.pool.size }, (_, i) => this.pool.call(i, 'configure', [this.s])),
    );
  }

  async init() {
    await this.configureWorkers();
    this.markGood();
  }

  /* ---------------- map pool ---------------- */

  private activeMaps(): MapDef[] {
    const cat = this.catalogue;
    if (this.choice.mode === 'manual' && this.choice.ids.length) {
      const sel = cat.filter((m) => this.choice.ids.includes(m.id));
      if (sel.length) return sel;
    }
    return cat.slice(0, Math.max(1, Math.min(this.unlocked, cat.length)));
  }

  private mapRef(def: MapDef): MapRef {
    return def.builtin ? { kind: 'builtin', id: def.id } : { kind: 'custom', def };
  }

  private buildPool(): { maps: MapRef[]; weights: number[]; defs: MapDef[] } {
    const active = this.activeMaps();
    const maps: MapRef[] = [];
    const weights: number[] = [];
    let base = 0;
    active.forEach((d, i) => {
      const mastery = this.mastery[d.id] ?? 0;
      let w = 0.35 + (1 - Math.min(1, mastery)) * 1.0;
      if (this.choice.mode === 'curriculum' && i === active.length - 1) w *= 1.6;
      maps.push(this.mapRef(d));
      weights.push(w);
      base += w;
    });
    const frac = Math.min(0.9, Math.max(0, this.s.train.randomMapFraction));
    if (frac > 0 && this.choice.mode === 'curriculum') {
      const hardest = active[active.length - 1]?.difficulty ?? 3;
      const R = 10;
      const each = ((frac / (1 - frac)) * base) / R;
      const rot = Math.floor(this.it / 80) * 7;
      for (let i = 0; i < R; i++) {
        const diff = Math.max(1, Math.min(10, Math.round(1 + ((hardest + 1) * (i + 1)) / R)));
        maps.push({ kind: 'random', seed: 1 + ((i + rot) % 60), difficulty: diff });
        weights.push(each);
      }
    }
    return { maps, weights, defs: active };
  }

  private coachScale(): number {
    if (!this.s.reward.coachFade) return 1;
    // the coach terms fade as the policy masters the tracks so it ends up optimising lap time itself
    const x = Math.max(0, Math.min(1, (this.lastEvalScore - 1.0) / 0.9));
    return 1 - 0.6 * x;
  }

  /* ---------------- PPO ---------------- */

  private retStd(): number {
    if (this.ret.n < 400) return 1;
    return Math.max(0.05, Math.sqrt(this.ret.m2 / this.ret.n));
  }

  /** Keep exploration alive: action noise never drops below ppo.minStd. */
  private clampStd() {
    const lo = Math.log(Math.max(0.01, this.s.ppo.minStd));
    for (let k = 0; k < 2; k++) {
      const j = this.lay.logStdOff + k;
      if (this.theta[j] < lo) this.theta[j] = lo;
    }
  }

  async iteratePPO(): Promise<IterReport> {
    const s = this.s;
    const W = this.pool.size;
    const tStart = performance.now();
    const norm = normState(this.obsStat);
    const { maps, weights } = this.buildPool();
    const args = {
      theta: this.theta,
      norm,
      retStd: this.retStd(),
      maps,
      weights,
      steps: s.train.stepsPerEnv,
      iter: this.it,
      coach: this.coachScale(),
    };
    const cr: CollectResult[] = await Promise.all(
      Array.from({ length: W }, (_, i) => this.pool.call<CollectResult>(i, 'collect', [{ ...args }])),
    );
    const tCollect = performance.now();
    // merge statistics for the next iteration
    for (const r of cr) {
      this.obsStat.merge(r.obs.n, r.obs.mean, r.obs.m2);
      mergeScalar(this.ret, r.ret.n, r.ret.mean, r.ret.m2);
    }
    // PPO epochs: synchronous data-parallel gradient averaging
    const nMb = Math.max(1, s.ppo.minibatches);
    const hyper = { clip: s.ppo.clip, entropy: s.ppo.entropy, vf: s.ppo.vf };
    const g = new Float32Array(this.theta.length);
    const stAcc = new Float64Array(5);
    let stN = 0;
    let lastKL = 0;
    let epochsDone = 0;
    for (let ep = 0; ep < s.ppo.epochs; ep++) {
      const seed = Math.floor(this.rng.next() * 1e9);
      await Promise.all(Array.from({ length: W }, (_, i) => this.pool.call(i, 'shuffle', [seed + i])));
      let klSum = 0;
      let klN = 0;
      for (let mb = 0; mb < nMb; mb++) {
        const res: { g: Float32Array; st: Float64Array; n: number }[] = await Promise.all(
          Array.from({ length: W }, (_, i) => this.pool.call(i, 'grad', [this.theta, mb, nMb, hyper])),
        );
        g.fill(0);
        let tot = 0;
        for (const r of res) tot += r.n;
        if (tot === 0) continue;
        for (const r of res) {
          const w = r.n / tot;
          for (let j = 0; j < g.length; j++) g[j] += r.g[j] * w;
          for (let q = 0; q < 5; q++) stAcc[q] += (r.st[q] / Math.max(1, r.n)) * w;
          klSum += (r.st[3] / Math.max(1, r.n)) * w;
        }
        stN++;
        klN++;
        let nrm = 0;
        for (let j = 0; j < g.length; j++) nrm += g[j] * g[j];
        nrm = Math.sqrt(nrm);
        if (!isFinite(nrm)) continue;
        if (nrm > s.ppo.maxGradNorm) {
          const k = s.ppo.maxGradNorm / nrm;
          for (let j = 0; j < g.length; j++) g[j] *= k;
        }
        this.adam.step(this.theta, g, this.lr);
        this.clampStd();
      }
      epochsDone++;
      lastKL = klN ? klSum / klN : 0;
      if (lastKL > 1.5 * s.ppo.targetKL) break;
    }
    if (s.ppo.adaptiveLR) {
      if (lastKL > 2 * s.ppo.targetKL) this.lr = Math.max(2e-5, this.lr / 1.4);
      else if (lastKL < 0.5 * s.ppo.targetKL) this.lr = Math.min(s.ppo.lr * 3, this.lr * 1.15);
    } else this.lr = s.ppo.lr;
    const tEnd = performance.now();

    const rep = this.aggregate(cr, 'ppo', tStart, tCollect, tEnd);
    rep.policyLoss = stN ? stAcc[0] / stN : 0;
    rep.valueLoss = stN ? stAcc[1] / stN : 0;
    rep.entropy = stN ? stAcc[2] / stN : 0;
    rep.kl = lastKL;
    rep.clipFrac = stN ? stAcc[4] / stN : 0;
    rep.lr = this.lr;
    rep.note = epochsDone < s.ppo.epochs ? `early stop after ${epochsDone} epochs (KL ${lastKL.toFixed(3)})` : undefined;
    return this.finishIteration(rep, cr);
  }

  /* ---------------- ES ---------------- */

  async iterateES(): Promise<IterReport> {
    const s = this.s;
    const W = this.pool.size;
    const tStart = performance.now();
    const norm = normState(this.obsStat);
    const { maps, weights } = this.buildPool();
    // pick up to 3 maps for this generation (same for every member => fair ranking)
    const chosen: MapRef[] = [];
    const pool = maps.map((m, i) => ({ m, w: weights[i] }));
    for (let k = 0; k < Math.min(3, pool.length); k++) {
      const tot = pool.reduce((a, b) => a + b.w, 0);
      let r = this.rng.next() * tot;
      let pick = 0;
      for (let i = 0; i < pool.length; i++) {
        r -= pool[i].w;
        if (r <= 0) {
          pick = i;
          break;
        }
      }
      chosen.push(pool[pick].m);
      pool.splice(pick, 1);
    }
    const pairs = Math.max(2, Math.floor(s.es.population / 2));
    const seeds = Array.from({ length: pairs }, () => (this.esSeedCounter++ * 2654435761) >>> 0);
    const per = Math.ceil(pairs / W);
    const jobs: { seeds: number[]; offset: number }[] = [];
    for (let i = 0; i < W; i++) jobs.push({ seeds: seeds.slice(i * per, (i + 1) * per), offset: i * per });
    const results: { fit: Float32Array; progress: number; steps: number; obs: { n: number; mean: Float64Array; m2: Float64Array } }[] =
      await Promise.all(
        jobs.map((j, i) =>
          j.seeds.length
            ? this.pool.call(i, 'esEval', [this.theta, norm, j.seeds, s.es.sigma, s.es.episodes, chosen, this.it])
            : Promise.resolve({ fit: new Float32Array(0), progress: 0, steps: 0, obs: { n: 0, mean: new Float64Array(0), m2: new Float64Array(0) } }),
        ),
      );
    const tCollect = performance.now();
    const fit = new Float32Array(pairs * 2);
    let simSteps = 0;
    let progSum = 0;
    let progN = 0;
    jobs.forEach((j, i) => {
      fit.set(results[i].fit, j.offset * 2);
      simSteps += results[i].steps;
      if (results[i].fit.length) {
        progSum += results[i].progress;
        progN++;
      }
      if (results[i].obs.n > 0) this.obsStat.merge(results[i].obs.n, results[i].obs.mean, results[i].obs.m2);
    });
    // centred ranks
    const order = Array.from(fit.keys()).sort((a, b) => fit[a] - fit[b]);
    const u = new Float32Array(fit.length);
    order.forEach((idx, rank) => (u[idx] = rank / (fit.length - 1) - 0.5));
    const g = new Float32Array(this.theta.length);
    const lay = this.lay;
    for (let p = 0; p < pairs; p++) {
      const rng = new RNG(seeds[p]);
      const coef = (u[p * 2] - u[p * 2 + 1]) / (2 * pairs * s.es.sigma);
      for (let i = 0; i < lay.actorEnd; i++) {
        const z = rng.normal();
        if (i >= lay.logStdOff && i < lay.logStdOff + 2) continue;
        g[i] -= coef * z; // negative: Adam minimises
      }
    }
    for (let i = 0; i < lay.actorEnd; i++) g[i] += 0.002 * this.theta[i];
    this.adam.step(this.theta, g, s.es.lr * 0.1);
    const tEnd = performance.now();
    let mean = 0;
    let best = -Infinity;
    for (const f of fit) {
      mean += f;
      if (f > best) best = f;
    }
    mean /= fit.length;
    this.steps += simSteps;
    const rep: IterReport = {
      it: this.it + 1,
      steps: this.steps,
      episodes: fit.length * s.es.episodes,
      reward: mean,
      length: 0,
      progress: progN ? progSum / progN : 0,
      completion: 0,
      crash: 0,
      timeout: 0,
      wrong: 0,
      stalled: 0,
      avgSpeed: 0,
      maxSpeed: 0,
      bestLap: 0,
      lr: s.es.lr,
      policyLoss: 0,
      valueLoss: 0,
      entropy: 0,
      kl: 0,
      clipFrac: 0,
      vexp: 0,
      std: Math.exp(this.theta[lay.logStdOff]),
      sps: simSteps / Math.max(0.001, (tEnd - tStart) / 1000),
      collectMs: tCollect - tStart,
      updateMs: tEnd - tCollect,
      comps: new Array(NC).fill(0),
      mapStats: [],
      unlocked: this.unlocked,
      totalMaps: this.catalogue.length,
      mode: 'es',
      note: `best member ${best.toFixed(2)}`,
    };
    return this.finishIteration(rep, null);
  }

  /* ---------------- common ---------------- */

  private aggregate(cr: CollectResult[], mode: string, t0: number, t1: number, t2: number): IterReport {
    let eps = 0;
    let rew = 0;
    let len = 0;
    let prog = 0;
    let comp = 0;
    let crash = 0;
    let tmo = 0;
    let wrong = 0;
    let stall = 0;
    let spd = 0;
    let maxSpd = 0;
    let bestLap = 0;
    let vexp = 0;
    let samples = 0;
    const comps = new Array(NC).fill(0);
    const ms = new Map<string, MapStat>();
    for (const r of cr) {
      eps += r.episodes;
      rew += r.rewardSum;
      len += r.lengthSum;
      prog += r.progressSum;
      comp += r.completed;
      crash += r.crashed;
      tmo += r.timeout;
      wrong += r.wrong;
      stall += r.stalled;
      spd += r.avgSpeedSum;
      maxSpd = Math.max(maxSpd, r.maxSpeed);
      if (r.bestLap > 0 && (bestLap === 0 || r.bestLap < bestLap)) bestLap = r.bestLap;
      vexp += r.valueExplained;
      samples += r.samples;
      for (let q = 0; q < NC; q++) comps[q] += r.comps[q];
      for (const m of r.mapStats) {
        const cur = ms.get(m.id);
        if (!cur) ms.set(m.id, { ...m });
        else {
          cur.count += m.count;
          cur.completed += m.completed;
          cur.crashed += m.crashed;
          cur.timeout += m.timeout;
          cur.wrong += m.wrong;
          cur.stalled += m.stalled;
          cur.progress += m.progress;
          cur.reward += m.reward;
          cur.length += m.length;
          cur.avgSpeed += m.avgSpeed;
          if (m.bestLap > 0 && (cur.bestLap === 0 || m.bestLap < cur.bestLap)) cur.bestLap = m.bestLap;
        }
      }
    }
    this.steps += samples;
    const e = Math.max(1, eps);
    return {
      it: this.it + 1,
      steps: this.steps,
      episodes: eps,
      reward: eps ? rew / e : 0,
      length: eps ? len / e : 0,
      progress: eps ? prog / e : 0,
      completion: eps ? comp / e : 0,
      crash: eps ? crash / e : 0,
      timeout: eps ? tmo / e : 0,
      wrong: eps ? wrong / e : 0,
      stalled: eps ? stall / e : 0,
      avgSpeed: eps ? spd / e : 0,
      maxSpeed: maxSpd,
      bestLap,
      lr: this.lr,
      policyLoss: 0,
      valueLoss: 0,
      entropy: 0,
      kl: 0,
      clipFrac: 0,
      vexp: vexp / cr.length,
      std: Math.exp(this.theta[this.lay.logStdOff]),
      sps: samples / Math.max(0.001, (t2 - t0) / 1000),
      collectMs: t1 - t0,
      updateMs: t2 - t1,
      comps: comps.map((c) => c / e),
      mapStats: [...ms.values()],
      unlocked: this.unlocked,
      totalMaps: this.catalogue.length,
      mode,
    };
  }

  private healthy(): boolean {
    let mx = 0;
    for (let i = 0; i < this.theta.length; i++) {
      const v = this.theta[i];
      if (!isFinite(v)) return false;
      const a = Math.abs(v);
      if (a > mx) mx = a;
    }
    return mx < 500;
  }

  private markGood() {
    this.lastGood = {
      theta: Float32Array.from(this.theta),
      m: Float32Array.from(this.adam.m),
      v: Float32Array.from(this.adam.v),
      t: this.adam.t,
      obs: RunningStat.from(this.obsStat.toJSON()),
      ret: { ...this.ret },
    };
  }

  private rollback(): boolean {
    const g = this.lastGood;
    if (!g) return false;
    this.theta.set(g.theta);
    this.adam.m.set(g.m);
    this.adam.v.set(g.v);
    this.adam.t = g.t;
    this.obsStat = RunningStat.from(g.obs.toJSON());
    this.ret = { ...g.ret };
    this.lr = Math.max(2e-5, this.lr * 0.5);
    return true;
  }

  private async finishIteration(rep: IterReport, cr: CollectResult[] | null): Promise<IterReport> {
    // Self protection: restore the last healthy weights on numerical blow-up
    if (!this.healthy()) {
      const ok = this.rollback();
      rep.note = ok ? 'numerical blow-up detected: restored last healthy weights and halved the learning rate' : 'numerical blow-up';
    }
    this.it++;
    this.elapsed += (rep.collectMs + rep.updateMs) / 1000;
    if (cr) {
      for (const m of rep.mapStats) {
        const prog = m.progress / Math.max(1, m.count);
        const comp = m.completed / Math.max(1, m.count);
        const sc = 0.5 * prog + 0.5 * comp;
        const prev = this.mastery[m.id];
        this.mastery[m.id] = prev === undefined ? sc : prev * 0.9 + sc * 0.1;
      }
    }
    if (rep.bestLap > 0 && (this.bestLapSeen === 0 || rep.bestLap < this.bestLapSeen)) this.bestLapSeen = rep.bestLap;
    const hp: HistoryPoint = {
      it: this.it,
      steps: this.steps,
      t: this.elapsed,
      reward: rep.reward,
      progress: rep.progress,
      completion: rep.completion,
      crash: rep.crash,
      sps: rep.sps,
      kl: rep.kl,
      entropy: rep.entropy,
      std: rep.std,
      lr: rep.lr,
      evalScore: this.lastEvalScore,
      bestLap: this.bestLapSeen,
      vexp: rep.vexp,
    };
    this.history.push(hp);
    if (this.history.length > 1600) this.history = this.history.filter((_, i) => i % 2 === 0 || i > this.history.length - 400);
    return rep;
  }

  /* ---------------- evaluation ---------------- */

  /** Deterministic exam on the unlocked maps (or the selected maps). */
  async evaluate(extra: MapDef[] = []): Promise<EvalSummary> {
    const defs = [...this.activeMaps()];
    for (const d of extra) if (!defs.find((x) => x.id === d.id)) defs.push(d);
    const refs = defs.map((d) => this.mapRef(d));
    const W = Math.min(this.pool.size, refs.length);
    const norm = normState(this.obsStat);
    const chunks: MapRef[][] = Array.from({ length: W }, () => []);
    refs.forEach((r, i) => chunks[i % W].push(r));
    const parts: EvalResult[][] = await Promise.all(
      chunks.map((c, i) => this.pool.call<EvalResult[]>(i, 'evaluate', [this.theta, norm, c])),
    );
    const results = parts.flat().sort((a, b) => a.difficulty - b.difficulty);
    return this.recordEval(results);
  }

  private recordEval(results: EvalResult[]): EvalSummary {
    let score = 0;
    let comp = 0;
    for (const r of results) {
      const ratio = r.completed && r.lapTime > 0 ? Math.max(0, Math.min(1.5, r.idealLap / r.lapTime)) : 0;
      const sc = r.completed ? 1 + ratio : r.progress;
      score += sc;
      if (r.completed) comp++;
      const prev = this.mastery[r.id];
      const target = r.completed ? 1 : r.progress * 0.8;
      this.mastery[r.id] = prev === undefined ? target : prev * 0.5 + target * 0.5;
      if (r.completed && r.lapTime > 0 && (!this.records[r.id] || r.lapTime < this.records[r.id])) this.records[r.id] = r.lapTime;
    }
    score /= Math.max(1, results.length);
    const completionRate = comp / Math.max(1, results.length);
    this.lastEval = results;
    this.lastEvalScore = score;
    const activeIds = new Set(this.activeMaps().map((d) => d.id));
    const onActive = results.filter((r) => activeIds.has(r.id));
    const rate = onActive.length ? onActive.filter((r) => r.completed).length / onActive.length : 0;
    // Unlock the next map when the current ones are mastered (>=80% laps), or when they are mostly
    // fine (>=50%) and enough time has passed: a single very hard map must not block the rest forever.
    if (this.choice.mode === 'curriculum' && this.unlocked < this.catalogue.length) {
      if (rate >= 0.8 || (rate >= 0.5 && this.it - this.unlockIt >= 100)) {
        this.unlocked++;
        this.unlockIt = this.it;
      }
    }
    // a "best" brain must be at least as good on at least as many maps
    let isBest = false;
    const key = score + results.length * 0.01;
    const bestKey = this.best ? this.best.score + this.best.results.length * 0.01 : -1;
    if (key > bestKey && this.healthy()) {
      this.best = { score, theta: Float32Array.from(this.theta), obsStat: RunningStat.from(this.obsStat.toJSON()), results, it: this.it };
      isBest = true;
    }
    if (this.healthy()) this.markGood();
    return { it: this.it, score, results, completionRate, isBest };
  }

  /* ---------------- checkpoints ---------------- */

  snapshot(): Checkpoint {
    return {
      v: 1,
      savedAt: Date.now(),
      obsDim: this.lay.obsDim,
      hidden: this.lay.hidden,
      theta: f32ToB64(this.theta),
      thetaSum: checksumF32(this.theta),
      adam: { t: this.adam.t, m: f32ToB64(this.adam.m), v: f32ToB64(this.adam.v) },
      obsStat: this.obsStat.toJSON(),
      ret: { ...this.ret },
      it: this.it,
      steps: this.steps,
      lr: this.lr,
      elapsed: this.elapsed,
      unlocked: this.unlocked,
      mastery: { ...this.mastery },
      history: this.history.slice(-1200),
      best: this.best
        ? { score: this.best.score, theta: f32ToB64(this.best.theta), obsStat: this.best.obsStat.toJSON(), results: this.best.results, it: this.best.it }
        : null,
      lastEval: this.lastEval,
      records: { ...this.records },
    };
  }

  /** Throws if the checkpoint is corrupt or incompatible. */
  restore(cp: Checkpoint) {
    if (!cp || cp.v !== 1) throw new Error('Unknown checkpoint format');
    if (cp.obsDim !== this.lay.obsDim || JSON.stringify(cp.hidden) !== JSON.stringify(this.lay.hidden)) {
      throw new Error('Checkpoint was made with a different sensor layout or network size');
    }
    const th = b64ToF32(cp.theta);
    if (th.length !== this.lay.total) throw new Error('Checkpoint size mismatch');
    if (checksumF32(th) !== cp.thetaSum) throw new Error('Checkpoint checksum failed (file damaged)');
    for (let i = 0; i < th.length; i++) if (!isFinite(th[i])) throw new Error('Checkpoint contains invalid numbers');
    this.theta.set(th);
    const m = b64ToF32(cp.adam.m);
    const v = b64ToF32(cp.adam.v);
    if (m.length === this.adam.m.length && v.length === this.adam.v.length) {
      this.adam.m.set(m);
      this.adam.v.set(v);
      this.adam.t = cp.adam.t;
    }
    this.obsStat = RunningStat.from(cp.obsStat);
    this.ret = { ...cp.ret };
    this.it = cp.it;
    this.steps = cp.steps;
    this.lr = cp.lr;
    this.elapsed = cp.elapsed;
    this.unlocked = cp.unlocked;
    this.unlockIt = cp.it;
    this.mastery = { ...cp.mastery };
    this.history = cp.history ?? [];
    this.lastEval = cp.lastEval ?? [];
    this.records = cp.records ?? {};
    this.best = cp.best
      ? { score: cp.best.score, theta: b64ToF32(cp.best.theta), obsStat: RunningStat.from(cp.best.obsStat), results: cp.best.results, it: cp.best.it }
      : null;
    this.lastEvalScore = this.best?.score ?? 0;
    this.bestLapSeen = this.history.reduce((a, h) => (h.bestLap > 0 && (a === 0 || h.bestLap < a) ? h.bestLap : a), 0);
    this.markGood();
  }

  /** Start from an existing brain (fine-tuning). Dimensions must match. */
  loadBrain(theta: Float32Array, norm: { n: number; mean: number[]; m2: number[] }) {
    if (theta.length !== this.lay.total) throw new Error('Brain does not fit this network');
    this.theta.set(theta);
    // exploration noise is re-opened a little so PPO can keep improving it
    for (let k = 0; k < 2; k++) this.theta[this.lay.logStdOff + k] = Math.max(this.theta[this.lay.logStdOff + k], this.s.ppo.logStd0 - 0.4);
    this.obsStat = RunningStat.from(norm);
    this.markGood();
  }

  /** Mean entropy-free action noise (for display). */
  get std(): number {
    return Math.exp(this.theta[this.lay.logStdOff]);
  }

  describeMaps(): { unlocked: MapDef[]; locked: MapDef[] } {
    const a = this.activeMaps();
    return { unlocked: a, locked: this.catalogue.filter((m) => !a.includes(m)) };
  }

  mapDef(ref: MapRef): MapDef {
    return resolveMap(ref);
  }
}

function mergeScalar(dst: { n: number; mean: number; m2: number }, n: number, mean: number, m2: number) {
  if (n <= 0) return;
  const tot = dst.n + n;
  const d = mean - dst.mean;
  dst.mean += (d * n) / tot;
  dst.m2 += m2 + (d * d * dst.n * n) / tot;
  dst.n = tot;
}

export type { NormState };
