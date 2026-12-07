import { RNG } from '../core/util';
import { ACTION_DIM, obsDimFor, type Settings } from '../core/settings';
import { builtinMaps, randomMap } from '../core/maps';
import { getTrack, type MapDef } from '../core/track';
import { DONE_NONE, DONE_TERMINAL, DONE_TRUNC, NC, Sim, type EpisodeSummary } from '../core/sim';
import {
  ActorCritic,
  Moments,
  makeLayout,
  sampleGaussian,
  type Layout,
  type NormState,
  type PPOHyper,
} from './policy';

export type MapRef =
  | { kind: 'builtin'; id: string }
  | { kind: 'random'; seed: number; difficulty: number }
  | { kind: 'custom'; def: MapDef };

const BUILTIN = new Map<string, MapDef>();
export function builtinById(id: string): MapDef | undefined {
  if (BUILTIN.size === 0) for (const m of builtinMaps()) BUILTIN.set(m.id, m);
  return BUILTIN.get(id);
}

export function resolveMap(ref: MapRef): MapDef {
  if (ref.kind === 'custom') return ref.def;
  if (ref.kind === 'random') return randomMap(ref.seed, ref.difficulty);
  return builtinById(ref.id) ?? builtinMaps()[0];
}

export interface MapStat {
  id: string;
  name: string;
  count: number;
  completed: number;
  crashed: number;
  timeout: number;
  wrong: number;
  stalled: number;
  progress: number;
  reward: number;
  length: number;
  avgSpeed: number;
  bestLap: number;
}

export interface CollectArgs {
  theta: Float32Array;
  norm: NormState;
  retStd: number;
  maps: MapRef[];
  weights: number[];
  steps: number;
  iter: number;
  coach: number;
}

export interface CollectResult {
  agents: number;
  samples: number;
  obs: { n: number; mean: Float64Array; m2: Float64Array };
  ret: { n: number; mean: number; m2: number };
  episodes: number;
  mapStats: MapStat[];
  comps: Float64Array; // summed episode component rewards
  rewardSum: number;
  lengthSum: number;
  progressSum: number;
  completed: number;
  crashed: number;
  timeout: number;
  wrong: number;
  stalled: number;
  avgSpeedSum: number;
  maxSpeed: number;
  bestLap: number;
  valueExplained: number;
  stepMs: number;
  netMs: number;
  simSteps: number;
}

export interface EvalResult {
  id: string;
  name: string;
  difficulty: number;
  completed: boolean;
  lapTime: number;
  idealLap: number;
  progress: number;
  crashed: boolean;
  reason: string;
  avgSpeed: number;
  maxSpeed: number;
  reward: number;
  steps: number;
}

interface Env {
  sim: Sim;
  ref: MapRef;
  def: MapDef;
}

export class RolloutWorker {
  s!: Settings;
  obsDim = 0;
  lay!: Layout;
  net!: ActorCritic;
  rng: RNG;
  envs: Env[] = [];
  agents = 0;
  // batch
  private B_obs = new Float32Array(0);
  private B_act = new Float32Array(0);
  private B_logp = new Float32Array(0);
  private B_adv = new Float32Array(0);
  private B_ret = new Float32Array(0);
  private perm = new Int32Array(0);
  private nSamples = 0;
  private retAcc = new Float64Array(0);

  constructor(public id: number, seed: number) {
    this.rng = new RNG(seed * 1337 + id * 7919 + 1);
  }

  configure(s: Settings) {
    this.s = s;
    this.obsDim = obsDimFor(s.sensors);
    this.lay = makeLayout(this.obsDim, s.net.hidden);
    this.net = new ActorCritic(this.lay);
    this.envs = [];
    this.agents = 0;
    this.nSamples = 0;
  }

  private pickMap(maps: MapRef[], weights: number[]): MapRef {
    if (maps.length === 1) return maps[0];
    let tot = 0;
    for (const w of weights) tot += w;
    let r = this.rng.next() * tot;
    for (let i = 0; i < maps.length; i++) {
      r -= weights[i];
      if (r <= 0) return maps[i];
    }
    return maps[maps.length - 1];
  }

  private makeEnv(ref: MapRef, coach: number): Env {
    const def = resolveMap(ref);
    const track = getTrack(def);
    const s = this.s;
    const rf = track.reference(s.car, s.reward.aggression);
    const n = Math.max(1, s.env.carsPerEnv);
    const cars = Array.from({ length: n }, () => ({ params: s.car, sensors: s.sensors }));
    const sim = new Sim({
      track,
      ref: rf,
      cars,
      env: s.env,
      reward: s.reward,
      seed: Math.floor(this.rng.next() * 1e9),
      autoReset: true,
      noise: true,
      coach,
    });
    return { sim, ref, def };
  }

  collect(a: CollectArgs): CollectResult {
    const s = this.s;
    const T = a.steps;
    const D = this.obsDim;
    const nEnvs = Math.max(1, s.train.envsPerWorker);
    const cpe = Math.max(1, s.env.carsPerEnv);
    const N = nEnvs * cpe;
    this.agents = N;
    this.net.setTheta(a.theta);
    const lay = this.lay;

    // (re)build envs lazily
    while (this.envs.length < nEnvs) this.envs.push(this.makeEnv(this.pickMap(a.maps, a.weights), a.coach));
    if (this.envs.length > nEnvs) this.envs.length = nEnvs;
    if (this.retAcc.length !== N) this.retAcc = new Float64Array(N);
    for (let e = 0; e < nEnvs; e++) {
      const env = this.envs[e];
      env.sim.coach = a.coach;
      env.sim.rw = s.reward;
      // multi-car worlds are re-mapped periodically; single car worlds when an episode ends
      if (cpe > 1 && (a.iter + e) % 10 === 0) this.envs[e] = this.makeEnv(this.pickMap(a.maps, a.weights), a.coach);
    }

    const TN = T * N;
    if (this.B_obs.length < TN * D) {
      this.B_obs = new Float32Array(TN * D);
      this.B_act = new Float32Array(TN * ACTION_DIM);
      this.B_logp = new Float32Array(TN);
      this.B_adv = new Float32Array(TN);
      this.B_ret = new Float32Array(TN);
      this.perm = new Int32Array(TN);
    }
    const val = new Float32Array(TN);
    const rew = new Float32Array(TN);
    const done = new Uint8Array(TN);
    const boot = new Float32Array(TN);
    const obsMom = new Moments(D);
    let retN = 0;
    let retMean = 0;
    let retM2 = 0;
    const tmpAct = new Float32Array(N * ACTION_DIM);
    const nrm = new Float32Array(D);
    const { mean: nm, invStd: ni } = a.norm;

    const mapStats = new Map<string, MapStat>();
    const comps = new Float64Array(NC);
    let episodes = 0;
    let rewardSum = 0;
    let lengthSum = 0;
    let progressSum = 0;
    let completed = 0;
    let crashed = 0;
    let timeout = 0;
    let wrong = 0;
    let stalled = 0;
    let avgSpeedSum = 0;
    let maxSpeed = 0;
    let bestLap = 0;
    let stepMs = 0;
    let netMs = 0;
    const invRet = 1 / Math.max(1e-3, a.retStd);
    const gamma = s.ppo.gamma;

    const record = (sum: EpisodeSummary, env: Env) => {
      episodes++;
      rewardSum += sum.reward;
      lengthSum += sum.length;
      progressSum += sum.progressFrac;
      if (sum.completed) completed++;
      if (sum.crashed) crashed++;
      if (sum.timeout) timeout++;
      if (sum.wrongWay) wrong++;
      if (sum.stalled) stalled++;
      avgSpeedSum += sum.avgSpeed;
      if (sum.maxSpeed > maxSpeed) maxSpeed = sum.maxSpeed;
      if (sum.bestLap > 0 && (bestLap === 0 || sum.bestLap < bestLap)) bestLap = sum.bestLap;
      for (let q = 0; q < NC; q++) comps[q] += sum.comps[q];
      const key = env.def.id;
      let ms = mapStats.get(key);
      if (!ms) {
        ms = {
          id: key,
          name: env.def.name,
          count: 0,
          completed: 0,
          crashed: 0,
          timeout: 0,
          wrong: 0,
          stalled: 0,
          progress: 0,
          reward: 0,
          length: 0,
          avgSpeed: 0,
          bestLap: 0,
        };
        mapStats.set(key, ms);
      }
      ms.count++;
      if (sum.completed) ms.completed++;
      if (sum.crashed) ms.crashed++;
      if (sum.timeout) ms.timeout++;
      if (sum.wrongWay) ms.wrong++;
      if (sum.stalled) ms.stalled++;
      ms.progress += sum.progressFrac;
      ms.reward += sum.reward;
      ms.length += sum.length;
      ms.avgSpeed += sum.avgSpeed;
      if (sum.bestLap > 0 && (ms.bestLap === 0 || sum.bestLap < ms.bestLap)) ms.bestLap = sum.bestLap;
    };

    const stepAll = new Float32Array(cpe * ACTION_DIM);
    void stepAll;
    for (let t = 0; t < T; t++) {
      const t0 = performance.now();
      // observe + act
      for (let e = 0; e < nEnvs; e++) {
        const sim = this.envs[e].sim;
        for (let k = 0; k < cpe; k++) {
          const a_i = e * cpe + k;
          const idx = t * N + a_i;
          const raw = sim.cars[k].obs;
          obsMom.add(raw, 0);
          for (let i = 0; i < D; i++) {
            let v = (raw[i] - nm[i]) * ni[i];
            if (v > 10) v = 10;
            else if (v < -10) v = -10;
            nrm[i] = v;
            this.B_obs[idx * D + i] = v;
          }
          const mean = this.net.act(nrm);
          val[idx] = this.net.value(nrm);
          this.B_logp[idx] = sampleGaussian(mean, a.theta, lay, this.rng, this.B_act, idx * ACTION_DIM);
          tmpAct[a_i * ACTION_DIM] = this.B_act[idx * ACTION_DIM];
          tmpAct[a_i * ACTION_DIM + 1] = this.B_act[idx * ACTION_DIM + 1];
        }
      }
      const t1 = performance.now();
      netMs += t1 - t0;
      // step worlds
      for (let e = 0; e < nEnvs; e++) {
        const env = this.envs[e];
        const sim = env.sim;
        sim.step(tmpAct, e * cpe * ACTION_DIM);
        for (let k = 0; k < cpe; k++) {
          const a_i = e * cpe + k;
          const idx = t * N + a_i;
          const r = sim.rewards[k];
          const d = sim.done[k];
          done[idx] = d;
          let rn = r * invRet;
          if (rn > 10) rn = 10;
          else if (rn < -10) rn = -10;
          rew[idx] = rn;
          // return normalisation moments
          this.retAcc[a_i] = this.retAcc[a_i] * gamma + r;
          retN++;
          const dm = this.retAcc[a_i] - retMean;
          retMean += dm / retN;
          retM2 += dm * (this.retAcc[a_i] - retMean);
          if (d === DONE_TRUNC) {
            const to = sim.cars[k].termObs;
            for (let i = 0; i < D; i++) {
              let v = (to[i] - nm[i]) * ni[i];
              if (v > 10) v = 10;
              else if (v < -10) v = -10;
              nrm[i] = v;
            }
            boot[idx] = this.net.value(nrm);
          }
          if (d !== DONE_NONE) this.retAcc[a_i] = 0;
        }
        for (const ev of sim.events) record(ev, env);
        if (cpe === 1 && sim.done[0] !== DONE_NONE) {
          const nxt = this.pickMap(a.maps, a.weights);
          this.envs[e] = this.makeEnv(nxt, a.coach);
        }
      }
      stepMs += performance.now() - t1;
    }

    // bootstrap values for the state after the last step
    const lastVal = new Float32Array(N);
    for (let e = 0; e < nEnvs; e++) {
      const sim = this.envs[e].sim;
      for (let k = 0; k < cpe; k++) {
        const raw = sim.cars[k].obs;
        for (let i = 0; i < D; i++) {
          let v = (raw[i] - nm[i]) * ni[i];
          if (v > 10) v = 10;
          else if (v < -10) v = -10;
          nrm[i] = v;
        }
        lastVal[e * cpe + k] = this.net.value(nrm);
      }
    }
    // GAE
    const lam = s.ppo.lambda;
    for (let a_i = 0; a_i < N; a_i++) {
      let gae = 0;
      for (let t = T - 1; t >= 0; t--) {
        const idx = t * N + a_i;
        const d = done[idx];
        let nextV: number;
        if (d === DONE_TERMINAL) nextV = 0;
        else if (d === DONE_TRUNC) nextV = boot[idx];
        else nextV = t === T - 1 ? lastVal[a_i] : val[(t + 1) * N + a_i];
        const delta = rew[idx] + gamma * nextV - val[idx];
        gae = delta + (d === DONE_NONE ? gamma * lam * gae : 0);
        this.B_adv[idx] = gae;
        this.B_ret[idx] = gae + val[idx];
      }
    }
    // advantage normalisation + explained variance
    let am = 0;
    let rm = 0;
    for (let i = 0; i < TN; i++) {
      am += this.B_adv[i];
      rm += this.B_ret[i];
    }
    am /= TN;
    rm /= TN;
    let av = 0;
    let rv = 0;
    let ev = 0;
    for (let i = 0; i < TN; i++) {
      av += (this.B_adv[i] - am) * (this.B_adv[i] - am);
      rv += (this.B_ret[i] - rm) * (this.B_ret[i] - rm);
      const e = this.B_ret[i] - val[i];
      ev += e * e;
    }
    const asd = Math.sqrt(av / TN) + 1e-8;
    for (let i = 0; i < TN; i++) this.B_adv[i] = (this.B_adv[i] - am) / asd;
    this.nSamples = TN;
    for (let i = 0; i < TN; i++) this.perm[i] = i;

    return {
      agents: N,
      samples: TN,
      obs: { n: obsMom.n, mean: obsMom.mean, m2: obsMom.m2 },
      ret: { n: retN, mean: retMean, m2: retM2 },
      episodes,
      mapStats: [...mapStats.values()],
      comps,
      rewardSum,
      lengthSum,
      progressSum,
      completed,
      crashed,
      timeout,
      wrong,
      stalled,
      avgSpeedSum,
      maxSpeed,
      bestLap,
      valueExplained: rv > 1e-9 ? 1 - ev / rv : 0,
      stepMs,
      netMs,
      simSteps: TN,
    };
  }

  shuffle(seed: number) {
    const rng = new RNG(seed);
    const p = this.perm;
    for (let i = this.nSamples - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      const t = p[i];
      p[i] = p[j];
      p[j] = t;
    }
  }

  /** Gradient of the PPO loss for minibatch `mb` of `nMb` of the stored batch. */
  grad(theta: Float32Array, mb: number, nMb: number, h: PPOHyper): { g: Float32Array; st: Float64Array; n: number } {
    this.net.setTheta(theta);
    const g = new Float32Array(theta.length);
    const st = new Float64Array(5);
    const size = Math.ceil(this.nSamples / nMb);
    const lo = mb * size;
    const hi = Math.min(this.nSamples, lo + size);
    const n = hi - lo;
    if (n <= 0) return { g, st, n: 0 };
    const D = this.obsDim;
    const invN = 1 / n;
    for (let q = lo; q < hi; q++) {
      const i = this.perm[q];
      this.net.ppoSample(
        g,
        this.B_obs,
        i * D,
        this.B_act,
        i * ACTION_DIM,
        this.B_logp[i],
        this.B_adv[i],
        this.B_ret[i],
        h,
        invN,
        st,
      );
    }
    return { g, st, n };
  }

  /* ------------------------------------------------------------ */
  /* Deterministic exam: standing start, one flying lap            */
  /* ------------------------------------------------------------ */

  evaluate(theta: Float32Array, norm: NormState, maps: MapRef[]): EvalResult[] {
    const s = this.s;
    this.net.setTheta(theta);
    const D = this.obsDim;
    const nrm = new Float32Array(D);
    const out: EvalResult[] = [];
    for (const ref of maps) {
      const def = resolveMap(ref);
      const track = getTrack(def);
      const rf = track.reference(s.car, s.reward.aggression);
      const env = {
        ...s.env,
        carCollisions: false,
        carsPerEnv: 1,
        randomStart: 0,
        frictionJitter: 0,
        maxSeconds: Math.max(s.env.maxSeconds, 2.2 * rf.lapTime + 12),
      };
      const sim = new Sim({
        track,
        ref: rf,
        cars: [{ params: s.car, sensors: s.sensors }],
        env,
        reward: s.reward,
        seed: 7,
        autoReset: false,
        noise: false,
        coach: 0,
      });
      sim.raceLaps = 1;
      sim.gridStart(0, 0, true);
      const act = new Float32Array(ACTION_DIM);
      let steps = 0;
      const maxSteps = Math.ceil(env.maxSeconds / env.dt) + 5;
      while (sim.done[0] === DONE_NONE && steps < maxSteps) {
        const raw = sim.cars[0].obs;
        for (let i = 0; i < D; i++) {
          let v = (raw[i] - norm.mean[i]) * norm.invStd[i];
          v = v > 10 ? 10 : v < -10 ? -10 : v;
          nrm[i] = v;
        }
        const m = this.net.act(nrm);
        act[0] = m[0];
        act[1] = m[1];
        sim.step(act);
        steps++;
      }
      const c = sim.cars[0];
      const lapDone = c.lapsDone >= 1;
      out.push({
        id: def.id,
        name: def.name,
        difficulty: def.difficulty,
        completed: lapDone,
        lapTime: lapDone ? c.lapTimes[0] : 0,
        idealLap: rf.lapTime,
        progress: Math.max(0, Math.min(1, (c.prog + 12) / (track.length + 12))),
        crashed: sim.events[0]?.crashed ?? false,
        reason: c.finishReason || 'running',
        avgSpeed: c.speedSum / Math.max(1, c.steps),
        maxSpeed: c.maxSpeed,
        reward: c.total,
        steps,
      });
    }
    return out;
  }

  /* ------------------------------------------------------------ */
  /* Evolution strategies                                          */
  /* ------------------------------------------------------------ */

  esEval(
    theta: Float32Array,
    norm: NormState,
    seeds: number[],
    sigma: number,
    episodes: number,
    maps: MapRef[],
    gen: number,
  ): { fit: Float32Array; progress: number; steps: number; obs: { n: number; mean: Float64Array; m2: Float64Array } } {
    const s = this.s;
    const D = this.obsDim;
    const lay = this.lay;
    const nrm = new Float32Array(D);
    const th = new Float32Array(theta.length);
    const fit = new Float32Array(seeds.length * 2);
    const obsMom = new Moments(D);
    let progSum = 0;
    let progN = 0;
    let simSteps = 0;
    const act = new Float32Array(ACTION_DIM);
    // Build the evaluation sims once per generation; reset deterministically per member
    for (let si = 0; si < seeds.length; si++) {
      for (let sign = 0; sign < 2; sign++) {
        const rng = new RNG(seeds[si]);
        const k = sign === 0 ? sigma : -sigma;
        th.set(theta);
        for (let i = 0; i < lay.actorEnd; i++) {
          const z = rng.normal();
          if (i >= lay.logStdOff && i < lay.logStdOff + ACTION_DIM) continue;
          th[i] += k * z;
        }
        this.net.setTheta(th);
        let total = 0;
        for (let ep = 0; ep < episodes; ep++) {
          const ref = maps[(ep + gen) % maps.length];
          const def = resolveMap(ref);
          const track = getTrack(def);
          const rf = track.reference(s.car, s.reward.aggression);
          const sim = new Sim({
            track,
            ref: rf,
            cars: [{ params: s.car, sensors: s.sensors }],
            env: { ...s.env, carCollisions: false, carsPerEnv: 1, frictionJitter: 0.03 },
            reward: s.reward,
            seed: 991 + ep * 31 + gen * 7,
            autoReset: true,
            noise: false,
            coach: 1,
          });
          let guard = 0;
          const maxSteps = Math.ceil(s.env.maxSeconds / s.env.dt) + 2;
          let ended = false;
          while (!ended && guard++ < maxSteps) {
            const raw = sim.cars[0].obs;
            if (sign === 0 && si % 4 === 0) obsMom.add(raw, 0);
            for (let i = 0; i < D; i++) {
              let v = (raw[i] - norm.mean[i]) * norm.invStd[i];
              v = v > 10 ? 10 : v < -10 ? -10 : v;
              nrm[i] = v;
            }
            const m = this.net.act(nrm);
            act[0] = m[0];
            act[1] = m[1];
            sim.step(act);
            simSteps++;
            if (sim.events.length) {
              const ev = sim.events[0];
              total += ev.reward;
              progSum += ev.progressFrac;
              progN++;
              ended = true;
            }
          }
        }
        fit[si * 2 + sign] = total / episodes;
      }
    }
    return { fit, progress: progN ? progSum / progN : 0, steps: simSteps, obs: { n: obsMom.n, mean: obsMom.mean, m2: obsMom.m2 } };
  }
}
