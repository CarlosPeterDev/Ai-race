import { clamp, DEG, RNG, wrapAngle } from './util';
import { ACTION_DIM, obsDimFor, resolveAngles, type CarParams, type EnvConfig, type RewardConfig, type SensorConfig } from './settings';
import { CarState, CIRCLES, circleLayout, collideCars, collideWalls, stepVehicle } from './vehicle';
import type { Locate, Reference, Track } from './track';

const G = 9.81;

/** Reward components (what the "judge" scores every move on). */
export const COMPS = [
  'progress',
  'time',
  'pace',
  'danger',
  'line',
  'heading',
  'smooth',
  'stability',
  'clearance',
  'pedals',
  'steering',
  'sector',
  'lap',
  'crash',
  'stop',
  'contact',
] as const;
export const NC = COMPS.length;
const IDX: Record<string, number> = {};
COMPS.forEach((c, i) => (IDX[c] = i));

export interface CarSpec {
  params: CarParams;
  sensors: SensorConfig;
  label?: string;
}

export interface EpisodeSummary {
  car: number;
  map: string;
  reward: number;
  length: number;
  travel: number;
  progressFrac: number;
  completed: boolean;
  crashed: boolean;
  timeout: boolean;
  wrongWay: boolean;
  stalled: boolean;
  bestLap: number;
  avgSpeed: number;
  maxSpeed: number;
  comps: Float32Array;
}

export interface LapEvent {
  car: number;
  lap: number;
  time: number;
  t: number;
}

export const DONE_NONE = 0;
export const DONE_TERMINAL = 1;
export const DONE_TRUNC = 2;

class Car extends CarState {
  spec!: CarSpec;
  lay!: { r: number; offs: number[] };
  obsDim = 0;
  obs!: Float32Array;
  termObs!: Float32Array;
  rayCos!: Float64Array;
  rayDeg!: number[];
  raySin!: Float64Array;
  fwdRay = 0;
  fwd = 70; // free distance straight ahead
  loc: Locate = { idx: 0, s: 0, off: 0, tx: 1, ty: 0 };
  idx = 0;
  s = 0;
  off = 0;
  he = 0;
  prog = 0; // arc travelled relative to start line (negative when behind)
  travel = 0; // arc travelled since spawn
  goal = 0;
  t = 0;
  steps = 0;
  prevSteer = 0;
  prevAcc = 0;
  smoothE = 0;
  stuckT = 0;
  wrongT = 0;
  preSpeed = 0;
  spawnS = 0;
  lapsDone = 0;
  lapStartT = 0;
  crossedLine = false;
  lapTimes: number[] = [];
  bestLap = 0;
  trLaps = 0; // training laps (distance based)
  trLapT0 = 0;
  sector = 0;
  sectorT0 = 0;
  comps = new Float32Array(NC);
  total = 0;
  speedSum = 0;
  maxSpeed = 0;
  finished = false; // arena: car is out or finished
  finishReason = '';
  finishTime = 0;
}

export interface SimOptions {
  track: Track;
  ref: Reference;
  cars: CarSpec[];
  env: EnvConfig;
  reward: RewardConfig;
  seed?: number;
  autoReset?: boolean; // training: reset finished cars immediately
  noise?: boolean; // add sensor noise
  coach?: number; // 0..1 scale for the coach reward terms
}

export class Sim {
  track: Track;
  ref: Reference;
  env: EnvConfig;
  rw: RewardConfig;
  rng: RNG;
  cars: Car[] = [];
  n: number;
  autoReset: boolean;
  noise: boolean;
  coach: number;
  collideCarsOn: boolean;
  rewards: Float32Array;
  done: Uint8Array;
  events: EpisodeSummary[] = [];
  lapEvents: LapEvent[] = [];
  time = 0;
  private cirX: Float64Array;
  private cirY: Float64Array;
  private tmpPt = { x: 0, y: 0, tx: 0, ty: 0, k: 0, hw: 0 };
  private sectorLen: number;
  private dtp: number;
  raceLaps = 0; // arena: finish after this many line laps (0 = unlimited)

  constructor(o: SimOptions) {
    this.track = o.track;
    this.ref = o.ref;
    this.env = o.env;
    this.rw = o.reward;
    this.rng = new RNG(o.seed ?? 1);
    this.autoReset = o.autoReset ?? true;
    this.noise = o.noise ?? false;
    this.coach = o.coach ?? 1;
    this.n = o.cars.length;
    this.collideCarsOn = o.env.carCollisions && this.n > 1;
    this.rewards = new Float32Array(this.n);
    this.done = new Uint8Array(this.n);
    this.cirX = new Float64Array(this.n * CIRCLES);
    this.cirY = new Float64Array(this.n * CIRCLES);
    this.sectorLen = this.track.length / 20;
    this.dtp = this.env.dt / this.env.substeps;
    for (let i = 0; i < this.n; i++) {
      const c = new Car();
      c.spec = o.cars[i];
      c.lay = circleLayout(c.spec.params);
      const deg = resolveAngles(c.spec.sensors);
      c.rayDeg = deg;
      c.rayCos = new Float64Array(deg.length);
      c.raySin = new Float64Array(deg.length);
      let best = 1e9;
      deg.forEach((d, k) => {
        c.rayCos[k] = Math.cos(d * DEG);
        c.raySin[k] = Math.sin(d * DEG);
        if (Math.abs(d) < best) {
          best = Math.abs(d);
          c.fwdRay = k;
        }
      });
      c.obsDim = obsDimFor(c.spec.sensors);
      c.obs = new Float32Array(c.obsDim);
      c.termObs = new Float32Array(c.obsDim);
      this.cars.push(c);
    }
    for (let i = 0; i < this.n; i++) this.reset(i);
    this.refreshObs();
  }

  get obsDim(): number {
    return this.cars[0].obsDim;
  }

  /* ------------------------------------------------------------ */
  /* Spawning                                                      */
  /* ------------------------------------------------------------ */

  private place(c: Car, s0: number, lateral: number, headingJitter: number, speed: number) {
    const tr = this.track;
    const L = tr.length;
    const sw = ((s0 % L) + L) % L;
    tr.pointAt(sw, this.tmpPt);
    const p = this.tmpPt;
    c.x = p.x - p.ty * lateral;
    c.y = p.y + p.tx * lateral;
    c.th = Math.atan2(p.ty, p.tx) + headingJitter;
    c.u = speed;
    c.v = 0;
    c.r = 0;
    c.delta = 0;
    c.thr = 0;
    c.brk = 0;
    c.ax = 0;
    c.ay = 0;
    c.contact = false;
    c.impact = 0;
    c.contactTime = 0;
    c.carContact = 0;
    c.damage = 0;
    c.s = sw;
    c.idx = Math.floor(sw / tr.ds) % tr.n;
    c.loc.idx = c.idx;
    tr.locate(c.x, c.y, c.idx, c.loc);
    c.idx = c.loc.idx;
    c.s = c.loc.s;
    c.off = c.loc.off;
    c.he = wrapAngle(c.th - Math.atan2(c.loc.ty, c.loc.tx));
  }

  private resetCounters(c: Car, prog: number) {
    c.prog = prog;
    c.travel = 0;
    c.goal = this.env.laps * this.track.length;
    c.t = 0;
    c.steps = 0;
    c.prevSteer = 0;
    c.prevAcc = 0;
    c.smoothE = 0;
    c.stuckT = 0;
    c.wrongT = 0;
    c.lapsDone = 0;
    c.lapStartT = 0;
    c.crossedLine = prog >= 0;
    c.lapTimes = [];
    c.bestLap = 0;
    c.trLaps = 0;
    c.trLapT0 = 0;
    c.sector = 0;
    c.sectorT0 = 0;
    c.comps.fill(0);
    c.total = 0;
    c.speedSum = 0;
    c.maxSpeed = 0;
    c.finished = false;
    c.finishReason = '';
    c.preSpeed = 0;
    c.fwd = c.spec.sensors.range;
  }

  /** Training style reset: random pose along the track. */
  reset(i: number) {
    const c = this.cars[i];
    const tr = this.track;
    const L = tr.length;
    const random = this.rng.next() < this.env.randomStart;
    const base = random ? this.rng.range(0, L) : 0;
    const slot = (L / this.n) * i;
    let s0 = random || this.n > 1 ? base + slot : 0;
    if (!random && this.n > 1) s0 = -14 * i;
    s0 += this.n > 1 ? this.rng.range(-0.12, 0.12) * (L / this.n) : 0;
    tr.pointAt(((s0 % L) + L) % L, this.tmpPt);
    const hw = this.tmpPt.hw - c.spec.params.width / 2 - 0.4;
    const lateral = this.rng.range(-0.4, 0.4) * Math.max(0.5, hw);
    const idx = Math.floor((((s0 % L) + L) % L) / tr.ds) % tr.n;
    const speed = random ? this.rng.range(0, 0.8) * this.ref.vref[idx] : 0;
    this.place(c, s0, lateral, this.rng.range(-0.1, 0.1), speed);
    c.muScale = 1 + this.rng.range(-1, 1) * this.env.frictionJitter;
    const prog = ((s0 % L) + L) % L;
    this.resetCounters(c, s0 < 0 ? s0 : prog);
    c.spawnS = prog;
    if (s0 >= 0) c.crossedLine = false;
    this.done[i] = DONE_NONE;
  }

  /** Arena grid: slot 0 is pole position. */
  gridStart(i: number, slot: number, standing = true) {
    const c = this.cars[i];
    const row = Math.floor(slot / 2);
    const side = slot % 2 === 0 ? -1 : 1;
    const back = 10 + row * 11 + (side > 0 ? 5 : 0);
    const hw = this.track.hw[0] - c.spec.params.width / 2 - 0.6;
    const lateral = side * Math.min(hw * 0.55, 3.4);
    this.place(c, -back, lateral, 0, standing ? 0 : 12);
    c.muScale = 1;
    this.resetCounters(c, -back);
    c.spawnS = this.track.length - back;
    this.done[i] = DONE_NONE;
    this.refreshObs(i);
  }

  /* ------------------------------------------------------------ */
  /* Stepping                                                      */
  /* ------------------------------------------------------------ */

  /** actions: [steer, throttle(+)/brake(-)] per car, each in [-1, 1]. */
  step(actions: ArrayLike<number>, offset = 0) {
    const env = this.env;
    const dtp = this.dtp;
    const n = this.n;
    this.events.length = 0;
    this.lapEvents.length = 0;
    this.rewards.fill(0);
    const tr = this.track;
    const steerA = new Float64Array(n);
    const accA = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const c = this.cars[i];
      c.preSpeed = Math.hypot(c.u, c.v);
      c.contact = false;
      c.impact = 0;
      c.carContact = 0;
      steerA[i] = clamp(actions[offset + i * ACTION_DIM], -1, 1);
      accA[i] = clamp(actions[offset + i * ACTION_DIM + 1], -1, 1);
    }
    for (let sub = 0; sub < env.substeps; sub++) {
      for (let i = 0; i < n; i++) {
        const c = this.cars[i];
        if (c.finished && !this.autoReset) {
          // wrecked/finished cars roll to a stop
          stepVehicle(c, c.spec.params, 0, -0.3, dtp);
          continue;
        }
        stepVehicle(c, c.spec.params, steerA[i], accA[i], dtp);
        // cheap early-out: only test walls if close
        const hw = tr.hw[c.idx];
        if (hw - Math.abs(c.off) < 3.2 + Math.abs(c.u) * env.dt) collideWalls(c, c.spec.params, c.lay, tr);
      }
      if (this.collideCarsOn) {
        for (let i = 0; i < n; i++)
          for (let j = i + 1; j < n; j++)
            collideCars(this.cars[i], this.cars[i].spec.params, this.cars[i].lay, this.cars[j], this.cars[j].spec.params, this.cars[j].lay);
      }
    }
    this.time += env.dt;
    for (let i = 0; i < n; i++) {
      const c = this.cars[i];
      if (c.finished && !this.autoReset) {
        tr.locate(c.x, c.y, c.idx, c.loc);
        c.idx = c.loc.idx;
        c.s = c.loc.s;
        c.off = c.loc.off;
        continue;
      }
      this.evaluate(c, i, steerA[i], accA[i]);
    }
    // handle episode ends
    if (this.autoReset) {
      for (let i = 0; i < n; i++) {
        if (this.done[i] === DONE_TRUNC) this.buildObs(this.cars[i], this.cars[i].termObs);
      }
      for (let i = 0; i < n; i++) {
        if (this.done[i] !== DONE_NONE) {
          const flag = this.done[i];
          this.reset(i);
          this.done[i] = flag; // keep flag for the caller; cleared on next step
        }
      }
    }
    this.refreshObs();
  }

  private refreshObs(only = -1) {
    this.updateCircles();
    if (only >= 0) {
      this.buildObs(this.cars[only], this.cars[only].obs);
      return;
    }
    for (let i = 0; i < this.n; i++) this.buildObs(this.cars[i], this.cars[i].obs);
  }

  private updateCircles() {
    if (!this.collideCarsOn) return;
    for (let i = 0; i < this.n; i++) {
      const c = this.cars[i];
      const cth = Math.cos(c.th);
      const sth = Math.sin(c.th);
      for (let k = 0; k < CIRCLES; k++) {
        this.cirX[i * CIRCLES + k] = c.x + c.lay.offs[k] * cth;
        this.cirY[i * CIRCLES + k] = c.y + c.lay.offs[k] * sth;
      }
    }
  }

  /* ------------------------------------------------------------ */
  /* Observation                                                   */
  /* ------------------------------------------------------------ */

  private buildObs(c: Car, out: Float32Array) {
    const tr = this.track;
    const sn = c.spec.sensors;
    const range = sn.range;
    const cth = Math.cos(c.th);
    const sth = Math.sin(c.th);
    let k = 0;
    const nr = c.rayDeg.length;
    const detect = sn.detectCars && this.collideCarsOn;
    const noise = this.noise ? sn.noise : 0;
    const me = this.cars.indexOf(c);
    for (let r = 0; r < nr; r++) {
      const dx = cth * c.rayCos[r] - sth * c.raySin[r];
      const dy = sth * c.rayCos[r] + cth * c.raySin[r];
      let d = tr.raycast(c.x, c.y, dx, dy, range);
      if (detect) {
        for (let j = 0; j < this.n; j++) {
          if (j === me) continue;
          const oc = this.cars[j];
          const ddx = oc.x - c.x;
          const ddy = oc.y - c.y;
          if (ddx * ddx + ddy * ddy > (range + 4) * (range + 4)) continue;
          for (let q = 0; q < CIRCLES; q++) {
            const ex = this.cirX[j * CIRCLES + q] - c.x;
            const ey = this.cirY[j * CIRCLES + q] - c.y;
            const tca = ex * dx + ey * dy;
            if (tca <= 0) continue;
            const d2 = ex * ex + ey * ey - tca * tca;
            const rr = oc.lay.r;
            if (d2 >= rr * rr) continue;
            const t = tca - Math.sqrt(rr * rr - d2);
            if (t > 0 && t < d) d = t;
          }
        }
      }
      if (r === c.fwdRay) c.fwd = d;
      let v = d / range;
      if (noise) v += noise * this.rng.normal();
      out[k++] = v;
    }
    const p = c.spec.params;
    if (sn.imu) {
      out[k++] = clamp(c.u / 40, -1, 2);
      out[k++] = clamp(c.v / 6, -2, 2);
      out[k++] = clamp(c.r / 2, -2, 2);
      out[k++] = c.delta / p.maxSteer;
      out[k++] = clamp(c.ax / (p.mu * G), -2, 2);
      out[k++] = clamp(c.ay / (p.mu * G), -2, 2);
    }
    out[k++] = c.prevSteer;
    out[k++] = c.prevAcc;
    if (sn.lane) {
      const hw = tr.hw[c.idx];
      out[k++] = clamp(c.off / hw, -2, 2);
      out[k++] = Math.sin(c.he);
      out[k++] = Math.cos(c.he);
      out[k++] = hw / 10;
    }
    if (sn.lookahead) {
      const pt = this.tmpPt;
      const dists = [10, 25, 50];
      for (let q = 0; q < dists.length; q++) {
        tr.pointAt(c.s + dists[q], pt);
        const dx = pt.x - c.x;
        const dy = pt.y - c.y;
        out[k++] = clamp((dx * cth + dy * sth) / 60, -2, 2);
        out[k++] = clamp((-dx * sth + dy * cth) / 60, -2, 2);
      }
      const kd = [8, 20, 40, 70];
      for (let q = 0; q < kd.length; q++) {
        tr.pointAt(c.s + kd[q], pt);
        out[k++] = clamp(pt.k * 40, -3, 3);
      }
    }
    if (sn.lookFar) {
      // long-range pace notes: what the road does 100-200 m ahead and how fast it can be taken
      const pt = this.tmpPt;
      const far = [100, 140, 200];
      for (let q = 0; q < far.length; q++) {
        tr.pointAt(c.s + far[q], pt);
        out[k++] = clamp(pt.k * 40, -3, 3);
      }
      const sd = [30, 60, 100, 150, 220];
      const u = c.u;
      for (let q = 0; q < sd.length; q++) {
        const sw = (((c.s + sd[q]) % tr.length) + tr.length) % tr.length;
        const ii = Math.min(tr.n - 1, Math.floor(sw / tr.ds));
        out[k++] = clamp((this.ref.vref[ii] - u) / 40, -2, 2);
      }
    }
  }

  /* ------------------------------------------------------------ */
  /* The judge                                                     */
  /* ------------------------------------------------------------ */

  private evaluate(c: Car, i: number, steer: number, acc: number) {
    const tr = this.track;
    const ref = this.ref;
    const rw = this.rw;
    const env = this.env;
    const dt = env.dt;
    const p = c.spec.params;
    const L = tr.length;
    const n = tr.n;
    const comps = c.comps;

    // --- geometry / progress
    tr.locate(c.x, c.y, c.idx, c.loc);
    let ds = c.loc.s - c.s;
    if (ds > L / 2) ds -= L;
    else if (ds < -L / 2) ds += L;
    c.s = c.loc.s;
    c.idx = c.loc.idx;
    c.off = c.loc.off;
    c.prog += ds;
    c.travel += ds;
    c.he = wrapAngle(c.th - Math.atan2(c.loc.ty, c.loc.tx));
    c.t += dt;
    c.steps++;
    const speed = Math.hypot(c.u, c.v);
    c.speedSum += speed;
    if (speed > c.maxSpeed) c.maxSpeed = speed;
    const u = Math.max(0, c.u);
    const hw = tr.hw[c.idx];
    const vref = ref.vref[c.idx];
    const lock = p.maxSteer / (1 + (c.u / p.steerLimiter) * (c.u / p.steerLimiter));

    const val = new Float64Array(NC);
    val[IDX.progress] = ds / 10;
    val[IDX.time] = -dt;

    // pace: was that the right speed for this part of the road?
    const rho = u / vref;
    const g = 1 - Math.min(3, Math.pow((rho - 1) / (rho > 1 ? 0.25 : 0.45), 2));
    val[IDX.pace] = g * dt;

    // danger: given what is ahead, can the car still slow down in time?
    let req = 0;
    const horizon = Math.min(Math.floor(n / 2), Math.floor(170 / tr.ds));
    const u2 = u * u;
    for (let q = 2; q < horizon; q += 2) {
      const j = (c.idx + q) % n;
      const need = (u2 - ref.v2[j]) / (2 * q * tr.ds);
      if (need > req) req = need;
    }
    const risk = req / ref.aBrake;
    val[IDX.danger] = -Math.min(4, Math.max(0, risk - 0.85) * 6) * dt;

    // racing line quality
    const e = c.off - ref.off[c.idx];
    const sigma = Math.max(0.9, 0.4 * hw);
    val[IDX.line] = (Math.exp(-(e / sigma) * (e / sigma)) - 0.45) * dt * clamp(u / 12, 0, 1);

    // heading
    const ch = Math.cos(c.he);
    val[IDX.heading] = (ch - 0.8) * dt * clamp(u / 6, 0, 1);
    if (ch < -0.25 && u > 1.5) c.wrongT += dt;
    else c.wrongT = Math.max(0, c.wrongT - dt);

    // smooth hands
    const dSteer = steer - c.prevSteer;
    const dAcc = acc - c.prevAcc;
    c.smoothE += (Math.abs(dSteer) - c.smoothE) * 0.1;
    val[IDX.smooth] = -(dSteer * dSteer * 3 + 0.3 * dAcc * dAcc + 4 * c.smoothE * c.smoothE) * dt;

    // stability: slip & spin
    const beta = Math.atan2(c.v, Math.max(Math.abs(c.u), 3));
    const exB = Math.max(0, Math.abs(beta) - 0.12);
    const yawErr = Math.max(0, Math.abs(c.r - u * tr.curv[c.idx]) - 0.5);
    val[IDX.stability] = -((exB * 6) * (exB * 6) + yawErr * yawErr) * dt;

    // clearance: distance to the walls + time to collision
    const wEff = (p.width / 2) * Math.abs(ch) + (p.length / 2) * Math.abs(Math.sin(c.he));
    const gap = hw - Math.abs(c.off) - wEff;
    let clr = 0;
    if (gap < 1.2) {
      const q = 1 - Math.max(gap, 0) / 1.2;
      clr -= q * q * (0.3 + u / 20) * dt * 3;
    }
    const ttc = (c.fwd - p.length / 2) / Math.max(u, 0.5);
    if (ttc < 0.7 && u > 4) clr -= (1 - ttc / 0.7) * (1 - ttc / 0.7) * dt * 2;
    val[IDX.clearance] = clr;

    // coach: was this particular move right?
    const coach = this.coach;
    if (coach > 0) {
      const want = risk > 1 ? -1 : clamp((1 - rho) * 3, -1, 1);
      const errA = Math.max(0, Math.abs(acc - want) - 0.2);
      val[IDX.pedals] = clamp(0.5 - errA * 2, -1, 0.5) * dt * coach;
      const Ld = clamp(0.28 * u + 5, 5, 28);
      const j = (c.idx + Math.round(Ld / tr.ds)) % n;
      const dx = ref.px[j] - c.x;
      const dy = ref.py[j] - c.y;
      const cth = Math.cos(c.th);
      const sth = Math.sin(c.th);
      const lx = dx * cth + dy * sth;
      const ly = -dx * sth + dy * cth;
      const alpha = Math.atan2(ly, Math.max(lx, 0.5));
      const dStar = Math.atan((2 * (p.a + p.b) * Math.sin(alpha)) / Ld);
      const aStar = clamp(dStar / lock, -1, 1);
      val[IDX.steering] = clamp(0.5 - Math.abs(steer - aStar) * 2.2, -1, 0.5) * dt * coach;
    }

    // sector timing against the reference
    const secIdx = Math.floor(c.travel / this.sectorLen);
    while (c.sector < secIdx) {
      const a = c.spawnS + c.sector * this.sectorLen;
      const b = a + this.sectorLen;
      const tRef = this.refTime(b) - this.refTime(a);
      const tAct = c.t - c.sectorT0;
      c.sectorT0 = c.t;
      c.sector++;
      if (tRef > 0.01) val[IDX.sector] += 0.3 + clamp((tRef - tAct) / tRef, -0.6, 0.6);
    }

    // laps (distance based for training; line based for races)
    const trLap = Math.floor(c.travel / L);
    while (c.trLaps < trLap) {
      const lapT = c.t - c.trLapT0;
      c.trLapT0 = c.t;
      c.trLaps++;
      // weight for this component is rw.lap, so express the fast-lap bonus relative to it
      val[IDX.lap] += 1 + (rw.lapTime / Math.max(rw.lap, 1e-6)) * clamp(ref.lapTime / Math.max(lapT, 1), 0, 1.5);
    }
    if (!c.crossedLine && c.prog >= 0) {
      c.crossedLine = true;
      c.lapStartT = c.t;
    }
    const lineLaps = c.crossedLine ? Math.max(0, Math.floor(c.prog / L)) : 0;
    while (c.lapsDone < lineLaps) {
      c.lapsDone++;
      const lt = c.t - c.lapStartT;
      c.lapStartT = c.t;
      c.lapTimes.push(lt);
      if (c.bestLap === 0 || lt < c.bestLap) c.bestLap = lt;
      this.lapEvents.push({ car: i, lap: c.lapsDone, time: lt, t: this.time });
    }

    // car to car contact
    if (c.carContact > 0) val[IDX.contact] = -c.carContact;

    // --- termination
    let crashed = false;
    if (c.contact) c.contactTime += dt;
    else c.contactTime = Math.max(0, c.contactTime - dt * 2);
    if (env.crashMode === 'terminate') {
      if (c.impact > env.crashImpact || c.contactTime > 0.5) crashed = true;
    } else {
      if (c.contact) val[IDX.crash] -= (rw.crash * 0.02 * (1 + c.impact)) / Math.max(rw.crash, 1e-6);
      if (c.damage > env.damageLimit) crashed = true;
    }
    let stalled = false;
    if (c.t > 2 && speed < 1.0) c.stuckT += dt;
    else c.stuckT = Math.max(0, c.stuckT - dt);
    if (c.stuckT > 3) stalled = true;
    const wrong = c.wrongT > 1.5;
    const completed = this.raceLaps > 0 ? c.lapsDone >= this.raceLaps : c.travel >= c.goal && this.autoReset;
    const timeout = c.t >= env.maxSeconds;

    let flag = DONE_NONE;
    if (crashed) {
      val[IDX.crash] = -(1 + (rw.crashSpeed / Math.max(rw.crash, 1e-6)) * (c.preSpeed / 10) * (c.preSpeed / 10));
      flag = DONE_TERMINAL;
    } else if (wrong) {
      val[IDX.stop] = -1;
      flag = DONE_TERMINAL;
    } else if (stalled) {
      val[IDX.stop] = -1;
      flag = DONE_TERMINAL;
    } else if (completed || timeout) {
      flag = DONE_TRUNC;
    }

    // weights -> reward
    let r = 0;
    const W = [
      rw.progress,
      rw.time,
      rw.pace,
      rw.danger,
      rw.line,
      rw.heading,
      rw.smooth,
      rw.stability,
      rw.clearance,
      rw.pedals,
      rw.steering,
      rw.sector,
      rw.lap,
      rw.crash,
      wrong ? rw.wrongWay : rw.stall,
      rw.contact,
    ];
    for (let q = 0; q < NC; q++) {
      const w = W[q];
      const contrib = val[q] * w * rw.scale;
      comps[q] += contrib;
      r += contrib;
    }
    c.total += r;
    this.rewards[i] = r;
    c.prevSteer = steer;
    c.prevAcc = acc;

    this.done[i] = flag;
    if (flag !== DONE_NONE) {
      const sum: EpisodeSummary = {
        car: i,
        map: this.track.def.id,
        reward: c.total,
        length: c.steps,
        travel: c.travel,
        progressFrac: clamp(c.travel / Math.max(1, c.goal), 0, 1),
        completed: completed,
        crashed,
        timeout: timeout && !completed,
        wrongWay: wrong,
        stalled,
        bestLap: c.bestLap,
        avgSpeed: c.speedSum / Math.max(1, c.steps),
        maxSpeed: c.maxSpeed,
        comps: Float32Array.from(comps),
      };
      this.events.push(sum);
      if (!this.autoReset) {
        c.finished = true;
        c.finishTime = c.t;
        c.finishReason = crashed ? 'crash' : wrong ? 'wrong way' : stalled ? 'stalled' : completed ? 'finished' : 'time';
      }
    }
  }

  /** cumulative reference time at an unwrapped arc length */
  private refTime(s: number): number {
    const L = this.track.length;
    const laps = Math.floor(s / L);
    const f = (s - laps * L) / this.track.ds;
    const i = Math.min(this.track.n - 1, Math.floor(f));
    const t = f - i;
    return laps * this.ref.lapTime + this.ref.tcum[i] + (this.ref.tcum[i + 1] - this.ref.tcum[i]) * t;
  }

  /** Public view for rendering / telemetry. */
  carView(i: number) {
    const c = this.cars[i];
    return c;
  }
}
