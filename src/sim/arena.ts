import { DEFAULT_SETTINGS, type CarParams, type Settings } from '../core/settings';
import { getTrack, type MapDef, type Track } from '../core/track';
import { DONE_NONE, Sim, type CarSpec } from '../core/sim';
import { BrainPolicy, type BrainFile } from '../rl/brain';
import { deepClone } from '../core/util';

export interface Entrant {
  key: string;
  brain: BrainFile;
  name: string;
  color: string;
}

export interface ArenaOptions {
  laps: number;
  collisions: boolean; // real car-to-car collisions, or ghost
  ownCars: boolean; // each brain keeps its own car setup
  standing: boolean;
  settings: Settings;
  crash: 'bounce' | 'out'; // soft crashes (cars keep racing) or crash = out
  carOverride?: CarParams;
  seed?: number;
}

export interface Standing {
  idx: number;
  name: string;
  color: string;
  pos: number;
  lap: number;
  lapsDone: number;
  last: number;
  best: number;
  speed: number;
  prog: number;
  finished: boolean;
  reason: string;
  finishTime: number;
  gap: number;
  damage: number;
}

export class Arena {
  sim: Sim;
  track: Track;
  policies: BrainPolicy[];
  acts: Float32Array;
  entrants: Entrant[];
  opts: ArenaOptions;
  time = 0;
  stepCount = 0;
  over = false;
  finishOrder: number[] = [];
  lastLap: number[];

  constructor(def: MapDef, entrants: Entrant[], opts: ArenaOptions) {
    this.opts = opts;
    this.entrants = entrants;
    this.track = getTrack(def);
    const s = opts.settings ?? DEFAULT_SETTINGS;
    const env = deepClone(s.env);
    env.carCollisions = opts.collisions;
    env.maxSeconds = 3600;
    env.crashMode = 'soft';
    env.damageLimit = opts.crash === 'out' ? 0.6 : 1e9;
    env.crashImpact = 1e9;
    env.randomStart = 0;
    env.frictionJitter = 0;
    const base = opts.carOverride ?? s.car;
    const specs: CarSpec[] = entrants.map((e) => ({
      params: opts.ownCars ? e.brain.car : base,
      sensors: { ...e.brain.sensors, detectCars: true },
      label: e.name,
    }));
    const ref = this.track.reference(specs[0].params, s.reward.aggression);
    this.sim = new Sim({ track: this.track, ref, cars: specs, env, reward: s.reward, seed: opts.seed ?? 5, autoReset: false, noise: false, coach: 0 });
    this.sim.raceLaps = Math.max(1, opts.laps);
    this.policies = entrants.map((e) => new BrainPolicy(e.brain));
    this.acts = new Float32Array(entrants.length * 2);
    this.lastLap = entrants.map(() => 0);
    this.sim.collideCarsOn = opts.collisions && entrants.length > 1;
    this.placeOnGrid();
  }

  placeOnGrid() {
    for (let i = 0; i < this.entrants.length; i++) this.sim.gridStart(i, i, this.opts.standing);
    this.time = 0;
    this.stepCount = 0;
    this.over = false;
    this.finishOrder = [];
  }

  get n() {
    return this.entrants.length;
  }

  step() {
    if (this.over) return;
    const sim = this.sim;
    for (let i = 0; i < this.n; i++) {
      if (sim.cars[i].finished) {
        this.acts[i * 2] = 0;
        this.acts[i * 2 + 1] = -0.3;
      } else this.policies[i].act(sim.cars[i].obs, this.acts, i * 2);
    }
    sim.step(this.acts);
    this.stepCount++;
    this.time += sim.env.dt;
    for (let i = 0; i < this.n; i++) {
      const c = sim.cars[i];
      if (c.finished && !this.finishOrder.includes(i)) this.finishOrder.push(i);
    }
    if (sim.cars.every((c) => c.finished)) this.over = true;
    // when someone finished, the others get a limited time to finish too
    if (!this.over && this.finishOrder.length > 0) {
      const first = sim.cars[this.finishOrder[0]].finishTime;
      if (this.time - first > 45) {
        for (const c of sim.cars)
          if (!c.finished) {
            c.finished = true;
            c.finishReason = 'did not finish';
            c.finishTime = this.time;
          }
        this.over = true;
      }
    }
  }

  standings(): Standing[] {
    const L = this.track.length;
    const sim = this.sim;
    const rows: Standing[] = this.entrants.map((e, i) => {
      const c = sim.cars[i];
      const lap = Math.min(this.opts.laps, Math.max(0, Math.floor(Math.max(0, c.prog) / L)) + 1);
      return {
        idx: i,
        name: e.name,
        color: e.color,
        pos: 0,
        lap,
        lapsDone: c.lapsDone,
        last: c.lapTimes.length ? c.lapTimes[c.lapTimes.length - 1] : 0,
        best: c.bestLap,
        speed: Math.hypot(c.u, c.v),
        prog: c.prog,
        finished: c.finished,
        reason: c.finishReason,
        finishTime: c.finishTime,
        gap: 0,
        damage: c.damage,
      };
    });
    rows.sort((a, b) => {
      const fa = a.finished && a.reason === 'finished';
      const fb = b.finished && b.reason === 'finished';
      if (fa && fb) return a.finishTime - b.finishTime;
      if (fa) return -1;
      if (fb) return 1;
      return b.prog - a.prog;
    });
    rows.forEach((r, i) => {
      r.pos = i + 1;
      if (i > 0) {
        const lead = rows[0];
        if (lead.finished && r.finished && r.reason === 'finished') r.gap = r.finishTime - lead.finishTime;
        else r.gap = Math.max(0, (lead.prog - r.prog) / Math.max(8, r.speed));
      }
    });
    return rows;
  }

  rayView(i: number): { ang: number[]; dist: number[] } {
    const c = this.sim.cars[i];
    const range = c.spec.sensors.range;
    const ang: number[] = [];
    const dist: number[] = [];
    for (let k = 0; k < c.rayDeg.length; k++) {
      const a = c.th + (c.rayDeg[k] * Math.PI) / 180;
      const d = this.track.raycast(c.x, c.y, Math.cos(a), Math.sin(a), range);
      ang.push((c.rayDeg[k] * Math.PI) / 180);
      dist.push(d >= range - 1e-6 ? 1e9 : d);
    }
    return { ang, dist };
  }
}

export interface BenchResult {
  brain: string;
  map: string;
  laps: number;
  lapTimes: number[];
  best: number;
  avg: number;
  total: number;
  topSpeed: number;
  avgSpeed: number;
  completed: boolean;
  reason: string;
  idealLap: number;
  paceVsIdeal: number; // best lap vs physical reference, 1 = reference
  simStepsPerSec: number;
  wallSeconds: number;
}

/** Headless, as fast as possible, yielding to the UI every few ms. */
export async function benchmarkBrain(
  def: MapDef,
  brain: BrainFile,
  laps: number,
  settings: Settings,
  ownCar: boolean,
  onProgress?: (frac: number, text: string) => void,
  cancel?: { stop: boolean },
): Promise<BenchResult> {
  const arena = new Arena(def, [{ key: 'b', brain, name: brain.name, color: '#33e0a1' }], {
    laps,
    collisions: false,
    ownCars: ownCar,
    standing: true,
    settings,
    crash: 'out',
  });
  const t0 = performance.now();
  let tSlice = t0;
  const maxSteps = Math.ceil((arena.sim.ref.lapTime * laps * 6 + 60) / arena.sim.env.dt);
  while (!arena.over && arena.stepCount < maxSteps) {
    arena.step();
    if ((arena.stepCount & 63) === 0 && performance.now() - tSlice > 12) {
      onProgress?.(Math.min(0.99, Math.max(arena.sim.cars[0].prog, 0) / (arena.track.length * laps)), `Lap ${arena.sim.cars[0].lapsDone + 1}/${laps}`);
      await new Promise((r) => setTimeout(r, 0));
      tSlice = performance.now();
      if (cancel?.stop) break;
    }
  }
  const c = arena.sim.cars[0];
  const wall = (performance.now() - t0) / 1000;
  const lapTimes = [...c.lapTimes];
  const best = lapTimes.length ? Math.min(...lapTimes) : 0;
  const ideal = arena.sim.ref.lapTime;
  return {
    brain: brain.name,
    map: def.name,
    laps,
    lapTimes,
    best,
    avg: lapTimes.length ? lapTimes.reduce((a, b) => a + b, 0) / lapTimes.length : 0,
    total: lapTimes.reduce((a, b) => a + b, 0),
    topSpeed: c.maxSpeed,
    avgSpeed: c.speedSum / Math.max(1, c.steps),
    completed: c.lapsDone >= laps,
    reason: c.finishReason || (cancel?.stop ? 'cancelled' : 'time'),
    idealLap: ideal,
    paceVsIdeal: best > 0 ? ideal / best : 0,
    simStepsPerSec: arena.stepCount / Math.max(0.001, wall),
    wallSeconds: wall,
  };
}

export { DONE_NONE };
