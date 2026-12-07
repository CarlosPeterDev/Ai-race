import { b64ToF32, checksumF32, f32ToB64, uid } from '../core/util';
import { obsDimFor, resolveAngles, type CarParams, type SensorConfig, defaultSettings } from '../core/settings';
import { ActorCritic, RunningStat, makeLayout, normState, type Layout } from './policy';
import type { Trainer } from './trainer';

export interface BrainFile {
  format: 'ai-race-brain';
  version: 1;
  id: string;
  name: string;
  created: number;
  obsDim: number;
  hidden: number[];
  sensors: SensorConfig;
  car: CarParams;
  theta: string;
  checksum: string;
  norm: { n: number; mean: number[]; m2: number[] };
  meta: {
    steps: number;
    iterations: number;
    score: number;
    records: Record<string, number>;
    note?: string;
  };
}

export function brainFromTrainer(tr: Trainer, which: 'best' | 'current', name: string): BrainFile {
  const useBest = which === 'best' && tr.best;
  const theta = useBest ? tr.best!.theta : tr.theta;
  const norm = useBest ? tr.best!.obsStat : tr.obsStat;
  const sensors = { ...tr.s.sensors, angles: resolveAngles(tr.s.sensors) };
  return {
    format: 'ai-race-brain',
    version: 1,
    id: uid('brain'),
    name,
    created: Date.now(),
    obsDim: tr.lay.obsDim,
    hidden: [...tr.lay.hidden],
    sensors,
    car: { ...tr.s.car },
    theta: f32ToB64(theta),
    checksum: checksumF32(theta),
    norm: norm.toJSON(),
    meta: {
      steps: tr.steps,
      iterations: useBest ? tr.best!.it : tr.it,
      score: useBest ? tr.best!.score : tr.lastEvalScore,
      records: { ...tr.records },
    },
  };
}

export interface BrainCheck {
  brain: BrainFile | null;
  errors: string[];
  warnings: string[];
}

export function parseBrain(raw: any): BrainCheck {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (!raw || typeof raw !== 'object' || raw.format !== 'ai-race-brain') {
    return { brain: null, errors: ['This is not an Ai-Race brain file.'], warnings };
  }
  try {
    const def = defaultSettings();
    const sensors: SensorConfig = { ...def.sensors, lookFar: false, ...(raw.sensors ?? {}) };
    const car: CarParams = { ...def.car, ...(raw.car ?? {}) };
    const hidden: number[] = Array.isArray(raw.hidden) ? raw.hidden.map(Number) : [];
    if (!hidden.length || hidden.some((h) => !(h >= 4 && h <= 2048))) errors.push('Invalid network size.');
    const obsDim = obsDimFor(sensors);
    if (raw.obsDim !== obsDim) errors.push(`Observation size mismatch (file ${raw.obsDim}, sensors ${obsDim}).`);
    if (errors.length) return { brain: null, errors, warnings };
    const lay = makeLayout(obsDim, hidden);
    const th = b64ToF32(String(raw.theta || ''));
    if (th.length !== lay.total) errors.push(`Weights have the wrong size (${th.length} vs ${lay.total}).`);
    else {
      for (let i = 0; i < th.length; i++) {
        if (!isFinite(th[i])) {
          errors.push('Weights contain invalid numbers.');
          break;
        }
      }
      if (!errors.length && raw.checksum && checksumF32(th) !== raw.checksum) errors.push('Checksum failed: the file is damaged.');
    }
    const norm = raw.norm;
    if (!norm || !Array.isArray(norm.mean) || norm.mean.length !== obsDim || !Array.isArray(norm.m2) || norm.m2.length !== obsDim) {
      errors.push('Observation normaliser is missing or has the wrong size.');
    }
    if (errors.length) return { brain: null, errors, warnings };
    const brain: BrainFile = {
      format: 'ai-race-brain',
      version: 1,
      id: typeof raw.id === 'string' && raw.id ? raw.id : uid('brain'),
      name: String(raw.name || 'Imported brain').slice(0, 60),
      created: Number(raw.created) || Date.now(),
      obsDim,
      hidden,
      sensors: { ...sensors, angles: resolveAngles(sensors) },
      car,
      theta: raw.theta,
      checksum: checksumF32(th),
      norm: { n: Number(norm.n) || 1, mean: norm.mean.map(Number), m2: norm.m2.map(Number) },
      meta: {
        steps: Number(raw.meta?.steps) || 0,
        iterations: Number(raw.meta?.iterations) || 0,
        score: Number(raw.meta?.score) || 0,
        records: raw.meta?.records && typeof raw.meta.records === 'object' ? raw.meta.records : {},
        note: raw.meta?.note ? String(raw.meta.note).slice(0, 200) : undefined,
      },
    };
    return { brain, errors, warnings };
  } catch (e: any) {
    return { brain: null, errors: [`Could not read brain: ${e?.message ?? e}`], warnings };
  }
}

/** Deterministic inference wrapper. */
export class BrainPolicy {
  net: ActorCritic;
  mean: Float32Array;
  invStd: Float32Array;
  lay: Layout;
  private buf: Float32Array;
  constructor(public brain: BrainFile) {
    this.lay = makeLayout(brain.obsDim, brain.hidden);
    this.net = new ActorCritic(this.lay, b64ToF32(brain.theta));
    const ns = normState(RunningStat.from(brain.norm));
    this.mean = ns.mean;
    this.invStd = ns.invStd;
    this.buf = new Float32Array(brain.obsDim);
  }
  act(obs: ArrayLike<number>, out: Float32Array | number[], o = 0) {
    const b = this.buf;
    for (let i = 0; i < b.length; i++) {
      let v = (obs[i] - this.mean[i]) * this.invStd[i];
      v = v > 10 ? 10 : v < -10 ? -10 : v;
      b[i] = v;
    }
    const m = this.net.act(b);
    out[o] = m[0];
    out[o + 1] = m[1];
  }
}
