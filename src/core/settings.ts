import { deepClone } from './util';

/* ------------------------------------------------------------------ */
/* Types                                                              */
/* ------------------------------------------------------------------ */

export interface CarParams {
  mass: number; // kg
  inertia: number; // kg m^2 (yaw)
  a: number; // CG -> front axle (m)
  b: number; // CG -> rear axle (m)
  length: number; // m
  width: number; // m
  mu: number; // tyre friction coefficient
  tireStiff: number; // Pacejka-like B factor (higher = sharper tyres)
  power: number; // W
  engineForce: number; // N, max traction force at low speed
  brakeForce: number; // N, total
  brakeBias: number; // fraction of braking on the front axle
  drag: number; // 0.5*rho*Cd*A
  rollRes: number; // rolling resistance coefficient
  maxSteer: number; // rad, physical steering lock
  steerRate: number; // rad/s servo speed
  maxSpeed: number; // m/s governor
  downforce: number; // N per (m/s)^2
  steerLimiter: number; // speed (m/s) at which usable lock is halved
}

export interface SensorConfig {
  count: number; // number of distance sensors (>= 7)
  angles?: number[]; // optional custom ray angles in degrees (0 = straight ahead)
  range: number; // m
  imu: boolean; // speed, slip, yaw rate, accelerations
  lane: boolean; // lateral offset + heading error to the road
  lookahead: boolean; // road geometry ahead (GPS / pace-note style)
  lookFar?: boolean; // long range pace notes: far curvature + safe speed ahead (missing = off, keeps old brains valid)
  detectCars: boolean; // rays also hit other cars
  noise: number; // observation noise (fraction), training only
}

export interface EnvConfig {
  dt: number; // control step (s)
  substeps: number; // physics substeps per control step
  maxSeconds: number; // episode time limit
  laps: number; // training goal: laps to travel from the spawn point
  crashMode: 'terminate' | 'soft';
  crashImpact: number; // m/s normal impact speed that counts as a crash
  damageLimit: number; // soft mode: kJ of accumulated damage before the car is out
  carCollisions: boolean; // true = real car-to-car collisions, false = ghost
  carsPerEnv: number; // cars sharing one world while training
  randomStart: number; // probability of a random spawn point (else start line)
  frictionJitter: number; // +/- fraction of tyre grip randomised per episode
}

export interface RewardConfig {
  progress: number; // distance covered along the road
  time: number; // time penalty
  pace: number; // "was that the right speed for this part of the track"
  danger: number; // predictive: can the car still brake for what is ahead?
  line: number; // racing line quality (use the whole road, apex, exit)
  heading: number; // pointing along the road
  smooth: number; // calm hands: no zig-zag, no pedal stabbing
  stability: number; // slip / spin control
  clearance: number; // margin to walls & time-to-collision
  pedals: number; // coach: throttle/brake decision quality
  steering: number; // coach: steering decision quality
  sector: number; // sector time vs reference
  lap: number; // lap completion bonus
  lapTime: number; // extra for fast laps
  crash: number; // crash penalty
  crashSpeed: number; // extra crash penalty with speed
  wrongWay: number;
  stall: number;
  contact: number; // car-to-car contact penalty
  aggression: number; // 0.7 cautious .. 1.0 on the limit (reference pace)
  coachFade: boolean; // coach rewards fade out as the car masters the tracks
  scale: number; // global reward scale
}

export interface NetConfig {
  hidden: number[];
}

export interface PPOConfig {
  lr: number;
  gamma: number;
  lambda: number;
  clip: number;
  epochs: number;
  minibatches: number; // per worker per epoch
  entropy: number;
  vf: number;
  maxGradNorm: number;
  targetKL: number;
  adaptiveLR: boolean;
  logStd0: number;
  minStd: number; // floor for action noise so exploration never dies
}

export interface ESConfig {
  population: number; // number of antithetic pairs *2
  sigma: number;
  lr: number;
  episodes: number;
  warmIterations: number; // used by hybrid mode
}

export interface TrainConfig {
  mode: 'ppo' | 'es' | 'hybrid';
  workers: number; // 0 = auto
  envsPerWorker: number;
  stepsPerEnv: number;
  curriculum: boolean;
  randomMapFraction: number; // share of procedurally generated tracks
  evalEvery: number; // iterations
  autosaveSec: number;
  maxSteps: number; // 0 = unlimited
}

export interface Settings {
  car: CarParams;
  sensors: SensorConfig;
  env: EnvConfig;
  reward: RewardConfig;
  net: NetConfig;
  ppo: PPOConfig;
  es: ESConfig;
  train: TrainConfig;
}

/* ------------------------------------------------------------------ */
/* Defaults                                                           */
/* ------------------------------------------------------------------ */

export const DEFAULT_SETTINGS: Settings = {
  car: {
    mass: 1100,
    inertia: 1700,
    a: 1.3,
    b: 1.4,
    length: 4.4,
    width: 1.85,
    mu: 1.15,
    tireStiff: 10,
    power: 150000,
    engineForce: 7000,
    brakeForce: 12000,
    brakeBias: 0.72,
    drag: 0.4,
    rollRes: 0.012,
    maxSteer: 0.55,
    steerRate: 2.6,
    maxSpeed: 70,
    downforce: 0.6,
    steerLimiter: 32,
  },
  sensors: {
    count: 13,
    range: 70,
    imu: true,
    lane: true,
    lookahead: true,
    lookFar: true,
    detectCars: true,
    noise: 0.01,
  },
  env: {
    dt: 1 / 30,
    substeps: 3,
    maxSeconds: 80,
    laps: 1,
    crashMode: 'terminate',
    crashImpact: 1.2,
    damageLimit: 40,
    carCollisions: false,
    carsPerEnv: 1,
    randomStart: 0.85,
    frictionJitter: 0.08,
  },
  reward: {
    progress: 1.0,
    time: 0.05,
    pace: 0.6,
    danger: 1.2,
    line: 0.35,
    heading: 0.25,
    smooth: 0.35,
    stability: 0.6,
    clearance: 0.5,
    pedals: 0.35,
    steering: 0.35,
    sector: 1.0,
    lap: 8,
    lapTime: 8,
    crash: 10,
    crashSpeed: 1.5,
    wrongWay: 5,
    stall: 6,
    contact: 0.5,
    aggression: 0.9,
    coachFade: true,
    scale: 0.2,
  },
  net: { hidden: [64, 64] },
  ppo: {
    lr: 3e-4,
    gamma: 0.995,
    lambda: 0.95,
    clip: 0.2,
    epochs: 3,
    minibatches: 4,
    entropy: 0.002,
    vf: 0.5,
    maxGradNorm: 1.0,
    targetKL: 0.03,
    adaptiveLR: true,
    logStd0: -0.8,
    minStd: 0.2,
  },
  es: { population: 64, sigma: 0.05, lr: 0.03, episodes: 2, warmIterations: 30 },
  train: {
    mode: 'ppo',
    workers: 0,
    envsPerWorker: 16,
    stepsPerEnv: 128,
    curriculum: true,
    randomMapFraction: 0.2,
    evalEvery: 5,
    autosaveSec: 20,
    maxSteps: 0,
  },
};

export function defaultSettings(): Settings {
  return deepClone(DEFAULT_SETTINGS);
}

/* ------------------------------------------------------------------ */
/* Spec table: drives the settings UI, validation and the AI prompt   */
/* ------------------------------------------------------------------ */

export interface SettingSpec {
  path: string;
  label: string;
  group: string;
  min: number;
  max: number;
  step: number;
  int?: boolean;
  desc: string;
}

const S = (
  path: string,
  label: string,
  group: string,
  min: number,
  max: number,
  step: number,
  desc: string,
  int = false,
): SettingSpec => ({ path, label, group, min, max, step, desc, int });

export const SETTING_SPECS: SettingSpec[] = [
  S('car.mass', 'Mass (kg)', 'Car physics', 400, 3000, 10, 'Heavier = more inertia, slower to turn/brake'),
  S('car.inertia', 'Yaw inertia', 'Car physics', 300, 6000, 10, 'Resistance to rotating; higher = more stable, less agile'),
  S('car.mu', 'Tyre grip (mu)', 'Car physics', 0.5, 2.2, 0.01, 'Friction coefficient of the tyres'),
  S('car.tireStiff', 'Tyre sharpness', 'Car physics', 4, 18, 0.5, 'How quickly tyres build lateral force; high = twitchy'),
  S('car.power', 'Engine power (W)', 'Car physics', 30000, 600000, 5000, 'Peak power'),
  S('car.engineForce', 'Max traction force (N)', 'Car physics', 2000, 20000, 100, 'Launch force limit'),
  S('car.brakeForce', 'Brake force (N)', 'Car physics', 3000, 30000, 100, 'Total braking force'),
  S('car.brakeBias', 'Brake bias (front)', 'Car physics', 0.5, 0.9, 0.01, 'Share of braking on the front axle; too low and the rear locks and spins'),
  S('car.drag', 'Air drag', 'Car physics', 0.1, 1.2, 0.01, 'Aerodynamic drag factor'),
  S('car.downforce', 'Downforce', 'Car physics', 0, 3, 0.05, 'Extra grip that grows with speed squared'),
  S('car.maxSteer', 'Steering lock (rad)', 'Car physics', 0.2, 0.9, 0.01, 'Maximum front wheel angle'),
  S('car.steerRate', 'Steering speed (rad/s)', 'Car physics', 0.5, 8, 0.1, 'How fast the wheels can turn'),
  S('car.maxSpeed', 'Top speed (m/s)', 'Car physics', 15, 120, 1, 'Speed governor'),
  S('car.steerLimiter', 'Steering limiter speed', 'Car physics', 8, 120, 1, 'Speed at which usable steering lock halves'),
  S('sensors.count', 'Distance sensors', 'Sensors', 7, 31, 1, 'Number of rangefinder rays (minimum 7)', true),
  S('sensors.range', 'Sensor range (m)', 'Sensors', 20, 200, 5, 'Maximum ray length'),
  S('sensors.noise', 'Sensor noise', 'Sensors', 0, 0.1, 0.005, 'Random noise on inputs during training (robustness)'),
  S('env.maxSeconds', 'Episode time limit (s)', 'Environment', 15, 300, 5, 'Training episode length cap'),
  S('env.laps', 'Training laps / episode', 'Environment', 0.25, 5, 0.25, 'Distance (in laps) a training episode asks for'),
  S('env.crashImpact', 'Crash impact (m/s)', 'Environment', 0.3, 8, 0.1, 'Wall impact speed that counts as a crash'),
  S('env.damageLimit', 'Damage limit (kJ)', 'Environment', 2, 400, 1, 'Soft crash mode: damage before the car is out'),
  S('env.carsPerEnv', 'Cars per world', 'Environment', 1, 8, 1, 'Cars sharing one track while training', true),
  S('env.randomStart', 'Random spawn chance', 'Environment', 0, 1, 0.05, 'Share of episodes that start somewhere random'),
  S('env.frictionJitter', 'Grip randomisation', 'Environment', 0, 0.3, 0.01, 'Domain randomisation of tyre grip'),
  S('reward.progress', 'Progress', 'Reward judge', 0, 5, 0.05, 'Distance covered along the road'),
  S('reward.time', 'Time penalty', 'Reward judge', 0, 1, 0.01, 'Per-second cost: pushes for speed'),
  S('reward.pace', 'Pace judgement', 'Reward judge', 0, 3, 0.05, 'Is the speed right for this part of the track'),
  S('reward.danger', 'Danger prediction', 'Reward judge', 0, 5, 0.05, 'Can the car still brake for what is ahead'),
  S('reward.line', 'Racing line', 'Reward judge', 0, 3, 0.05, 'Use the full road: outside-apex-outside'),
  S('reward.heading', 'Heading', 'Reward judge', 0, 3, 0.05, 'Point along the road'),
  S('reward.smooth', 'Smooth hands', 'Reward judge', 0, 3, 0.05, 'Penalty for zig-zag and pedal stabbing'),
  S('reward.stability', 'Stability', 'Reward judge', 0, 3, 0.05, 'Penalty for sliding and spinning'),
  S('reward.clearance', 'Wall clearance', 'Reward judge', 0, 3, 0.05, 'Margin to walls and time to collision'),
  S('reward.pedals', 'Pedal coach', 'Reward judge', 0, 3, 0.05, 'Per-move judgement of throttle/brake'),
  S('reward.steering', 'Steering coach', 'Reward judge', 0, 3, 0.05, 'Per-move judgement of steering'),
  S('reward.sector', 'Sector timing', 'Reward judge', 0, 5, 0.1, 'Bonus for sector times beating the reference'),
  S('reward.lap', 'Lap bonus', 'Reward judge', 0, 50, 0.5, 'Per completed lap'),
  S('reward.lapTime', 'Fast lap bonus', 'Reward judge', 0, 50, 0.5, 'Extra for laps close to the ideal time'),
  S('reward.crash', 'Crash penalty', 'Reward judge', 0, 60, 0.5, 'Base penalty for crashing'),
  S('reward.crashSpeed', 'Crash speed penalty', 'Reward judge', 0, 10, 0.1, 'Extra crash penalty with speed'),
  S('reward.wrongWay', 'Wrong way', 'Reward judge', 0, 30, 0.5, 'Penalty for driving backwards'),
  S('reward.stall', 'Stall', 'Reward judge', 0, 30, 0.5, 'Penalty for stopping / being stuck'),
  S('reward.contact', 'Car contact', 'Reward judge', 0, 10, 0.1, 'Penalty for hitting other cars'),
  S('reward.aggression', 'Reference aggression', 'Reward judge', 0.6, 1.05, 0.01, 'How close to the grip limit the reference pace is'),
  S('reward.scale', 'Reward scale', 'Reward judge', 0.01, 2, 0.01, 'Global scaling of all rewards'),
  S('ppo.lr', 'Learning rate', 'PPO', 0.00003, 0.003, 0.00001, 'Adam learning rate'),
  S('ppo.gamma', 'Discount (gamma)', 'PPO', 0.9, 0.9995, 0.0005, 'How far ahead the car cares'),
  S('ppo.lambda', 'GAE lambda', 'PPO', 0.8, 1, 0.005, 'Advantage estimation smoothing'),
  S('ppo.clip', 'Clip range', 'PPO', 0.05, 0.4, 0.01, 'PPO trust region'),
  S('ppo.epochs', 'Epochs', 'PPO', 1, 12, 1, 'Passes over each batch', true),
  S('ppo.minibatches', 'Minibatches / worker', 'PPO', 1, 16, 1, 'Mini-batches per epoch per worker', true),
  S('ppo.entropy', 'Entropy bonus', 'PPO', 0, 0.05, 0.0005, 'Exploration pressure'),
  S('ppo.minStd', 'Minimum action noise', 'PPO', 0.02, 0.6, 0.01, 'Exploration floor: stops the car from becoming over-confident and stuck'),
  S('ppo.vf', 'Value coefficient', 'PPO', 0.1, 2, 0.05, 'Critic loss weight'),
  S('ppo.maxGradNorm', 'Grad clip', 'PPO', 0.1, 5, 0.1, 'Global gradient norm clip'),
  S('ppo.targetKL', 'Target KL', 'PPO', 0.002, 0.2, 0.002, 'Adaptive-LR target'),
  S('ppo.logStd0', 'Initial log std', 'PPO', -2, 0.5, 0.05, 'Initial exploration noise'),
  S('es.population', 'ES population', 'Evolution', 8, 512, 2, 'Perturbations per generation', true),
  S('es.sigma', 'ES sigma', 'Evolution', 0.005, 0.3, 0.005, 'Mutation size'),
  S('es.lr', 'ES learning rate', 'Evolution', 0.001, 0.3, 0.001, 'Update step'),
  S('es.episodes', 'ES episodes / member', 'Evolution', 1, 8, 1, 'Episodes averaged per perturbation', true),
  S('es.warmIterations', 'Hybrid: ES generations', 'Evolution', 1, 500, 1, 'Generations before PPO takes over', true),
  S('train.workers', 'Workers (0 = auto)', 'Training', 0, 32, 1, 'Parallel Web Workers', true),
  S('train.envsPerWorker', 'Envs / worker', 'Training', 1, 128, 1, 'Parallel tracks per worker', true),
  S('train.stepsPerEnv', 'Steps / env / iteration', 'Training', 16, 1024, 16, 'Rollout length', true),
  S('train.randomMapFraction', 'Random tracks share', 'Training', 0, 1, 0.05, 'Procedural tracks mixed in for generalisation'),
  S('train.evalEvery', 'Evaluate every N iterations', 'Training', 1, 100, 1, 'Deterministic exam frequency', true),
  S('train.autosaveSec', 'Autosave (s)', 'Training', 5, 600, 5, 'Safety checkpoint interval', true),
  S('train.maxSteps', 'Stop after steps (0=never)', 'Training', 0, 1e10, 100000, 'Optional training budget', true),
];

export const SETTING_ENUMS: Record<string, string[]> = {
  'env.crashMode': ['terminate', 'soft'],
  'train.mode': ['ppo', 'es', 'hybrid'],
};
export const SETTING_BOOLS = [
  'sensors.imu',
  'sensors.lane',
  'sensors.lookahead',
  'sensors.lookFar',
  'sensors.detectCars',
  'env.carCollisions',
  'reward.coachFade',
  'ppo.adaptiveLR',
  'train.curriculum',
];

function getPath(obj: any, path: string): any {
  return path.split('.').reduce((o, k) => (o == null ? undefined : o[k]), obj);
}
function setPath(obj: any, path: string, v: any) {
  const keys = path.split('.');
  let o = obj;
  for (let i = 0; i < keys.length - 1; i++) o = o[keys[i]];
  o[keys[keys.length - 1]] = v;
}

export function getSetting(s: Settings, path: string): any {
  return getPath(s, path);
}
export function setSetting(s: Settings, path: string, v: any) {
  setPath(s, path, v);
}

export interface MergeResult {
  settings: Settings;
  changes: { path: string; from: any; to: any }[];
  warnings: string[];
}

/**
 * Merge an (AI-written) partial settings object into a base, clamping every
 * number to its allowed range and ignoring unknown keys. Never throws.
 */
export function mergeSettings(base: Settings, patch: any): MergeResult {
  const out = deepClone(base);
  const changes: MergeResult['changes'] = [];
  const warnings: string[] = [];
  if (!patch || typeof patch !== 'object') {
    warnings.push('Settings JSON must be an object.');
    return { settings: out, changes, warnings };
  }
  const apply = (path: string, to: any) => {
    const from = getPath(out, path);
    if (JSON.stringify(from) !== JSON.stringify(to)) {
      setPath(out, path, to);
      changes.push({ path, from, to });
    }
  };
  for (const spec of SETTING_SPECS) {
    const v = getPath(patch, spec.path);
    if (v === undefined) continue;
    let n = Number(v);
    if (!isFinite(n)) {
      warnings.push(`${spec.path}: not a number, ignored`);
      continue;
    }
    const c = Math.min(spec.max, Math.max(spec.min, n));
    if (c !== n) warnings.push(`${spec.path}: ${n} clamped to ${c}`);
    n = spec.int ? Math.round(c) : c;
    apply(spec.path, n);
  }
  for (const [path, allowed] of Object.entries(SETTING_ENUMS)) {
    const v = getPath(patch, path);
    if (v === undefined) continue;
    if (allowed.includes(v)) apply(path, v);
    else warnings.push(`${path}: "${v}" not in ${allowed.join('|')}`);
  }
  for (const path of SETTING_BOOLS) {
    const v = getPath(patch, path);
    if (v === undefined) continue;
    if (typeof v === 'boolean') apply(path, v);
    else warnings.push(`${path}: must be true/false`);
  }
  const hidden = getPath(patch, 'net.hidden');
  if (hidden !== undefined) {
    if (Array.isArray(hidden) && hidden.length >= 1 && hidden.length <= 5) {
      const h = hidden.map((x: any) => Math.min(1024, Math.max(8, Math.round(Number(x) || 64))));
      apply('net.hidden', h);
    } else warnings.push('net.hidden: must be an array of 1-5 layer sizes');
  }
  const angles = getPath(patch, 'sensors.angles');
  if (angles !== undefined) {
    if (Array.isArray(angles) && angles.length >= 7 && angles.length <= 41 && angles.every((x: any) => isFinite(Number(x)))) {
      const a = angles.map((x: any) => Math.max(-180, Math.min(180, Number(x))));
      apply('sensors.angles', a);
      apply('sensors.count', a.length);
    } else warnings.push('sensors.angles: need 7-41 numbers (degrees)');
  } else if (getPath(patch, 'sensors.count') !== undefined && out.sensors.angles) {
    // count changed explicitly -> drop custom angles so they are regenerated
    if (out.sensors.angles.length !== out.sensors.count) delete out.sensors.angles;
  }
  // Keep geometry sane
  out.car.length = Math.max(out.car.length, out.car.a + out.car.b + 0.6);
  return { settings: out, changes, warnings };
}

/* ------------------------------------------------------------------ */
/* Sensor layout helpers                                              */
/* ------------------------------------------------------------------ */

export function makeAngles(count: number): number[] {
  const n = Math.max(7, Math.round(count));
  const rear = n >= 11 ? 2 : 0;
  const front = n - rear;
  const out: number[] = [];
  for (let i = 0; i < front; i++) {
    const x = front === 1 ? 0 : (i / (front - 1)) * 2 - 1;
    const sgn = x < 0 ? -1 : 1;
    out.push(sgn * 100 * Math.pow(Math.abs(x), 1.45));
  }
  if (rear) {
    out.push(-150, 150);
  }
  return out.map((v) => Math.round(v * 10) / 10);
}

export function resolveAngles(s: SensorConfig): number[] {
  return s.angles && s.angles.length >= 7 ? s.angles : makeAngles(s.count);
}

export const FAR_DIM = 8;

export function obsDimFor(s: SensorConfig): number {
  const r = resolveAngles(s).length;
  return r + (s.imu ? 6 : 0) + 2 + (s.lane ? 4 : 0) + (s.lookahead ? 10 : 0) + (s.lookFar ? FAR_DIM : 0);
}

export const ACTION_DIM = 2;
