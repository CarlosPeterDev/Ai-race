import { defaultSettings, obsDimFor, type Settings } from './settings';
import { ActorCritic, initTheta, makeLayout } from '../rl/policy';
import { WebWorkerPool } from '../rl/pool';
import { RNG } from './util';

export interface DeviceInfo {
  cores: number;
  memoryGB: number | null;
  mobile: boolean;
  touch: boolean;
  gpu: string;
  webgl: boolean;
  webgpu: boolean;
  saveData: boolean;
  battery: { level: number; charging: boolean } | null;
  userAgent: string;
}

export interface Bench {
  simStepsPerSecWorker: number; // one worker, raw simulation + sensors
  scaling: { workers: number; total: number }[];
  bestWorkers: number;
  totalSps: number; // best parallel sim steps/s
  nets: { hidden: number[]; msPerSample: number }[];
  mainThreadSps: number;
}

export interface Recommendation {
  tier: 'low' | 'mid' | 'high' | 'ultra';
  tierLabel: string;
  patch: any; // partial Settings
  reasons: string[];
  estSps: number; // env steps per second for the whole machine
  estIterSec: number;
  eta: { good: number; great: number }; // seconds to ~1.5M and ~6M steps
  warnings: string[];
}

export async function probeDevice(): Promise<DeviceInfo> {
  const nav: any = navigator;
  let gpu = 'unknown';
  let webgl = false;
  try {
    const c = document.createElement('canvas');
    const gl = (c.getContext('webgl2') || c.getContext('webgl')) as WebGLRenderingContext | null;
    if (gl) {
      webgl = true;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      gpu = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
    }
  } catch {
    /* ignore */
  }
  let battery: DeviceInfo['battery'] = null;
  try {
    if (nav.getBattery) {
      const b = await nav.getBattery();
      battery = { level: b.level, charging: b.charging };
    }
  } catch {
    /* ignore */
  }
  const ua = navigator.userAgent || '';
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || (matchMedia?.('(pointer:coarse)').matches && Math.min(screen.width, screen.height) < 820);
  return {
    cores: Math.max(1, navigator.hardwareConcurrency || 2),
    memoryGB: typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null,
    mobile: !!mobile,
    touch: 'ontouchstart' in window || navigator.maxTouchPoints > 0,
    gpu,
    webgl,
    webgpu: !!nav.gpu,
    saveData: !!nav.connection?.saveData,
    battery,
    userAgent: ua,
  };
}

function mainThreadSimBench(ms: number): number {
  // reuse the worker bench code path through a tiny inline loop
  const s = defaultSettings();
  const lay = makeLayout(obsDimFor(s.sensors), [64, 64]);
  const net = new ActorCritic(lay, initTheta(lay, 1, -0.8));
  const x = new Float32Array(lay.obsDim);
  const t0 = performance.now();
  let n = 0;
  while (performance.now() - t0 < ms) {
    for (let i = 0; i < 200; i++) {
      net.act(x);
      n++;
    }
  }
  return n / ((performance.now() - t0) / 1000);
}

function netBench(hidden: number[]): number {
  const s = defaultSettings();
  const lay = makeLayout(obsDimFor(s.sensors), hidden);
  const th = initTheta(lay, 3, -0.8);
  const net = new ActorCritic(lay, th);
  const rng = new RNG(1);
  const D = lay.obsDim;
  const X = new Float32Array(64 * D).map(() => rng.normal());
  const A = new Float32Array(64 * 2).map(() => rng.normal());
  const g = new Float32Array(th.length);
  const st = new Float64Array(5);
  const h = { clip: 0.2, entropy: 0.002, vf: 0.5 };
  // warm-up
  for (let i = 0; i < 32; i++) net.ppoSample(g, X, (i % 64) * D, A, (i % 64) * 2, -2, 0.3, 0.1, h, 1 / 64, st);
  const t0 = performance.now();
  let n = 0;
  while (performance.now() - t0 < 120) {
    for (let i = 0; i < 64; i++) net.ppoSample(g, X, i * D, A, i * 2, -2, 0.3, 0.1, h, 1 / 64, st);
    n += 64;
  }
  return (performance.now() - t0) / n;
}

export async function runBenchmark(info: DeviceInfo, onProgress?: (msg: string, frac: number) => void): Promise<Bench> {
  onProgress?.('Timing the neural network…', 0.05);
  const nets = [[64, 64], [128, 128], [256, 256]].map((hidden) => ({ hidden, msPerSample: netBench(hidden) }));
  onProgress?.('Timing the physics simulator on a worker…', 0.25);
  const maxW = Math.max(1, Math.min(info.cores - (info.cores > 2 ? 1 : 0), 16));
  const cand = Array.from(new Set([1, Math.max(1, Math.round(maxW / 2)), maxW])).sort((a, b) => a - b);
  let scaling: { workers: number; total: number }[] = [];
  let single = 0;
  let pool: WebWorkerPool | null = null;
  try {
    pool = new WebWorkerPool(maxW, 1);
    // warm up (also JITs the code) - results ignored
    await Promise.all(Array.from({ length: maxW }, (_, i) => pool!.call<number>(i, 'bench', [150])));
    let k = 0;
    for (const w of cand) {
      onProgress?.(`Testing ${w} worker${w > 1 ? 's' : ''} in parallel…`, 0.3 + (0.6 * k++) / cand.length);
      const res = await Promise.all(Array.from({ length: w }, (_, i) => pool!.call<number>(i, 'bench', [450])));
      const total = res.reduce((a, b) => a + b, 0);
      scaling.push({ workers: w, total });
      if (w === 1) single = total;
    }
  } catch {
    scaling = [];
  } finally {
    pool?.terminate();
  }
  if (!scaling.length) {
    // workers unavailable: fall back to a rough main thread number
    single = mainThreadSimBench(200) * 0.18;
    scaling = [{ workers: 1, total: single }];
  }
  // pick the worker count whose marginal gain is still worthwhile
  let best = scaling[0];
  for (const s of scaling) if (s.total > best.total * 1.08) best = s;
  onProgress?.('Done.', 1);
  return {
    simStepsPerSecWorker: single || best.total / best.workers,
    scaling,
    bestWorkers: best.workers,
    totalSps: best.total,
    nets,
    mainThreadSps: mainThreadSimBench(100),
  };
}

export function recommend(info: DeviceInfo, b: Bench): Recommendation {
  const reasons: string[] = [];
  const warnings: string[] = [];
  const perWorker = b.totalSps / Math.max(1, b.bestWorkers);
  const score = b.totalSps; // raw simulation throughput of the whole machine
  let tier: Recommendation['tier'] = 'low';
  if (score > 160000) tier = 'ultra';
  else if (score > 60000) tier = 'high';
  else if (score > 20000) tier = 'mid';
  if (info.mobile && tier === 'ultra') tier = 'high';
  const tierLabel = { low: 'Light device', mid: 'Capable device', high: 'Powerful device', ultra: 'Workstation class' }[tier];

  let workers = b.bestWorkers;
  if (info.mobile) {
    workers = Math.max(1, Math.min(workers, Math.floor(info.cores / 2)));
    reasons.push(`Phone/tablet detected: using ${workers} of ${info.cores} cores to avoid overheating and throttling.`);
  } else {
    reasons.push(`Parallel test: ${b.scaling.map((s) => `${s.workers}w = ${Math.round(s.total / 1000)}k steps/s`).join(', ')} → ${workers} workers is the sweet spot (one core stays free for the UI).`);
  }
  if (info.battery && !info.battery.charging && info.battery.level < 0.3) {
    workers = Math.max(1, Math.ceil(workers / 2));
    warnings.push(`Battery is at ${Math.round(info.battery.level * 100)}% and not charging: workers halved. Plug in for full speed.`);
  }
  if (info.saveData) warnings.push('Data saver is on; nothing is downloaded during training, so this has no effect on speed.');

  // network size: bigger helps only if updates stay cheap relative to simulation
  const msPer = (h: number[]) => b.nets.find((n) => n.hidden[0] === h[0])?.msPerSample ?? 0.05;
  // The network update (backprop) costs ~10x more than driving the cars, and with few
  // workers it runs on one core. Measured: 64x64 learns ~3x faster per minute than 128x128
  // on a 2-core device, so only machines with many workers get the larger brains.
  let hidden = [64, 64];
  if (workers >= 4 && tier !== 'low') hidden = [96, 96];
  if (workers >= 7 && (tier === 'high' || tier === 'ultra')) hidden = [128, 128];
  const hiddenKey = hidden[0] === 96 ? [128, 128] : hidden;
  const updMs = msPer(hiddenKey) * (hidden[0] === 96 ? 0.6 : 1);
  reasons.push(
    `Network ${hidden.join('×')}: a training sample costs about ${(updMs * 1000).toFixed(0)} µs per pass here; ${hidden[0] >= 128 ? 'this device can afford a larger brain.' : 'a smaller brain keeps iterations fast and responsive on this device.'}`,
  );

  // batch size: aim for one iteration ≈ 1.5-3 s
  const steps = tier === 'low' ? 96 : tier === 'mid' ? 128 : 128;
  const epochs = 3;
  const minibatches = tier === 'low' ? 4 : tier === 'mid' ? 4 : 8;
  const simSec = 1 / Math.max(1, perWorker);
  const costPerSample = simSec + epochs * updMs * 0.001 * 1.6;
  const targetIter = tier === 'low' ? 1.6 : 2.2;
  let envs = Math.round(targetIter / (steps * costPerSample));
  envs = Math.max(4, Math.min(info.mobile ? 24 : 64, envs));
  const iterSec = envs * steps * costPerSample;
  const estSps = (workers * envs * steps) / Math.max(0.05, iterSec);
  reasons.push(`${envs} parallel cars per worker × ${steps} steps per update = ${(workers * envs * steps).toLocaleString()} experiences per update (about ${iterSec.toFixed(1)} s per update).`);

  // way of learning
  let mode: 'ppo' | 'hybrid' | 'es' = 'ppo';
  if (info.memoryGB !== null && info.memoryGB <= 2) {
    mode = 'ppo';
    warnings.push('Low memory device: keep the number of custom maps small.');
  }
  reasons.push('Method: PPO (deep reinforcement learning, actor-critic) with curriculum maps is the fastest and most stable here. Evolution/Hybrid stay available for hard exploration problems.');

  const patch = {
    net: { hidden },
    ppo: { epochs, minibatches },
    train: {
      workers,
      envsPerWorker: envs,
      stepsPerEnv: steps,
      mode,
      curriculum: true,
      randomMapFraction: tier === 'low' ? 0.1 : 0.2,
      autosaveSec: info.mobile ? 15 : 20,
      evalEvery: tier === 'low' ? 8 : 5,
    },
    env: { carsPerEnv: 1 },
  };
  if (!info.mobile && tier !== 'low') reasons.push('Cars in one world: 1 for pure speed. Raise "Cars per world" in Settings (with collisions on) if you want it to learn racing in traffic.');
  if (info.mobile) warnings.push('Keep the screen on and the browser in the foreground: phones pause background tabs and heavily throttle workers.');

  return {
    tier,
    tierLabel,
    patch,
    reasons,
    estSps,
    estIterSec: iterSec,
    eta: { good: 1.5e6 / Math.max(1, estSps), great: 6e6 / Math.max(1, estSps) },
    warnings,
  };
}

export function applyPatch(s: Settings, patch: any): Settings {
  const out: Settings = JSON.parse(JSON.stringify(s));
  const merge = (dst: any, src: any) => {
    for (const k of Object.keys(src)) {
      if (src[k] && typeof src[k] === 'object' && !Array.isArray(src[k])) merge((dst[k] ??= {}), src[k]);
      else dst[k] = src[k];
    }
  };
  merge(out, patch);
  return out;
}

export function fmtDuration(sec: number): string {
  if (!isFinite(sec)) return '–';
  if (sec < 90) return `${Math.round(sec)} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  const h = sec / 3600;
  return h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(1)} days`;
}
