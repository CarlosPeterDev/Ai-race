/// <reference lib="webworker" />
import { RolloutWorker } from './rollout';

let w: RolloutWorker | null = null;

self.onmessage = (e: MessageEvent) => {
  const { id, method, args } = e.data as { id: number; method: string; args: any[] };
  try {
    if (method === 'init') {
      w = new RolloutWorker(args[0], args[1]);
      (self as any).postMessage({ id, result: true });
      return;
    }
    if (method === 'bench') {
      // CPU burn used by the device analyzer: returns how many sim steps ran in `ms`
      const r = benchSim(args[0] as number);
      (self as any).postMessage({ id, result: r });
      return;
    }
    if (!w) throw new Error('worker not initialised');
    const result = (w as any)[method](...args);
    (self as any).postMessage({ id, result });
  } catch (err: any) {
    (self as any).postMessage({ id, error: String(err?.stack || err) });
  }
};

import { builtinMaps } from '../core/maps';
import { defaultSettings } from '../core/settings';
import { getTrack } from '../core/track';
import { Sim } from '../core/sim';

function benchSim(ms: number): number {
  const s = defaultSettings();
  const def = builtinMaps()[2];
  const track = getTrack(def);
  const ref = track.reference(s.car, s.reward.aggression);
  const sim = new Sim({ track, ref, cars: [{ params: s.car, sensors: s.sensors }], env: s.env, reward: s.reward, seed: 3, autoReset: true });
  const act = new Float32Array(2);
  let steps = 0;
  const t0 = performance.now();
  while (performance.now() - t0 < ms) {
    for (let i = 0; i < 100; i++) {
      const o = sim.cars[0].obs;
      act[0] = Math.max(-1, Math.min(1, (o[3] - o[9]) * 2));
      act[1] = 0.6;
      sim.step(act);
      steps++;
    }
  }
  return steps / ((performance.now() - t0) / 1000);
}
