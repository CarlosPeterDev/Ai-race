import { builtinMaps } from '../src/core/maps';
import { Track } from '../src/core/track';
import { defaultSettings } from '../src/core/settings';
import { Sim, DONE_NONE } from '../src/core/sim';
const s = defaultSettings(); const t = Track.build(builtinMaps()[8]); const ref = t.reference(s.car, s.reward.aggression);
const env = { ...s.env, randomStart: 0, maxSeconds: 120, frictionJitter: 0 };
const sim = new Sim({ track: t, ref, cars: [{ params: s.car, sensors: s.sensors }], env, reward: s.reward, autoReset: false, seed: 3 });
sim.gridStart(0, 0, true);
let k = 0;
while (sim.done[0] === DONE_NONE && k < 4000) {
  const c = sim.cars[0]; const u = Math.max(0, c.u);
  const Ld = Math.max(5, Math.min(28, 0.28 * u + 5)); const j = (c.idx + Math.round(Ld / t.ds)) % t.n;
  const dx = ref.px[j] - c.x, dy = ref.py[j] - c.y; const cth = Math.cos(c.th), sth = Math.sin(c.th);
  const lx = dx * cth + dy * sth, ly = -dx * sth + dy * cth;
  const alpha = Math.atan2(ly, Math.max(lx, .5)); const d = Math.atan(2 * 2.7 * Math.sin(alpha) / Ld);
  const lock = s.car.maxSteer / (1 + (c.u / s.car.steerLimiter) ** 2);
  let vt = ref.vref[c.idx] * 0.92;
  for (let q = 2; q < 80; q += 2) { const jj = (c.idx + q) % t.n; vt = Math.min(vt, Math.sqrt(ref.v2[jj] * 0.85 + 2 * 7 * q * t.ds)); }
  const acc = Math.max(-1, Math.min(1, (vt - c.u) * 0.6)); const st = Math.max(-1, Math.min(1, d / lock));
  if (sim.time > 12.5 && k % 3 === 0) console.log(`t=${sim.time.toFixed(2)} s=${c.s.toFixed(0)} u=${c.u.toFixed(1)} vt=${vt.toFixed(1)} vref=${ref.vref[c.idx].toFixed(1)} off=${c.off.toFixed(2)} refoff=${ref.off[c.idx].toFixed(2)} he=${c.he.toFixed(2)} steerCmd=${st.toFixed(2)} delta=${c.delta.toFixed(2)} beta=${(c.v / Math.max(c.u, 3)).toFixed(2)} ay=${(c.ay / 9.81).toFixed(2)}g acc=${acc.toFixed(2)} kref=${ref.kappa[c.idx].toFixed(3)}`);
  sim.step([st, acc]); k++;
}
