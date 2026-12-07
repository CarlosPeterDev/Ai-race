import { builtinMaps } from '../src/core/maps';
import { Track } from '../src/core/track';
import { defaultSettings } from '../src/core/settings';
import { Sim, DONE_NONE } from '../src/core/sim';
import { CarState, stepVehicle } from '../src/core/vehicle';

let fails = 0;
const ok = (c: boolean, m: string) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const s = defaultSettings();
const maps = builtinMaps();

// 1. straight-line acceleration / braking / top speed
{
  const c = new CarState(); const dt = 1 / 90;
  let t = 0, t100 = 0, t60 = 0;
  while (t < 30) { stepVehicle(c, s.car, 0, 1, dt); t += dt; if (!t60 && c.u * 3.6 >= 60) t60 = t; if (!t100 && c.u * 3.6 >= 100) { t100 = t; } }
  console.log(`  0-60 km/h ${t60.toFixed(2)}s, 0-100 ${t100.toFixed(2)}s, top ${(c.u * 3.6).toFixed(0)} km/h`);
  ok(t100 > 3 && t100 < 12, '0-100 km/h plausible');
  const u0 = c.u; let d = 0, tb = 0;
  while (c.u > 0.1 && tb < 20) { stepVehicle(c, s.car, 0, -1, dt); d += c.u * dt; tb += dt; }
  console.log(`  braking from ${(u0 * 3.6).toFixed(0)} km/h: ${d.toFixed(0)} m in ${tb.toFixed(1)}s`);
  ok(d > 40 && d < 250, 'braking distance plausible');
}
// 2. steady-state cornering: grip limit ~ mu*g
{
  const c = new CarState(); const dt = 1 / 90;
  c.u = 20;
  for (let i = 0; i < 900; i++) { stepVehicle(c, s.car, 0.0, Math.max(0, Math.min(1, (20 - c.u) * 0.6)), dt); }
  let maxAy = 0;
  for (let i = 0; i < 90 * 6; i++) { stepVehicle(c, s.car, 1, Math.max(0, Math.min(1, (20 - c.u) * 0.6)), dt); if (c.u > 8) maxAy = Math.max(maxAy, Math.abs(c.ay)); }
  console.log(`  peak lateral accel ${(maxAy / 9.81).toFixed(2)} g (mu=${s.car.mu})`);
  ok(maxAy / 9.81 > 0.7 && maxAy / 9.81 < 1.6, 'lateral grip near mu*g');
  ok(isFinite(c.x) && isFinite(c.th), 'stable under full lock');
}
// 3. wall collision: drive straight into the wall, stays inside, takes impact
{
  const t = Track.build(maps[1]); const ref = t.reference(s.car, s.reward.aggression);
  const env = { ...s.env, randomStart: 0, crashMode: 'soft' as const, damageLimit: 1e9 };
  const sim = new Sim({ track: t, ref, cars: [{ params: s.car, sensors: s.sensors }], env, reward: s.reward, autoReset: false });
  sim.gridStart(0, 0, false);
  let minHW = 1e9, maxImpact = 0;
  for (let i = 0; i < 400; i++) {
    sim.step([i < 30 ? 0 : 1, 0.7]); // turn hard after 1s
    const c = sim.cars[0]; maxImpact = Math.max(maxImpact, c.impact);
    minHW = Math.min(minHW, t.hw[c.idx] - Math.abs(c.off));
    if (!isFinite(c.x)) { ok(false, 'NaN in sim'); break; }
  }
  console.log(`  worst clearance centre-to-wall ${minHW.toFixed(2)} m, impact ${maxImpact.toFixed(1)} m/s`);
  ok(minHW > -0.5, 'car never tunnels through wall');
  ok(maxImpact > 0.5, 'wall impact registered');
}
// 4. raycasts agree with brute force
{
  const t = Track.build(maps[8]);
  let bad = 0; const rnd = (a: number) => Math.random() * a;
  for (let k = 0; k < 400; k++) {
    const i = Math.floor(rnd(t.n)); const th = rnd(6.283);
    const ox = t.cx[i], oy = t.cy[i]; const dx = Math.cos(th), dy = Math.sin(th);
    let best = 100;
    for (let q = 0; q < t.nSeg; q++) {
      const ax = t.segAx[q], ay = t.segAy[q], ex = t.segBx[q] - ax, ey = t.segBy[q] - ay;
      const den = dx * ey - dy * ex; if (Math.abs(den) < 1e-12) continue;
      const tt = ((ax - ox) * ey - (ay - oy) * ex) / den; const uu = ((ax - ox) * dy - (ay - oy) * dx) / den;
      if (tt >= 0 && uu >= 0 && uu <= 1 && tt < best) best = tt;
    }
    const f = t.raycast(ox, oy, dx, dy, 100);
    if (Math.abs(f - best) > 1e-6) bad++;
  }
  ok(bad === 0, `grid raycast matches brute force (${bad} mismatches / 400)`);
}
// 5. pure-pursuit "ideal driver" using reference line: judge should score it far higher than random / crashing
{
  const t = Track.build(maps[8]); const ref = t.reference(s.car, s.reward.aggression);
  const env = { ...s.env, randomStart: 0, maxSeconds: 120, frictionJitter: 0 };
  const run = (policy: (sim: Sim) => number[]) => {
    const sim = new Sim({ track: t, ref, cars: [{ params: s.car, sensors: s.sensors }], env, reward: s.reward, autoReset: false, seed: 3 });
    sim.gridStart(0, 0, true);
    let steps = 0;
    while (sim.done[0] === DONE_NONE && steps < 4000) { sim.step(policy(sim)); steps++; }
    const c = sim.cars[0];
    if (process.env.DBG) console.log('  end: t=' + c.t.toFixed(1) + ' s=' + c.s.toFixed(0) + ' off=' + c.off.toFixed(1) + ' hw=' + t.hw[c.idx].toFixed(1) + ' u=' + c.u.toFixed(1) + ' vref=' + ref.vref[c.idx].toFixed(1) + ' impact=' + c.impact.toFixed(1) + ' preSpeed=' + c.preSpeed.toFixed(1));
    return { reward: c.total, travel: c.travel, t: c.t, crashed: sim.events[0]?.crashed, laps: c.lapsDone, best: c.bestLap, comps: c.comps };
  };
  const pursuit = (sim: Sim) => {
    const c = sim.cars[0]; const u = Math.max(0, c.u);
    const Ld = Math.max(5, Math.min(28, 0.28 * u + 5)); const j = (c.idx + Math.round(Ld / t.ds)) % t.n;
    const dx = ref.px[j] - c.x, dy = ref.py[j] - c.y; const cth = Math.cos(c.th), sth = Math.sin(c.th);
    const lx = dx * cth + dy * sth, ly = -dx * sth + dy * cth;
    const alpha = Math.atan2(ly, Math.max(lx, .5)); const d = Math.atan(2 * 2.7 * Math.sin(alpha) / Ld);
    const lock = s.car.maxSteer / (1 + (c.u / s.car.steerLimiter) ** 2);
    // speed: follow reference profile with braking lookahead
    const vr = ref.vref[c.idx] * 0.85; let vtarget = vr;
    for (let q = 2; q < 80; q += 2) { const jj = (c.idx + q) % t.n; const vmax = Math.sqrt(ref.v2[jj] * 0.72 + 2 * 5 * q * t.ds); vtarget = Math.min(vtarget, vmax); }
    const acc = Math.max(-1, Math.min(1, (vtarget - c.u) * 0.6));
    return [Math.max(-1, Math.min(1, d / lock)), acc];
  };
  const good = run(pursuit);
  console.log(`  pure pursuit: lap ${good.laps}, best ${good.best.toFixed(1)}s (ideal ${ref.lapTime.toFixed(1)}s), reward ${good.reward.toFixed(2)}, crashed ${good.crashed}`);
  const rnd = run(() => [Math.random() * 2 - 1, 0.5]);
  console.log(`  random driver: travel ${rnd.travel.toFixed(0)} m reward ${rnd.reward.toFixed(2)} crashed ${rnd.crashed}`);
  const flat = run((sim) => [0, 1]);
  console.log(`  full throttle straight: travel ${flat.travel.toFixed(0)} m reward ${flat.reward.toFixed(2)} crashed ${flat.crashed}`);
  const slow = run((sim) => { const r = pursuit(sim); return [r[0], Math.min(r[1], sim.cars[0].u < 4 ? 0.4 : -0.2)]; });
  console.log(`  crawler: travel ${slow.travel.toFixed(0)} m reward ${slow.reward.toFixed(2)} t=${slow.t.toFixed(0)}s crashed ${slow.crashed}`);
  ok(good.laps >= 1 && !good.crashed, 'reference driver completes a lap cleanly');
  ok(good.reward > rnd.reward + 3 && good.reward > flat.reward + 3, 'judge scores a clean fast lap far above random / reckless driving');
  ok(good.reward > slow.reward, 'judge prefers fast clean driving to crawling');
  const names = ['progress','time','pace','danger','line','heading','smooth','stability','clearance','pedals','steering','sector','lap','crash','stop','contact'];
  console.log('  components (good):', names.map((n, i) => `${n}=${good.comps[i].toFixed(2)}`).join(' '));
}
console.log(fails ? `\n${fails} FAILED` : '\nall passed');
process.exit(fails ? 1 : 0);
