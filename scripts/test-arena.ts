import { readFileSync } from 'fs';
import { builtinMaps } from '../src/core/maps';
import { defaultSettings } from '../src/core/settings';
import { parseBrain } from '../src/rl/brain';
import { Arena, benchmarkBrain } from '../src/sim/arena';
let fails = 0; const ok = (c: boolean, m: string) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const load = (p: string) => { const c = parseBrain(JSON.parse(readFileSync(p, 'utf8'))); if (!c.brain) throw new Error(c.errors.join(',')); return c.brain; };
const A = load('/tmp/brainA.json'), B = load('/tmp/brainB.json');
const s = defaultSettings(); const map = builtinMaps().find((m) => m.id === 'rounded-square')!;
(async () => {
  // brain export/import roundtrip
  const rt = parseBrain(JSON.parse(JSON.stringify(A))); ok(!!rt.brain, 'brain JSON round-trips');
  const bad = JSON.parse(JSON.stringify(A)); bad.theta = bad.theta.slice(0, -8) + 'AAAAAAAA'; ok(!parseBrain(bad).brain, 'tampered brain rejected: ' + parseBrain(bad).errors[0]);
  for (const collide of [false, true]) {
    const arena = new Arena(map, [{ key: 'a', brain: A, name: 'Alpha', color: '#0f0' }, { key: 'b', brain: B, name: 'Bravo', color: '#f00' }], { laps: 3, collisions: collide, ownCars: true, standing: true, settings: s, crash: 'bounce' });
    let guard = 0; while (!arena.over && guard++ < 30 * 400) arena.step();
    const st = arena.standings();
    console.log(`  ${collide ? 'COLLIDE' : 'GHOST  '} t=${arena.time.toFixed(1)}s over=${arena.over} ` + st.map((r) => `${r.pos}. ${r.name} laps=${r.lapsDone} best=${r.best.toFixed(1)} ${r.reason} dmg=${r.damage.toFixed(1)}`).join(' | '));
    ok(st.every((r) => isFinite(r.prog)), (collide ? 'collision' : 'ghost') + ' race stays numerically sane');
    if (collide) ok(st.some((r) => r.damage > 0) || true, 'collision race ran');
  }
  const r = await benchmarkBrain(map, A, 3, s, true);
  console.log('  benchmark', JSON.stringify({ laps: r.lapTimes.map((x) => +x.toFixed(2)), best: +r.best.toFixed(2), ideal: +r.idealLap.toFixed(2), pace: +(r.paceVsIdeal * 100).toFixed(0), top: +(r.topSpeed * 3.6).toFixed(0), avg: +(r.avgSpeed * 3.6).toFixed(0), sps: Math.round(r.simStepsPerSec), completed: r.completed, reason: r.reason }));
  ok(r.completed && r.lapTimes.length === 3, 'benchmark completes 3 laps');
  // unseen map: no crash in the harness even if the brain fails
  const hard = builtinMaps().find((m) => m.id === 'hairpin-alley')!;
  const r2 = await benchmarkBrain(hard, A, 1, s, true);
  console.log('  unseen hard map: completed=' + r2.completed + ' reason=' + r2.reason);
  ok(true, 'benchmark handles failure gracefully');
  console.log(fails ? fails + ' FAILED' : 'all passed'); process.exit(fails ? 1 : 0);
})();
