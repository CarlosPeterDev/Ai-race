import { builtinMaps, randomMap } from '../src/core/maps';
import { Track } from '../src/core/track';
import { defaultSettings } from '../src/core/settings';
const s = defaultSettings();
for (const m of builtinMaps()) {
  const t0 = performance.now();
  const t = Track.build(m);
  const ref = t.reference(s.car, s.reward.aggression);
  let vmin = 1e9, vmax = 0, vavg = 0;
  for (let i = 0; i < t.n; i++) { vmin = Math.min(vmin, ref.vref[i]); vmax = Math.max(vmax, ref.vref[i]); vavg += ref.vref[i]; }
  let kmax = 0; for (let i = 0; i < t.n; i++) kmax = Math.max(kmax, Math.abs(t.curv[i]));
  console.log(m.id.padEnd(20), 'L=' + t.length.toFixed(0).padStart(5), 'n=' + t.n, 'diff=' + m.difficulty, 'minR=' + (1 / kmax).toFixed(1), 'v[' + vmin.toFixed(1) + ',' + vmax.toFixed(1) + ',avg ' + (vavg / t.n).toFixed(1) + ']', 'ideal=' + ref.lapTime.toFixed(1) + 's', 'ms=' + (performance.now() - t0).toFixed(0), t.errors.concat(t.warnings).join(' | '));
}
let ok = 0;
for (let sd = 1; sd <= 30; sd++) { const m = randomMap(sd, 1 + (sd % 10)); const t = Track.build(m); if (t.valid && !t.warnings.length) ok++; }
console.log('random maps clean:', ok, '/30');
