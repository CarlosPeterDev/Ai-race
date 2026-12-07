import { strokeToPoints } from '../src/core/mapedit';
import { parseMapJson } from '../src/core/track';
let fails = 0; const ok = (c: boolean, m: string) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const rnd = (s: number) => () => (s = (s * 16807) % 2147483647) / 2147483647;
const r = rnd(7);
// wobbly hand-drawn bean, ends not meeting, ~1500 px of stroke
const stroke: [number, number][] = [];
for (let i = 0; i <= 260; i++) { const t = (i / 260) * Math.PI * 2 * 0.97; const R = 260 * (1 + 0.25 * Math.sin(2 * t) + 0.12 * Math.sin(3 * t + 1)); stroke.push([500 + 1.35 * R * Math.cos(t) + (r() - 0.5) * 5, 400 + R * Math.sin(t) + (r() - 0.5) * 5]); }
const pts = strokeToPoints(stroke)!; ok(!!pts, 'stroke converted'); console.log('  points:', pts.length);
const chk = parseMapJson({ name: 'drawn', trackWidth: 14, points: pts });
ok(!!chk.def, 'drawn track is valid: ' + chk.errors.join(';') + chk.warnings.join(';'));
ok(!strokeToPoints([[0, 0], [1, 1], [2, 2]]), 'tiny scribble rejected');
console.log(fails ? fails + ' FAILED' : 'all passed'); process.exit(fails ? 1 : 0);
