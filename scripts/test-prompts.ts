import { buildMapPrompt, buildSettingsPrompt, extractJson } from '../src/ai/prompts';
import { parseMapJson } from '../src/core/track';
import { defaultSettings, mergeSettings } from '../src/core/settings';
let fails = 0; const ok = (c: boolean, m: string) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const p = buildMapPrompt({ description: 'A fast circuit with a long straight and a hairpin', difficulty: 6, lengthMeters: 1800, trackWidth: 12, variableWidth: true, carWidth: 1.85 });
const ex = extractJson(p.split('```json\n')[2].split('```')[0]);
ok(!ex.error, 'example JSON extractable from the prompt'); const chk = parseMapJson(ex.value);
ok(!!chk.def && chk.errors.length === 0, 'prompt example is a valid map: ' + chk.errors.join(';') + ' ' + chk.warnings.join(';'));
// messy chat answers
const messy = 'Sure! Here is your track:\n```json\n{\n  "name": "Chat Track", // nice\n  "trackWidth": 14,\n  "points": [[0,0],[150,0],[260,60],[300,160],[240,250],[120,270],[20,220],[-30,120],],\n}\n```\nHope you like it!';
const m2 = extractJson(messy); ok(!m2.error, 'tolerates comments and trailing commas'); const c2 = parseMapJson(m2.value);
ok(!!c2.def, 'messy map accepted: ' + c2.errors.join(';'));
ok(!!extractJson('blah {"a":1} blah').value, 'bare JSON inside prose');
// bad maps rejected
ok(!parseMapJson({ points: [[0, 0], [10, 0], [10, 10]] }).def, 'too few points rejected');
const figure8 = { points: [[0,0],[100,0],[200,100],[200,200],[100,200],[0,100],[0,0+1],[-1,-1]].slice(0,0).concat([[0,0],[150,0],[300,100],[300,200],[150,100],[0,0+200-100-100+0] as any,[0,200],[-100,100]] as any) };
const crossing = { trackWidth: 20, points: [[0,0],[200,200],[400,0],[400,200],[200,0],[0,200]] };
const bad = parseMapJson(crossing); console.log('  self-crossing result:', bad.def ? 'ACCEPTED' : 'rejected', bad.errors[0] ?? '');
ok(!bad.def, 'self-crossing track rejected');
// settings
const s = defaultSettings(); const sp = buildSettingsPrompt('make the car faster and grippier', s);
ok(sp.includes('car.mu') && sp.includes('reward.aggression') && sp.length > 3000, 'settings prompt lists keys (' + sp.length + ' chars)');
const r = mergeSettings(s, { car: { mu: 9, power: 250000 }, reward: { aggression: 0.95 }, bogus: 1, ppo: { epochs: 3.7 }, net: { hidden: [64, 64] }, sensors: { count: 9 } });
ok(r.settings.car.mu === 2.2 && r.settings.car.power === 250000 && r.settings.ppo.epochs === 4 && r.settings.sensors.count === 9, 'merge clamps / rounds / ignores unknown: ' + r.warnings.join('; '));
const r2 = mergeSettings(s, { sensors: { angles: [-90, -60, -30, 0, 30, 60, 90, 10] } });
ok(r2.settings.sensors.count === 8 && r2.settings.sensors.angles!.length === 8, 'custom sensor angles set the count');
console.log(fails ? fails + ' FAILED' : 'all passed'); process.exit(fails ? 1 : 0);
