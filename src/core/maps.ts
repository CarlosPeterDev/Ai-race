import { RNG } from './util';
import { Track, type MapDef } from './track';

type P = [number, number];

function finish(
  id: string,
  name: string,
  pts: P[],
  width: number,
  difficulty: number,
  description: string,
): MapDef {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of pts) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  const margin = 40;
  const points = pts.map(([x, y]) => [round1(x - minX + margin), round1(y - minY + margin)] as P);
  return {
    id,
    name,
    world: { width: Math.ceil(maxX - minX + 2 * margin), height: Math.ceil(maxY - minY + 2 * margin) },
    trackWidth: width,
    points,
    difficulty,
    description,
    builtin: true,
  };
}

const round1 = (v: number) => Math.round(v * 10) / 10;

/** star-shaped closed curve r(theta) = R * (1 + sum a_k sin(k theta + phi_k)) */
function polar(
  R: number,
  harmonics: [number, number, number][],
  n = 72,
  sx = 1,
  sy = 1,
  rot = 0,
): P[] {
  const out: P[] = [];
  for (let i = 0; i < n; i++) {
    const th = (i / n) * Math.PI * 2;
    let r = 1;
    for (const [k, a, ph] of harmonics) r += a * Math.sin(k * th + ph);
    r *= R;
    let x = sx * r * Math.cos(th);
    let y = sy * r * Math.sin(th);
    if (rot) {
      const c = Math.cos(rot);
      const s = Math.sin(rot);
      [x, y] = [x * c - y * s, x * s + y * c];
    }
    out.push([x, y]);
  }
  return out;
}

function superellipse(a: number, b: number, p: number, n = 48): P[] {
  const out: P[] = [];
  for (let i = 0; i < n; i++) {
    const th = (i / n) * Math.PI * 2;
    const c = Math.cos(th);
    const s = Math.sin(th);
    out.push([
      a * Math.sign(c) * Math.pow(Math.abs(c), 2 / p),
      b * Math.sign(s) * Math.pow(Math.abs(s), 2 / p),
    ]);
  }
  return out;
}

/** polygon with rounded corners (entry, arc-mid, exit points per vertex) */
function roundedPolygon(v: P[], r: number | number[]): P[] {
  const out: P[] = [];
  const n = v.length;
  for (let i = 0; i < n; i++) {
    const p = v[(i - 1 + n) % n];
    const c = v[i];
    const q = v[(i + 1) % n];
    const rr = Array.isArray(r) ? r[i] : r;
    const d1 = Math.hypot(p[0] - c[0], p[1] - c[1]);
    const d2 = Math.hypot(q[0] - c[0], q[1] - c[1]);
    const l1 = Math.min(rr, d1 * 0.45);
    const l2 = Math.min(rr, d2 * 0.45);
    const e: P = [c[0] + ((p[0] - c[0]) / d1) * l1, c[1] + ((p[1] - c[1]) / d1) * l1];
    const x: P = [c[0] + ((q[0] - c[0]) / d2) * l2, c[1] + ((q[1] - c[1]) / d2) * l2];
    const m: P = [c[0] + 0.3 * (e[0] - c[0] + x[0] - c[0]), c[1] + 0.3 * (e[1] - c[1] + x[1] - c[1])];
    out.push(e, m, x);
  }
  return out;
}

function serpent(L: number, H: number, amp: number, wavesTop: number, wavesBottom: number): P[] {
  const pts: P[] = [];
  const nx = 28;
  // top: left -> right (waves fade to zero slope at both ends so the caps join smoothly)
  for (let i = 0; i <= nx; i++) {
    const t = i / nx;
    const x = -L + 2 * L * t;
    pts.push([x, -H + amp * Math.sin(Math.PI * t) * Math.sin(wavesTop * Math.PI * 2 * t)]);
  }
  // right cap: semicircle from (L,-H) to (L,H)
  for (let i = 1; i < 6; i++) {
    const a = -Math.PI / 2 + (Math.PI * i) / 6;
    pts.push([L + H * Math.cos(a), H * Math.sin(a)]);
  }
  // bottom: right -> left
  for (let i = nx; i >= 0; i--) {
    const t = i / nx;
    const x = -L + 2 * L * t;
    pts.push([x, H + amp * Math.sin(Math.PI * t) * Math.sin(wavesBottom * Math.PI * 2 * t)]);
  }
  // left cap
  for (let i = 1; i < 6; i++) {
    const a = Math.PI / 2 + (Math.PI * i) / 6;
    pts.push([-L + H * Math.cos(a), H * Math.sin(a)]);
  }
  return pts;
}

export function builtinMaps(): MapDef[] {
  const maps: MapDef[] = [];

  maps.push(
    finish('oval-warmup', 'Oval Warm-up', polar(110, [], 48, 1.9, 1.0), 16, 1, 'Wide high-speed oval. Learn to drive.'),
  );

  maps.push(
    finish('rounded-square', 'Rounded Square', superellipse(150, 120, 3.0, 56), 15, 2, 'Four fast corners joined by straights.'),
  );

  maps.push(
    finish(
      'kidney',
      'Kidney Bean',
      polar(135, [[1, 0.2, 0.4], [2, 0.1, 1.2]], 60, 1.35, 1),
      14,
      3,
      'Long sweepers with a changing radius.',
    ),
  );

  maps.push(
    finish('teardrop', 'Teardrop', polar(135, [[1, 0.46, 0], [2, 0.06, 0.6]], 60, 1.15, 1), 13, 3, 'Wide bowl that tightens into a tip.'),
  );

  maps.push(
    finish('trefoil', 'Trefoil', polar(155, [[3, 0.2, 0.3]], 72), 13, 4, 'Three lobes: corner after corner.'),
  );

  maps.push(
    finish(
      'chicane-loop',
      'Chicane Loop',
      polar(160, [[2, 0.13, 0.8], [5, 0.075, 0.2]], 80, 1.2, 1),
      12,
      5,
      'Flowing esses and quick direction changes.',
    ),
  );

  maps.push(finish('serpent', 'Serpent', serpent(260, 120, 38, 3, 2), 12, 5, 'A snake of weaving chicanes between long straights.'));

  // paperclip with hairpins and a dog-leg
  maps.push(
    finish(
      'hairpin-alley',
      'Hairpin Alley',
      roundedPolygon(
        [
          [0, 0],
          [380, 0],
          [380, 70],
          [140, 70],
          [140, 150],
          [420, 150],
          [420, 290],
          [60, 290],
          [60, 215],
          [-40, 215],
          [-40, 60],
        ],
        [22, 26, 22, 22, 22, 24, 24, 22, 20, 22, 22],
      ),
      12,
      6,
      'Long straights ending in heavy braking zones.',
    ),
  );

  maps.push(
    finish(
      'grand-prix',
      'Grand Prix',
      roundedPolygon(
        [
          [0, 0],
          [460, 0],
          [520, 30],
          [540, 110],
          [470, 150],
          [390, 110],
          [330, 150],
          [340, 240],
          [260, 280],
          [180, 220],
          [100, 280],
          [20, 250],
          [-30, 170],
          [-20, 70],
        ],
        [30, 55, 50, 38, 30, 28, 34, 26, 26, 24, 30, 40, 40, 36],
      ),
      13,
      6,
      'A varied circuit: main straight, fast kinks, hairpin and a long final sweep.',
    ),
  );

  maps.push(
    finish(
      'bean-maze',
      'Bean Maze',
      polar(175, [[2, 0.14, 0.2], [3, 0.12, 1.1], [7, 0.055, 0.5]], 96, 1.25, 1),
      11,
      7,
      'Lumpy and unpredictable with tight kinks.',
    ),
  );

  maps.push(
    finish(
      'monaco-streets',
      'City Streets',
      roundedPolygon(
        [
          [0, 0],
          [190, 0],
          [190, 60],
          [260, 60],
          [260, 0],
          [380, 0],
          [380, 140],
          [300, 140],
          [300, 100],
          [220, 100],
          [220, 210],
          [330, 210],
          [330, 290],
          [150, 290],
          [150, 190],
          [90, 190],
          [90, 270],
          [0, 270],
        ],
        14,
      ),
      10,
      8,
      'Narrow street circuit with 90 degree corners and almost no run-off.',
    ),
  );

  maps.push(
    finish(
      'needle-eye',
      'Needle Eye',
      roundedPolygon(
        [
          [0, 0],
          [60, 0],
          [60, 220],
          [125, 220],
          [125, 0],
          [190, 0],
          [190, 220],
          [255, 220],
          [255, -60],
          [-60, -60],
          [-60, 290],
          [0, 290],
        ],
        [20, 17, 17, 17, 17, 17, 17, 17, 26, 26, 22, 20],
      ),
      9,
      8,
      'Narrow serpentine with hairpins. Precision needed.',
    ),
  );

  maps.push(
    finish(
      'technical-mountain',
      'Technical Mountain',
      polar(190, [[3, 0.08, 0.4], [5, 0.075, 1.0], [8, 0.045, 2.0], [11, 0.025, 0.7]], 120, 1.2, 1),
      9,
      9,
      'Relentless bends on a narrow road.',
    ),
  );

  maps.push(
    finish(
      'figure-hook',
      'The Hook',
      polar(150, [[1, 0.5, 0.2], [2, 0.18, 1.0], [4, 0.06, 0.1]], 84, 1.1, 1),
      11,
      7,
      'Big hook-shaped loop; mixed corner speeds.',
    ),
  );

  maps.push(
    finish(
      'mega-loop',
      'Mega Loop',
      polar(310, [[2, 0.09, 0.6], [3, 0.06, 1.6]], 96, 1.3, 1),
      20,
      6,
      'A 2+ km circuit that is bigger than any screen: test the camera.',
    ),
  );

  return maps;
}

/* ------------------------------------------------------------------ */
/* Procedural maps (training generalisation)                          */
/* ------------------------------------------------------------------ */

const genCache = new Map<string, MapDef>();

export function randomMap(seed: number, difficulty: number): MapDef {
  const key = `${seed}|${difficulty}`;
  const hit = genCache.get(key);
  if (hit) return hit;
  const rng = new RNG(seed * 7919 + 13);
  let best: MapDef | null = null;
  for (let attempt = 0; attempt < 14; attempt++) {
    const d = Math.max(1, Math.min(10, difficulty));
    const R = rng.range(100, 230);
    const nh = 1 + Math.floor(rng.next() * (2 + d / 4));
    const harm: [number, number, number][] = [];
    for (let h = 0; h < nh; h++) {
      const k = 1 + Math.floor(rng.next() * (3 + d * 0.6));
      const amp = (rng.range(0.04, 0.16) * (0.5 + d / 8)) / Math.max(1, k * 0.35);
      harm.push([k, Math.min(0.32, amp), rng.range(0, 6.28)]);
    }
    const sx = rng.range(1, 1.6);
    const width = Math.max(8, 17 - d * 0.8 + rng.range(-1, 1.5));
    const pts = polar(R, harm, 84, sx, 1, rng.range(0, 3.14));
    const def = finish(`gen-${seed}-${attempt}`, `Generated ${seed}`, pts, width, d, 'Procedural track');
    def.builtin = false;
    const t = Track.build(def);
    if (t.valid && t.warnings.length === 0 && t.length > 400 && t.length < 3500) {
      best = def;
      break;
    }
    if (!best && t.valid) best = def;
  }
  if (!best) best = finish(`gen-${seed}-fb`, `Generated ${seed}`, polar(130, [], 48, 1.6, 1), 14, 1, 'Procedural track');
  genCache.set(key, best);
  if (genCache.size > 200) {
    const first = genCache.keys().next().value;
    if (first !== undefined) genCache.delete(first);
  }
  return best;
}
