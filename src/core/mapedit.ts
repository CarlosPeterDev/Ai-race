import { clamp } from './util';

export type Pt = [number, number];

export const dist = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export function pathLength(p: Pt[], closed: boolean): number {
  let L = 0;
  for (let i = 0; i + 1 < p.length; i++) L += dist(p[i], p[i + 1]);
  if (closed && p.length > 1) L += dist(p[p.length - 1], p[0]);
  return L;
}

/** moving average over a closed loop (removes hand jitter) */
export function smoothClosed(p: Pt[], passes = 2, win = 2): Pt[] {
  let cur = p;
  const n = p.length;
  for (let k = 0; k < passes; k++) {
    const next: Pt[] = [];
    for (let i = 0; i < n; i++) {
      let sx = 0;
      let sy = 0;
      let c = 0;
      for (let j = -win; j <= win; j++) {
        const q = cur[(i + j + n) % n];
        sx += q[0];
        sy += q[1];
        c++;
      }
      next.push([sx / c, sy / c]);
    }
    cur = next;
  }
  return cur;
}

export function resampleClosed(p: Pt[], count: number): Pt[] {
  const n = p.length;
  const cum = [0];
  for (let i = 0; i < n; i++) cum.push(cum[i] + dist(p[i], p[(i + 1) % n]));
  const L = cum[n];
  const out: Pt[] = [];
  let seg = 0;
  for (let k = 0; k < count; k++) {
    const t = (k / count) * L;
    while (seg < n - 1 && cum[seg + 1] < t) seg++;
    const f = (t - cum[seg]) / Math.max(1e-9, cum[seg + 1] - cum[seg]);
    const a = p[seg];
    const b = p[(seg + 1) % n];
    out.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
  }
  return out;
}

/**
 * Turn a freehand stroke into a clean closed track:
 * drop jitter, blend the open ends together, smooth, resample to even spacing.
 */
export function strokeToPoints(stroke: Pt[]): Pt[] | null {
  const clean: Pt[] = [];
  for (const q of stroke) {
    const last = clean[clean.length - 1];
    if (!last || dist(q, last) > 0.5) clean.push(q);
  }
  if (clean.length < 6) return null;
  const L = pathLength(clean, false);
  if (L < 60) return null;
  // densify then smooth cyclically; the open gap is closed by a gentle blend
  const dense = resampleClosed(clean, Math.max(60, Math.min(400, Math.round(L / 3))));
  const gap = dist(dense[0], dense[dense.length - 1]);
  const n = dense.length;
  if (gap > L * 0.02) {
    // pull the last ~8% towards the start to close the loop without a kink
    const m = Math.max(3, Math.round(n * 0.08));
    for (let i = 0; i < m; i++) {
      const w = (1 - i / m) * 0.5;
      const j = n - m + i;
      const toX = dense[0][0] - (dense[1][0] - dense[0][0]) * (m - i);
      const toY = dense[0][1] - (dense[1][1] - dense[0][1]) * (m - i);
      dense[j] = [dense[j][0] * (1 - w * (i / m)) + toX * w * (i / m), dense[j][1] * (1 - w * (i / m)) + toY * w * (i / m)];
    }
  }
  const sm = smoothClosed(dense, 3, 3);
  const spacing = clamp(L / 42, 14, 70);
  const count = clamp(Math.round(pathLength(sm, true) / spacing), 10, 90);
  return resampleClosed(sm, count).map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10] as Pt);
}

export function scalePts(p: Pt[], k: number, cx?: number, cy?: number): Pt[] {
  let mx = cx;
  let my = cy;
  if (mx === undefined || my === undefined) {
    mx = 0;
    my = 0;
    for (const q of p) {
      mx += q[0];
      my += q[1];
    }
    mx /= p.length;
    my /= p.length;
  }
  return p.map(([x, y]) => [mx! + (x - mx!) * k, my! + (y - my!) * k] as Pt);
}

export function nearestSegment(p: Pt[], x: number, y: number): { idx: number; t: number; d: number; px: number; py: number } {
  let best = { idx: 0, t: 0, d: Infinity, px: 0, py: 0 };
  const n = p.length;
  for (let i = 0; i < n; i++) {
    const a = p[i];
    const b = p[(i + 1) % n];
    const ex = b[0] - a[0];
    const ey = b[1] - a[1];
    const l2 = ex * ex + ey * ey;
    const t = l2 > 0 ? clamp(((x - a[0]) * ex + (y - a[1]) * ey) / l2, 0, 1) : 0;
    const px = a[0] + ex * t;
    const py = a[1] + ey * t;
    const d = Math.hypot(x - px, y - py);
    if (d < best.d) best = { idx: i, t, d, px, py };
  }
  return best;
}

export function nearestPoint(p: Pt[], x: number, y: number): { idx: number; d: number } {
  let best = { idx: -1, d: Infinity };
  p.forEach((q, i) => {
    const d = Math.hypot(q[0] - x, q[1] - y);
    if (d < best.d) best = { idx: i, d };
  });
  return best;
}

export function bounds(p: Pt[]) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of p) {
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  return { minX, minY, maxX, maxY };
}
