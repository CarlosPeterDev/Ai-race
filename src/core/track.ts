import { clamp, wrapAngle } from './util';
import type { CarParams } from './settings';

export interface MapDef {
  id: string;
  name: string;
  world: { width: number; height: number };
  trackWidth: number;
  points: [number, number][];
  widths?: number[];
  difficulty: number; // 1..10
  description?: string;
  builtin?: boolean;
}

const G = 9.81;

/** Result of locating a point relative to the centerline. */
export interface Locate {
  idx: number; // nearest sample index
  s: number; // arc length position in [0, L)
  off: number; // signed lateral offset (left +)
  tx: number;
  ty: number;
}

export interface Reference {
  off: Float64Array; // racing line lateral offset per sample
  px: Float64Array;
  py: Float64Array;
  kappa: Float64Array;
  vref: Float64Array;
  v2: Float64Array;
  tcum: Float64Array; // length n+1, cumulative reference time
  lapTime: number;
  aBrake: number;
}

/* ------------------------------------------------------------------ */
/* Catmull-Rom (centripetal) helpers                                  */
/* ------------------------------------------------------------------ */

function crSegment(
  p0: [number, number],
  p1: [number, number],
  p2: [number, number],
  p3: [number, number],
  out: number[],
) {
  const alpha = 0.5;
  const d = (a: [number, number], b: [number, number]) =>
    Math.pow(Math.max(Math.hypot(b[0] - a[0], b[1] - a[1]), 1e-3), alpha);
  const t0 = 0;
  const t1 = t0 + d(p0, p1);
  const t2 = t1 + d(p1, p2);
  const t3 = t2 + d(p2, p3);
  const segLen = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
  const steps = Math.max(8, Math.ceil(segLen / 1.5));
  for (let k = 0; k < steps; k++) {
    const t = t1 + ((t2 - t1) * k) / steps;
    const res: number[] = [0, 0];
    for (let c = 0; c < 2; c++) {
      const a1 = ((t1 - t) / (t1 - t0)) * p0[c] + ((t - t0) / (t1 - t0)) * p1[c];
      const a2 = ((t2 - t) / (t2 - t1)) * p1[c] + ((t - t1) / (t2 - t1)) * p2[c];
      const a3 = ((t3 - t) / (t3 - t2)) * p2[c] + ((t - t2) / (t3 - t2)) * p3[c];
      const b1 = ((t2 - t) / (t2 - t0)) * a1 + ((t - t0) / (t2 - t0)) * a2;
      const b2 = ((t3 - t) / (t3 - t1)) * a2 + ((t - t1) / (t3 - t1)) * a3;
      res[c] = ((t2 - t) / (t2 - t1)) * b1 + ((t - t1) / (t2 - t1)) * b2;
    }
    out.push(res[0], res[1]);
  }
}

function gaussianSmoothCyclic(src: Float64Array, sigmaSamples: number): Float64Array {
  const n = src.length;
  const half = Math.max(1, Math.ceil(sigmaSamples * 3));
  const w = new Float64Array(2 * half + 1);
  let sum = 0;
  for (let k = -half; k <= half; k++) {
    const v = Math.exp(-(k * k) / (2 * sigmaSamples * sigmaSamples));
    w[k + half] = v;
    sum += v;
  }
  for (let k = 0; k < w.length; k++) w[k] /= sum;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -half; k <= half; k++) {
      let j = (i + k) % n;
      if (j < 0) j += n;
      acc += w[k + half] * src[j];
    }
    out[i] = acc;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Track                                                              */
/* ------------------------------------------------------------------ */

export class Track {
  def!: MapDef;
  n = 0;
  ds = 2;
  length = 0;
  cx!: Float64Array;
  cy!: Float64Array;
  tx!: Float64Array;
  ty!: Float64Array;
  nx!: Float64Array;
  ny!: Float64Array;
  curv!: Float64Array;
  hw!: Float64Array;
  lx!: Float64Array;
  ly!: Float64Array;
  rx!: Float64Array;
  ry!: Float64Array;
  minX = 0;
  minY = 0;
  maxX = 0;
  maxY = 0;
  warnings: string[] = [];
  errors: string[] = [];
  maxHalfWidth = 0;

  // walls
  nSeg = 0;
  segAx!: Float64Array;
  segAy!: Float64Array;
  segBx!: Float64Array;
  segBy!: Float64Array;
  private gx0 = 0;
  private gy0 = 0;
  private cs = 8;
  private gw = 0;
  private gh = 0;
  private cellStart!: Int32Array;
  private cellItems!: Int32Array;
  private stamp!: Int32Array;
  private stampCtr = 0;

  private refCache = new Map<string, Reference>();

  // collision query output buffers
  hitCount = 0;
  hitPx = new Float64Array(32);
  hitPy = new Float64Array(32);
  hitNx = new Float64Array(32);
  hitNy = new Float64Array(32);
  hitPen = new Float64Array(32);

  static build(def: MapDef, ds = 2): Track {
    const t = new Track();
    t.def = def;
    t.ds = ds;
    t.construct();
    return t;
  }

  get valid(): boolean {
    return this.errors.length === 0;
  }

  private construct() {
    const def = this.def;
    const pts = def.points;
    const m = pts.length;
    if (m < 4) {
      this.errors.push('A track needs at least 4 control points.');
      this.initEmpty();
      return;
    }
    // dense Catmull-Rom with arc positions of the control points
    const dense: number[] = [];
    const ctrlDenseIdx: number[] = [];
    for (let i = 0; i < m; i++) {
      ctrlDenseIdx.push(dense.length / 2);
      crSegment(pts[(i - 1 + m) % m], pts[i], pts[(i + 1) % m], pts[(i + 2) % m], dense);
    }
    const nd = dense.length / 2;
    const cum = new Float64Array(nd + 1);
    for (let i = 0; i < nd; i++) {
      const j = (i + 1) % nd;
      cum[i + 1] =
        cum[i] + Math.hypot(dense[2 * j] - dense[2 * i], dense[2 * j + 1] - dense[2 * i + 1]);
    }
    const L = cum[nd];
    const n = Math.max(24, Math.round(L / this.ds));
    this.n = n;
    this.length = L;
    this.ds = L / n;
    this.cx = new Float64Array(n);
    this.cy = new Float64Array(n);
    let p = 0;
    for (let k = 0; k < n; k++) {
      const target = (k * L) / n;
      while (p < nd - 1 && cum[p + 1] < target) p++;
      const seg = cum[p + 1] - cum[p];
      const f = seg > 1e-9 ? (target - cum[p]) / seg : 0;
      const j = (p + 1) % nd;
      this.cx[k] = dense[2 * p] + (dense[2 * j] - dense[2 * p]) * f;
      this.cy[k] = dense[2 * p + 1] + (dense[2 * j + 1] - dense[2 * p + 1]) * f;
    }
    this.computeFrames();
    // widths
    const ctrlArc = ctrlDenseIdx.map((di) => cum[di]);
    this.computeWidths(ctrlArc);
    this.buildBoundaries();
    this.buildWalls();
    this.checkOverlap();
  }

  private initEmpty() {
    const n = 24;
    this.n = n;
    this.length = n * this.ds;
    this.cx = new Float64Array(n);
    this.cy = new Float64Array(n);
    this.computeFramesSafe();
  }

  private computeFramesSafe() {
    const n = this.n;
    this.tx = new Float64Array(n).fill(1);
    this.ty = new Float64Array(n);
    this.nx = new Float64Array(n);
    this.ny = new Float64Array(n).fill(1);
    this.curv = new Float64Array(n);
    this.hw = new Float64Array(n).fill(5);
    this.lx = new Float64Array(n);
    this.ly = new Float64Array(n);
    this.rx = new Float64Array(n);
    this.ry = new Float64Array(n);
    this.segAx = new Float64Array(0);
    this.segAy = new Float64Array(0);
    this.segBx = new Float64Array(0);
    this.segBy = new Float64Array(0);
    this.cellStart = new Int32Array(2);
    this.cellItems = new Int32Array(0);
    this.stamp = new Int32Array(0);
  }

  private computeFrames() {
    const n = this.n;
    const { cx, cy } = this;
    this.tx = new Float64Array(n);
    this.ty = new Float64Array(n);
    this.nx = new Float64Array(n);
    this.ny = new Float64Array(n);
    const th = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const a = (i - 1 + n) % n;
      const b = (i + 1) % n;
      let dx = cx[b] - cx[a];
      let dy = cy[b] - cy[a];
      const l = Math.hypot(dx, dy) || 1;
      dx /= l;
      dy /= l;
      this.tx[i] = dx;
      this.ty[i] = dy;
      this.nx[i] = -dy;
      this.ny[i] = dx;
      th[i] = Math.atan2(dy, dx);
    }
    const k0 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const a = (i - 1 + n) % n;
      const b = (i + 1) % n;
      k0[i] = wrapAngle(th[b] - th[a]) / (2 * this.ds);
    }
    // light smoothing
    const k1 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      let w = 0;
      for (let k = -2; k <= 2; k++) {
        const wk = 3 - Math.abs(k);
        acc += wk * k0[(i + k + n) % n];
        w += wk;
      }
      k1[i] = acc / w;
    }
    this.curv = k1;
  }

  private computeWidths(ctrlArc: number[]) {
    const n = this.n;
    const def = this.def;
    const base = clamp(def.trackWidth || 12, 3, 60);
    const hw = new Float64Array(n);
    const m = def.points.length;
    const widths = def.widths && def.widths.length === m ? def.widths : null;
    for (let i = 0; i < n; i++) {
      if (!widths) {
        hw[i] = base / 2;
        continue;
      }
      const s = i * this.ds;
      // find control interval
      let k = m - 1;
      for (let q = 0; q < m; q++) {
        if (ctrlArc[q] <= s) k = q;
      }
      const k2 = (k + 1) % m;
      const a0 = ctrlArc[k];
      let a1 = ctrlArc[k2];
      if (a1 <= a0) a1 += this.length;
      const ss = s >= a0 ? s : s + this.length;
      const f = clamp((ss - a0) / Math.max(1e-6, a1 - a0), 0, 1);
      const w0 = clamp(widths[k], 3, 60);
      const w1 = clamp(widths[k2], 3, 60);
      hw[i] = (w0 + (w1 - w0) * f) / 2;
    }
    // clamp half width by local radius of curvature so the inner wall never loops
    let clamped = 0;
    const lim = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let mk = 1e-3;
      for (let k = -4; k <= 4; k++) mk = Math.max(mk, Math.abs(this.curv[(i + k + n) % n]));
      lim[i] = 0.78 / mk;
    }
    for (let i = 0; i < n; i++) {
      if (lim[i] < hw[i]) {
        clamped++;
        hw[i] = Math.max(2.2, lim[i]);
      }
    }
    // smooth (keep minimum)
    for (let pass = 0; pass < 3; pass++) {
      const tmp = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const sm = 0.25 * hw[(i - 1 + n) % n] + 0.5 * hw[i] + 0.25 * hw[(i + 1) % n];
        tmp[i] = Math.min(hw[i], sm);
      }
      hw.set(tmp);
    }
    if (clamped > n * 0.03) {
      this.warnings.push(
        `Track is too wide for its tightest corners; width was reduced in ${Math.round((clamped / n) * 100)}% of the track.`,
      );
    }
    this.hw = hw;
    let mx = 0;
    for (let i = 0; i < n; i++) mx = Math.max(mx, hw[i]);
    this.maxHalfWidth = mx;
  }

  private buildBoundaries() {
    const n = this.n;
    this.lx = new Float64Array(n);
    this.ly = new Float64Array(n);
    this.rx = new Float64Array(n);
    this.ry = new Float64Array(n);
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      this.lx[i] = this.cx[i] + this.nx[i] * this.hw[i];
      this.ly[i] = this.cy[i] + this.ny[i] * this.hw[i];
      this.rx[i] = this.cx[i] - this.nx[i] * this.hw[i];
      this.ry[i] = this.cy[i] - this.ny[i] * this.hw[i];
      minX = Math.min(minX, this.lx[i], this.rx[i]);
      maxX = Math.max(maxX, this.lx[i], this.rx[i]);
      minY = Math.min(minY, this.ly[i], this.ry[i]);
      maxY = Math.max(maxY, this.ly[i], this.ry[i]);
    }
    this.minX = minX;
    this.minY = minY;
    this.maxX = maxX;
    this.maxY = maxY;
  }

  private buildWalls() {
    const n = this.n;
    const nSeg = 2 * n;
    this.nSeg = nSeg;
    this.segAx = new Float64Array(nSeg);
    this.segAy = new Float64Array(nSeg);
    this.segBx = new Float64Array(nSeg);
    this.segBy = new Float64Array(nSeg);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      this.segAx[i] = this.lx[i];
      this.segAy[i] = this.ly[i];
      this.segBx[i] = this.lx[j];
      this.segBy[i] = this.ly[j];
      this.segAx[n + i] = this.rx[i];
      this.segAy[n + i] = this.ry[i];
      this.segBx[n + i] = this.rx[j];
      this.segBy[n + i] = this.ry[j];
    }
    const cs = this.cs;
    this.gx0 = this.minX - 2 * cs;
    this.gy0 = this.minY - 2 * cs;
    this.gw = Math.ceil((this.maxX - this.minX + 4 * cs) / cs) + 1;
    this.gh = Math.ceil((this.maxY - this.minY + 4 * cs) / cs) + 1;
    const nCells = this.gw * this.gh;
    const counts = new Int32Array(nCells + 1);
    const cellRange = (i: number) => {
      const x0 = Math.min(this.segAx[i], this.segBx[i]);
      const x1 = Math.max(this.segAx[i], this.segBx[i]);
      const y0 = Math.min(this.segAy[i], this.segBy[i]);
      const y1 = Math.max(this.segAy[i], this.segBy[i]);
      return [
        Math.floor((x0 - this.gx0) / cs),
        Math.floor((x1 - this.gx0) / cs),
        Math.floor((y0 - this.gy0) / cs),
        Math.floor((y1 - this.gy0) / cs),
      ];
    };
    for (let i = 0; i < nSeg; i++) {
      const [a, b, c, d] = cellRange(i);
      for (let cy = c; cy <= d; cy++) for (let cx = a; cx <= b; cx++) counts[cy * this.gw + cx + 1]++;
    }
    for (let i = 0; i < nCells; i++) counts[i + 1] += counts[i];
    this.cellStart = counts;
    this.cellItems = new Int32Array(counts[nCells]);
    const fill = new Int32Array(nCells);
    for (let i = 0; i < nSeg; i++) {
      const [a, b, c, d] = cellRange(i);
      for (let cy = c; cy <= d; cy++)
        for (let cx = a; cx <= b; cx++) {
          const cell = cy * this.gw + cx;
          this.cellItems[this.cellStart[cell] + fill[cell]++] = i;
        }
    }
    this.stamp = new Int32Array(nSeg);
    this.stampCtr = 0;
  }

  private checkOverlap() {
    const n = this.n;
    let reported = 0;
    for (let i = 0; i < n && reported < 1; i += 2) {
      for (let j = i + 1; j < n; j++) {
        let dd = j - i;
        if (dd > n - dd) dd = n - dd;
        const need = this.hw[i] + this.hw[j];
        if (dd * this.ds < need * 2 + 24) continue;
        const dx = this.cx[i] - this.cx[j];
        const dy = this.cy[i] - this.cy[j];
        if (dx * dx + dy * dy < (need + 1.5) * (need + 1.5)) {
          this.errors.push(
            `Track overlaps itself near (${this.cx[i].toFixed(0)}, ${this.cy[i].toFixed(0)}). Move those sections apart or reduce the width.`,
          );
          reported++;
          break;
        }
      }
    }
  }

  /* ---------------- queries ---------------- */

  /** Ray cast against the walls. dx,dy must be unit length. */
  raycast(ox: number, oy: number, dx: number, dy: number, maxD: number): number {
    const cs = this.cs;
    const gw = this.gw;
    const gh = this.gh;
    let cx = Math.floor((ox - this.gx0) / cs);
    let cy = Math.floor((oy - this.gy0) / cs);
    const stepX = dx > 0 ? 1 : -1;
    const stepY = dy > 0 ? 1 : -1;
    const invDx = dx !== 0 ? 1 / dx : Infinity;
    const invDy = dy !== 0 ? 1 / dy : Infinity;
    let tMaxX =
      dx !== 0 ? ((dx > 0 ? cx + 1 : cx) * cs + this.gx0 - ox) * invDx : Infinity;
    let tMaxY =
      dy !== 0 ? ((dy > 0 ? cy + 1 : cy) * cs + this.gy0 - oy) * invDy : Infinity;
    const tDx = dx !== 0 ? Math.abs(cs * invDx) : Infinity;
    const tDy = dy !== 0 ? Math.abs(cs * invDy) : Infinity;
    let best = maxD;
    const ctr = ++this.stampCtr;
    const { segAx, segAy, segBx, segBy, stamp, cellStart, cellItems } = this;
    for (let guard = 0; guard < 256; guard++) {
      if (cx >= 0 && cy >= 0 && cx < gw && cy < gh) {
        const cell = cy * gw + cx;
        for (let q = cellStart[cell]; q < cellStart[cell + 1]; q++) {
          const id = cellItems[q];
          if (stamp[id] === ctr) continue;
          stamp[id] = ctr;
          const ax = segAx[id];
          const ay = segAy[id];
          const ex = segBx[id] - ax;
          const ey = segBy[id] - ay;
          const denom = dx * ey - dy * ex;
          if (denom > -1e-12 && denom < 1e-12) continue;
          const t = ((ax - ox) * ey - (ay - oy) * ex) / denom;
          if (t < 0 || t >= best) continue;
          const u = ((ax - ox) * dy - (ay - oy) * dx) / denom;
          if (u >= 0 && u <= 1) best = t;
        }
      } else if (
        (cx < -1 && stepX < 0) ||
        (cx > gw && stepX > 0) ||
        (cy < -1 && stepY < 0) ||
        (cy > gh && stepY > 0)
      ) {
        break;
      }
      const tn = tMaxX < tMaxY ? tMaxX : tMaxY;
      if (tn > best) break;
      if (tMaxX < tMaxY) {
        cx += stepX;
        tMaxX += tDx;
      } else {
        cy += stepY;
        tMaxY += tDy;
      }
    }
    return best;
  }

  /** Collect wall contacts for a circle. Fills hit* buffers, returns count. */
  collideCircle(x: number, y: number, r: number): number {
    this.hitCount = 0;
    const cs = this.cs;
    const a = Math.floor((x - r - this.gx0) / cs);
    const b = Math.floor((x + r - this.gx0) / cs);
    const c = Math.floor((y - r - this.gy0) / cs);
    const d = Math.floor((y + r - this.gy0) / cs);
    const ctr = ++this.stampCtr;
    const { segAx, segAy, segBx, segBy, stamp, cellStart, cellItems } = this;
    for (let cy = Math.max(0, c); cy <= Math.min(this.gh - 1, d); cy++) {
      for (let cx = Math.max(0, a); cx <= Math.min(this.gw - 1, b); cx++) {
        const cell = cy * this.gw + cx;
        for (let q = cellStart[cell]; q < cellStart[cell + 1]; q++) {
          const id = cellItems[q];
          if (stamp[id] === ctr) continue;
          stamp[id] = ctr;
          const ax = segAx[id];
          const ay = segAy[id];
          const ex = segBx[id] - ax;
          const ey = segBy[id] - ay;
          const l2 = ex * ex + ey * ey;
          let t = l2 > 0 ? ((x - ax) * ex + (y - ay) * ey) / l2 : 0;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
          const px = ax + ex * t;
          const py = ay + ey * t;
          const dx = x - px;
          const dy = y - py;
          const dist2 = dx * dx + dy * dy;
          if (dist2 < r * r && this.hitCount < 32) {
            const dist = Math.sqrt(dist2);
            const k = this.hitCount++;
            this.hitPx[k] = px;
            this.hitPy[k] = py;
            if (dist > 1e-6) {
              this.hitNx[k] = dx / dist;
              this.hitNy[k] = dy / dist;
            } else {
              // centre exactly on wall: push towards the road centre
              this.hitNx[k] = -ey;
              this.hitNy[k] = ex;
              const l = Math.hypot(ex, ey) || 1;
              this.hitNx[k] /= l;
              this.hitNy[k] /= l;
            }
            this.hitPen[k] = r - dist;
          }
        }
      }
    }
    return this.hitCount;
  }

  /** Find nearest centerline position. */
  locate(x: number, y: number, hint: number, out: Locate): Locate {
    const n = this.n;
    let best = -1;
    let bd = Infinity;
    const W = 30;
    if (hint >= 0) {
      for (let k = -W; k <= W; k++) {
        const i = (((hint + k) % n) + n) % n;
        const dx = x - this.cx[i];
        const dy = y - this.cy[i];
        const d2 = dx * dx + dy * dy;
        if (d2 < bd) {
          bd = d2;
          best = i;
        }
      }
    }
    const lim = (this.maxHalfWidth + 12) * (this.maxHalfWidth + 12);
    if (best < 0 || bd > lim) {
      bd = Infinity;
      for (let i = 0; i < n; i++) {
        const dx = x - this.cx[i];
        const dy = y - this.cy[i];
        const d2 = dx * dx + dy * dy;
        if (d2 < bd) {
          bd = d2;
          best = i;
        }
      }
    }
    // refine on the two adjacent segments
    const i0 = best;
    const prev = (best - 1 + n) % n;
    const next = (best + 1) % n;
    const proj = (a: number, b: number) => {
      const ex = this.cx[b] - this.cx[a];
      const ey = this.cy[b] - this.cy[a];
      const l2 = ex * ex + ey * ey;
      let t = l2 > 0 ? ((x - this.cx[a]) * ex + (y - this.cy[a]) * ey) / l2 : 0;
      t = clamp(t, 0, 1);
      const px = this.cx[a] + ex * t;
      const py = this.cy[a] + ey * t;
      return { t, d2: (x - px) * (x - px) + (y - py) * (y - py) };
    };
    const A = proj(prev, i0);
    const B = proj(i0, next);
    let seg: number;
    let t: number;
    if (A.d2 < B.d2) {
      seg = prev;
      t = A.t;
    } else {
      seg = i0;
      t = B.t;
    }
    const s2 = (seg + 1) % n;
    out.idx = t > 0.5 ? s2 : seg;
    out.s = (seg + t) * this.ds;
    let tx = this.tx[seg] * (1 - t) + this.tx[s2] * t;
    let ty = this.ty[seg] * (1 - t) + this.ty[s2] * t;
    const tl = Math.hypot(tx, ty) || 1;
    tx /= tl;
    ty /= tl;
    out.tx = tx;
    out.ty = ty;
    const px = this.cx[seg] + (this.cx[s2] - this.cx[seg]) * t;
    const py = this.cy[seg] + (this.cy[s2] - this.cy[seg]) * t;
    out.off = (x - px) * -ty + (y - py) * tx;
    if (out.s >= this.length) out.s -= this.length;
    return out;
  }

  /** Interpolated centerline point at arc length s (wraps). */
  pointAt(s: number, out: { x: number; y: number; tx: number; ty: number; k: number; hw: number }) {
    const n = this.n;
    let f = s / this.ds;
    f = ((f % n) + n) % n;
    const i = Math.floor(f);
    const t = f - i;
    const j = (i + 1) % n;
    out.x = this.cx[i] + (this.cx[j] - this.cx[i]) * t;
    out.y = this.cy[i] + (this.cy[j] - this.cy[i]) * t;
    let tx = this.tx[i] + (this.tx[j] - this.tx[i]) * t;
    let ty = this.ty[i] + (this.ty[j] - this.ty[i]) * t;
    const l = Math.hypot(tx, ty) || 1;
    out.tx = tx / l;
    out.ty = ty / l;
    out.k = this.curv[i] + (this.curv[j] - this.curv[i]) * t;
    out.hw = this.hw[i] + (this.hw[j] - this.hw[i]) * t;
  }

  /** Start line pose (sample 0). */
  startPose(): { x: number; y: number; th: number } {
    return { x: this.cx[0], y: this.cy[0], th: Math.atan2(this.ty[0], this.tx[0]) };
  }

  /* ---------------- reference (racing line + pace) ---------------- */

  reference(car: CarParams, aggression: number): Reference {
    const key = `${car.mass}|${car.mu}|${car.power}|${car.engineForce}|${car.brakeForce}|${car.drag}|${car.downforce}|${car.width}|${car.maxSpeed}|${aggression.toFixed(3)}`;
    let r = this.refCache.get(key);
    if (!r) {
      r = this.buildReference(car, aggression);
      this.refCache.set(key, r);
      if (this.refCache.size > 6) {
        const first = this.refCache.keys().next().value;
        if (first !== undefined) this.refCache.delete(first);
      }
    }
    return r;
  }

  private buildReference(car: CarParams, aggression: number): Reference {
    const n = this.n;
    const ds = this.ds;
    const margin = car.width / 2 + 0.7;
    // --- racing line: difference-of-gaussians on curvature gives
    //     outside - inside(apex) - outside, then a light polish.
    const kN = gaussianSmoothCyclic(this.curv, Math.max(1, 9 / ds));
    const kW = gaussianSmoothCyclic(this.curv, Math.max(1.5, 28 / ds));
    const off = new Float64Array(n);
    const bound = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      bound[i] = Math.max(0, this.hw[i] - margin);
      off[i] = bound[i] * Math.tanh(30 * (kN[i] - 0.72 * kW[i]));
    }
    const px = new Float64Array(n);
    const py = new Float64Array(n);
    const place = () => {
      for (let i = 0; i < n; i++) {
        px[i] = this.cx[i] + this.nx[i] * off[i];
        py[i] = this.cy[i] + this.ny[i] * off[i];
      }
    };
    place();
    // polish: Laplacian relaxation with road bounds (removes kinks, shortens path)
    for (let it = 0; it < 40; it++) {
      for (let i = 0; i < n; i++) {
        const a = (i - 1 + n) % n;
        const b = (i + 1) % n;
        const tx = 0.5 * (px[a] + px[b]);
        const ty = 0.5 * (py[a] + py[b]);
        const dn = (tx - this.cx[i]) * this.nx[i] + (ty - this.cy[i]) * this.ny[i];
        const nd = clamp(off[i] + 0.35 * (dn - off[i]), -bound[i], bound[i]);
        off[i] = nd;
        px[i] = this.cx[i] + this.nx[i] * nd;
        py[i] = this.cy[i] + this.ny[i] * nd;
      }
    }
    // curvature of racing line (Menger)
    const kap0 = new Float64Array(n);
    const seg = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const a = (i - 1 + n) % n;
      const b = (i + 1) % n;
      const x1 = px[a];
      const y1 = py[a];
      const x2 = px[i];
      const y2 = py[i];
      const x3 = px[b];
      const y3 = py[b];
      const cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2);
      const d12 = Math.hypot(x2 - x1, y2 - y1);
      const d23 = Math.hypot(x3 - x2, y3 - y2);
      const d13 = Math.hypot(x3 - x1, y3 - y1);
      kap0[i] = (2 * cross) / Math.max(1e-6, d12 * d23 * d13);
      seg[i] = d23;
    }
    const kappa = gaussianSmoothCyclic(kap0, 1.2);
    // --- speed profile with friction circle + engine/brake limits
    const mu = car.mu * aggression;
    const m = car.mass;
    const dfm = (car.downforce * car.mu) / m; // used in lateral limit
    const vmax = car.maxSpeed;
    const vLat = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const k = Math.abs(kappa[i]);
      const denom = k - dfm * aggression;
      let v = vmax;
      if (denom > 1e-6) v = Math.sqrt((mu * G) / denom);
      vLat[i] = Math.min(vmax, v);
    }
    const aLimit = (v: number, k: number) => {
      const gEff = G + (car.downforce * v * v) / m;
      const total = mu * gEff;
      const lat = v * v * Math.abs(k);
      return Math.sqrt(Math.max(0, total * total - lat * lat));
    };
    const v = Float64Array.from(vLat);
    for (let pass = 0; pass < 2; pass++) {
      for (let q = 0; q < 2 * n; q++) {
        const i = q % n;
        const j = (i + 1) % n;
        const vi = v[i];
        const drive = Math.min(car.engineForce, car.power / Math.max(vi, 2)) / m;
        const resist = (car.drag * vi * vi) / m + car.rollRes * G;
        const aAcc = Math.min(drive - resist, aLimit(vi, kappa[i]) * 0.95);
        const v2 = vi * vi + 2 * Math.max(0, aAcc) * seg[i];
        v[j] = Math.min(v[j], Math.sqrt(v2));
      }
      for (let q = 2 * n - 1; q >= 0; q--) {
        const j = q % n;
        const i = (j - 1 + n) % n;
        const vj = v[j];
        const brake = car.brakeForce / m + (car.drag * vj * vj) / m;
        const aDec = Math.min(brake, aLimit(vj, kappa[j]));
        const v2 = vj * vj + 2 * Math.max(0.5, aDec) * seg[i];
        v[i] = Math.min(v[i], Math.sqrt(v2));
      }
    }
    const v2arr = new Float64Array(n);
    const tcum = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      v[i] = Math.max(3, v[i]);
      v2arr[i] = v[i] * v[i];
    }
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      tcum[i + 1] = tcum[i] + seg[i] / (0.5 * (v[i] + v[j]));
    }
    const aBrake = 0.8 * Math.min(car.brakeForce / m, mu * G);
    return { off, px, py, kappa, vref: v, v2: v2arr, tcum, lapTime: tcum[n], aBrake };
  }
}

/* ------------------------------------------------------------------ */
/* Validation of user / AI supplied map JSON                          */
/* ------------------------------------------------------------------ */

export interface MapCheck {
  def: MapDef | null;
  errors: string[];
  warnings: string[];
}

export function parseMapJson(raw: any, fallbackName = 'Custom map'): MapCheck {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (!raw || typeof raw !== 'object') {
    return { def: null, errors: ['Map JSON must be an object.'], warnings };
  }
  const src = raw.map && typeof raw.map === 'object' ? raw.map : raw;
  let pts: [number, number][] = [];
  if (!Array.isArray(src.points)) errors.push('"points" must be an array of [x, y] pairs.');
  else {
    for (const p of src.points) {
      if (Array.isArray(p) && p.length >= 2 && isFinite(+p[0]) && isFinite(+p[1])) {
        pts.push([+p[0], +p[1]]);
      } else if (p && typeof p === 'object' && isFinite(+p.x) && isFinite(+p.y)) {
        pts.push([+p.x, +p.y]);
      } else {
        errors.push('Every point must be [x, y] numbers.');
        break;
      }
    }
  }
  // remove (near) duplicate neighbours
  const clean: [number, number][] = [];
  const keepIdx: number[] = [];
  pts.forEach((p, i) => {
    const last = clean[clean.length - 1];
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 1.5) {
      clean.push(p);
      keepIdx.push(i);
    }
  });
  if (
    clean.length > 2 &&
    Math.hypot(clean[0][0] - clean[clean.length - 1][0], clean[0][1] - clean[clean.length - 1][1]) <= 1.5
  ) {
    clean.pop();
    keepIdx.pop();
  }
  if (clean.length < pts.length) warnings.push('Removed duplicate / overlapping points.');
  pts = clean;
  if (pts.length < 4) errors.push('Need at least 4 distinct points.');
  if (pts.length > 600) errors.push('Too many points (max 600).');
  for (const p of pts) {
    if (Math.abs(p[0]) > 50000 || Math.abs(p[1]) > 50000) {
      errors.push('Coordinates must be within +/-50000 metres.');
      break;
    }
  }
  if (errors.length) return { def: null, errors, warnings };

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
  // normalise so the map starts near the origin
  const margin = 40;
  const ox = minX - margin;
  const oy = minY - margin;
  const shifted = pts.map(([x, y]) => [x - ox, y - oy] as [number, number]);
  const tw = clamp(Number(src.trackWidth ?? src.width ?? 12) || 12, 4, 40);
  let widths: number[] | undefined;
  if (Array.isArray(src.widths) && src.widths.length === (src.points?.length ?? -1)) {
    const all = (src.widths as any[]).map((w) => clamp(Number(w) || tw, 4, 40));
    widths = keepIdx.map((i) => all[i]);
  } else if (Array.isArray(src.widths)) {
    warnings.push('"widths" ignored: it must have one value per point.');
  }
  const def: MapDef = {
    id: typeof src.id === 'string' && src.id ? src.id : `map_${Date.now().toString(36)}${Math.floor(Math.random() * 1e4)}`,
    name: String(src.name || fallbackName).slice(0, 60),
    world: {
      width: Math.max(100, Math.ceil(maxX - minX + 2 * margin)),
      height: Math.max(100, Math.ceil(maxY - minY + 2 * margin)),
    },
    trackWidth: tw,
    points: shifted,
    widths,
    difficulty: clamp(Math.round(Number(src.difficulty) || 5), 1, 10),
    description: src.description ? String(src.description).slice(0, 200) : undefined,
  };
  const t = Track.build(def);
  errors.push(...t.errors);
  warnings.push(...t.warnings);
  if (t.length < 150) warnings.push('Track is very short (< 150 m).');
  if (t.length > 8000) warnings.push('Track is very long (> 8 km); training will be slow.');
  return { def: errors.length ? null : def, errors, warnings };
}

/** Uniformly scale a map (coordinates and widths). */
export function scaleMap(def: MapDef, k: number): MapDef {
  return {
    ...def,
    points: def.points.map(([x, y]) => [x * k, y * k] as [number, number]),
    widths: def.widths?.map((w) => w * k),
    trackWidth: def.trackWidth * k,
    world: { width: def.world.width * k, height: def.world.height * k },
  };
}

const trackCache = new Map<string, Track>();
export function getTrack(def: MapDef): Track {
  const key = def.id + '|' + def.points.length + '|' + def.trackWidth + '|' + (def.points[0]?.[0] ?? 0) + '|' + (def.points[1]?.[1] ?? 0);
  let t = trackCache.get(key);
  if (!t) {
    t = Track.build(def);
    trackCache.set(key, t);
    if (trackCache.size > 64) {
      const first = trackCache.keys().next().value;
      if (first !== undefined) trackCache.delete(first);
    }
  }
  return t;
}
