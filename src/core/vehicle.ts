import { clamp } from './util';
import type { CarParams } from './settings';
import type { Track } from './track';

const G = 9.81;
const TIRE_C = 1.4;

/**
 * Dynamic bicycle model with:
 *  - non-linear (Pacejka-style) tyre curves and a friction ellipse
 *    (braking/accelerating eats into cornering grip)
 *  - longitudinal load transfer, downforce, drag, rolling resistance
 *  - rear-wheel drive, engine power curve, brake bias, pedal lag
 *  - speed-sensitive steering servo with rate limit
 * plus rigid-body wall and car-to-car collisions (impulse based, with friction).
 */
export class CarState {
  x = 0;
  y = 0;
  th = 0; // heading
  u = 0; // longitudinal body velocity
  v = 0; // lateral body velocity (left +)
  r = 0; // yaw rate
  delta = 0; // steering angle
  thr = 0; // throttle pedal state
  brk = 0; // brake pedal state
  ax = 0; // filtered longitudinal accel (body)
  ay = 0; // lateral accel
  muScale = 1;
  // collision bookkeeping (reset each control step by the sim)
  contact = false;
  impact = 0; // max normal impact speed this step
  contactTime = 0;
  carContact = 0; // impulse magnitude from car-car contact this step
  damage = 0; // kJ
}

export function stepVehicle(c: CarState, p: CarParams, steerA: number, accA: number, dt: number) {
  const m = p.mass;
  // pedals (first order lag)
  const kp = 1 - Math.exp(-dt / 0.09);
  const thrT = accA > 0 ? accA : 0;
  const brkT = accA < 0 ? -accA : 0;
  c.thr += (thrT - c.thr) * kp;
  c.brk += (brkT - c.brk) * kp;

  // steering servo, usable lock shrinks with speed
  const lock = p.maxSteer / (1 + (c.u / p.steerLimiter) * (c.u / p.steerLimiter));
  const target = clamp(steerA, -1, 1) * lock;
  const maxd = p.steerRate * dt;
  c.delta += clamp(target - c.delta, -maxd, maxd);
  if (c.delta > p.maxSteer) c.delta = p.maxSteer;
  else if (c.delta < -p.maxSteer) c.delta = -p.maxSteer;

  const L = p.a + p.b;
  const u = c.u;
  const v = c.v;
  const r = c.r;
  const us = Math.max(Math.abs(u), 3.0);
  const down = p.downforce * u * u;
  const dFz = (m * c.ax * 0.5) / L;
  const Fzf = Math.max(300, (m * G * p.b) / L - dFz + down * 0.45);
  const Fzr = Math.max(300, (m * G * p.a) / L + dFz + down * 0.55);
  const mu = p.mu * c.muScale;

  // longitudinal forces
  const powerF = Math.min(p.engineForce, p.power / Math.max(u, 2));
  const drive = c.thr * powerF;
  const brake = u > 0.05 ? c.brk * p.brakeForce : 0;
  const fxfMax = mu * Fzf;
  const fxrMax = mu * Fzr;
  // ABS / brake-force distribution: never let the rear axle spend all of its grip
  // on braking, otherwise it has nothing left to hold the car straight.
  const Fxf = clamp(-brake * p.brakeBias, -fxfMax * 0.97, fxfMax);
  const rearBrake = Math.min(brake * (1 - p.brakeBias), fxrMax * 0.5);
  const Fxr = clamp(drive - rearBrake, -fxrMax, fxrMax);

  // lateral tyre forces with friction ellipse
  const alphaF = Math.atan2(v + p.a * r, us) - c.delta;
  const alphaR = Math.atan2(v - p.b * r, us);
  const ellF = Math.sqrt(Math.max(1e-3, 1 - (Fxf / fxfMax) * (Fxf / fxfMax)));
  const ellR = Math.sqrt(Math.max(1e-3, 1 - (Fxr / fxrMax) * (Fxr / fxrMax)));
  const Fyf = -mu * Fzf * ellF * Math.sin(TIRE_C * Math.atan(p.tireStiff * alphaF));
  const Fyr = -mu * Fzr * ellR * Math.sin(TIRE_C * Math.atan(p.tireStiff * alphaR));

  const cd = Math.cos(c.delta);
  const sd = Math.sin(c.delta);
  const FxB = Fxf * cd - Fyf * sd + Fxr;
  let FyB = Fxf * sd + Fyf * cd + Fyr;
  let Mz = p.a * (Fxf * sd + Fyf * cd) - p.b * Fyr;

  const resist = p.drag * u * Math.abs(u) + p.rollRes * m * G * Math.tanh(u * 2);
  // artificial damping at crawling speed (keeps the explicit integrator stable)
  const low = clamp(1 - Math.abs(u) / 3.5, 0, 1);
  FyB += -m * 7 * v * low;
  Mz += -p.inertia * 6 * r * low;

  const axB = (FxB - resist) / m;
  const du = axB + v * r;
  const dv = FyB / m - u * r;
  const dr = Mz / p.inertia;

  const prevU = c.u;
  c.u += du * dt;
  c.v += dv * dt;
  c.r += dr * dt;
  if (brake > 0 && prevU > 0 && c.u < 0) c.u = 0; // brakes do not reverse the car
  if (c.u > p.maxSpeed) c.u = p.maxSpeed;
  c.ax += (axB - c.ax) * 0.25;
  c.ay += (FyB / m - c.ay) * 0.25;

  const cth = Math.cos(c.th);
  const sth = Math.sin(c.th);
  c.x += (c.u * cth - c.v * sth) * dt;
  c.y += (c.u * sth + c.v * cth) * dt;
  c.th += c.r * dt;
}

/* ------------------------------------------------------------------ */
/* Collisions: the body is 4 circles along its length                 */
/* ------------------------------------------------------------------ */

export const CIRCLES = 4;

export function circleLayout(p: CarParams): { r: number; offs: number[] } {
  const r = (p.width / 2) * 1.03;
  const half = p.length / 2 - r;
  const offs: number[] = [];
  for (let i = 0; i < CIRCLES; i++) offs.push(-half + (2 * half * i) / (CIRCLES - 1));
  return { r, offs };
}

const E_WALL = 0.12;
const MU_WALL = 0.25;

/** Resolve wall collisions for one car. Returns true if any contact happened. */
export function collideWalls(c: CarState, p: CarParams, lay: { r: number; offs: number[] }, track: Track): boolean {
  let any = false;
  const m = p.mass;
  const I = p.inertia;
  for (let pass = 0; pass < 2; pass++) {
    const cth = Math.cos(c.th);
    const sth = Math.sin(c.th);
    let vx = c.u * cth - c.v * sth;
    let vy = c.u * sth + c.v * cth;
    let w = c.r;
    let corrX = 0;
    let corrY = 0;
    let corrMag = 0;
    let changed = false;
    for (let k = 0; k < CIRCLES; k++) {
      const ox = lay.offs[k] * cth;
      const oy = lay.offs[k] * sth;
      const n = track.collideCircle(c.x + ox, c.y + oy, lay.r);
      for (let h = 0; h < n; h++) {
        const nx = track.hitNx[h];
        const ny = track.hitNy[h];
        const rrx = track.hitPx[h] - c.x;
        const rry = track.hitPy[h] - c.y;
        const vrx = vx - w * rry;
        const vry = vy + w * rrx;
        const vn = vrx * nx + vry * ny;
        any = true;
        const pen = track.hitPen[h];
        if (pen > corrMag) {
          corrMag = pen;
          corrX = nx;
          corrY = ny;
        }
        if (vn < 0) {
          const rxn = rrx * ny - rry * nx;
          const denom = 1 / m + (rxn * rxn) / I;
          const j = (-(1 + E_WALL) * vn) / denom;
          vx += (j * nx) / m;
          vy += (j * ny) / m;
          w += (rrx * (j * ny) - rry * (j * nx)) / I;
          // friction
          const tx = -ny;
          const ty = nx;
          const vt = vrx * tx + vry * ty;
          const rxt = rrx * ty - rry * tx;
          const denomT = 1 / m + (rxt * rxt) / I;
          let jt = -vt / denomT;
          const lim = MU_WALL * j;
          jt = clamp(jt, -lim, lim);
          vx += (jt * tx) / m;
          vy += (jt * ty) / m;
          w += (rrx * (jt * ty) - rry * (jt * tx)) / I;
          const impact = -vn;
          if (impact > c.impact) c.impact = impact;
          c.damage += (0.5 * m * impact * impact) / 1000;
          changed = true;
        }
      }
    }
    if (corrMag > 0) {
      c.x += corrX * corrMag * 1.02;
      c.y += corrY * corrMag * 1.02;
    }
    if (changed) {
      c.u = vx * cth + vy * sth;
      c.v = -vx * sth + vy * cth;
      c.r = w;
    }
    if (!corrMag) break;
  }
  if (any) c.contact = true;
  return any;
}

/** Collide two cars (both resolved with impulses). */
export function collideCars(
  a: CarState,
  pa: CarParams,
  la: { r: number; offs: number[] },
  b: CarState,
  pb: CarParams,
  lb: { r: number; offs: number[] },
): boolean {
  const dx0 = a.x - b.x;
  const dy0 = a.y - b.y;
  const reach = pa.length / 2 + pb.length / 2 + 0.5;
  if (dx0 * dx0 + dy0 * dy0 > reach * reach) return false;
  const ca = Math.cos(a.th);
  const sa = Math.sin(a.th);
  const cb = Math.cos(b.th);
  const sb = Math.sin(b.th);
  let hit = false;
  for (let i = 0; i < CIRCLES; i++) {
    const ax = a.x + la.offs[i] * ca;
    const ay = a.y + la.offs[i] * sa;
    for (let j = 0; j < CIRCLES; j++) {
      const bx = b.x + lb.offs[j] * cb;
      const by = b.y + lb.offs[j] * sb;
      const dx = ax - bx;
      const dy = ay - by;
      const rs = la.r + lb.r;
      const d2 = dx * dx + dy * dy;
      if (d2 >= rs * rs) continue;
      const d = Math.sqrt(d2) || 1e-6;
      const nx = dx / d; // from b to a
      const ny = dy / d;
      const pen = rs - d;
      const px = bx + nx * lb.r;
      const py = by + ny * lb.r;
      const rax = px - a.x;
      const ray = py - a.y;
      const rbx = px - b.x;
      const rby = py - b.y;
      const avx = a.u * ca - a.v * sa - a.r * ray;
      const avy = a.u * sa + a.v * ca + a.r * rax;
      const bvx = b.u * cb - b.v * sb - b.r * rby;
      const bvy = b.u * sb + b.v * cb + b.r * rbx;
      const vn = (avx - bvx) * nx + (avy - bvy) * ny;
      // positional correction (split)
      const ma = pa.mass;
      const mb = pb.mass;
      const wa = mb / (ma + mb);
      const wb = ma / (ma + mb);
      a.x += nx * pen * 0.5 * wa * 2;
      a.y += ny * pen * 0.5 * wa * 2;
      b.x -= nx * pen * 0.5 * wb * 2;
      b.y -= ny * pen * 0.5 * wb * 2;
      hit = true;
      if (vn >= 0) continue;
      const raxn = rax * ny - ray * nx;
      const rbxn = rbx * ny - rby * nx;
      const denom = 1 / ma + 1 / mb + (raxn * raxn) / pa.inertia + (rbxn * rbxn) / pb.inertia;
      const jn = (-(1 + 0.2) * vn) / denom;
      const applyTo = (s: CarState, par: CarParams, sign: number, rx: number, ry: number, cth: number, sth: number) => {
        let vx = s.u * cth - s.v * sth;
        let vy = s.u * sth + s.v * cth;
        vx += (sign * jn * nx) / par.mass;
        vy += (sign * jn * ny) / par.mass;
        s.r += (sign * (rx * (jn * ny) - ry * (jn * nx))) / par.inertia;
        s.u = vx * cth + vy * sth;
        s.v = -vx * sth + vy * cth;
      };
      applyTo(a, pa, 1, rax, ray, ca, sa);
      applyTo(b, pb, -1, rbx, rby, cb, sb);
      a.carContact += jn / 1000;
      b.carContact += jn / 1000;
      const e = Math.abs(vn);
      a.damage += (0.5 * ma * e * e * 0.25) / 1000;
      b.damage += (0.5 * mb * e * e * 0.25) / 1000;
    }
  }
  return hit;
}
