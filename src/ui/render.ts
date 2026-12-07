import type { Track, Reference } from '../core/track';

export interface Camera {
  x: number;
  y: number;
  zoom: number; // pixels per metre (CSS px)
}

export const CAR_COLORS = ['#33e0a1', '#ff6b6b', '#4dabf7', '#ffd43b', '#da77f2', '#ff922b', '#63e6be', '#f783ac'];

export function fitCamera(t: { minX: number; minY: number; maxX: number; maxY: number }, w: number, h: number, pad = 28): Camera {
  const bw = Math.max(1, t.maxX - t.minX);
  const bh = Math.max(1, t.maxY - t.minY);
  const zoom = Math.max(0.02, Math.min((w - 2 * pad) / bw, (h - 2 * pad) / bh));
  return { x: (t.minX + t.maxX) / 2, y: (t.minY + t.maxY) / 2, zoom };
}

const pathCache = new WeakMap<Track, { road: Path2D; left: Path2D; right: Path2D; centre: Path2D }>();

function paths(t: Track) {
  let p = pathCache.get(t);
  if (p) return p;
  const loop = (xs: Float64Array, ys: Float64Array) => {
    const q = new Path2D();
    q.moveTo(xs[0], ys[0]);
    for (let i = 1; i < t.n; i++) q.lineTo(xs[i], ys[i]);
    q.closePath();
    return q;
  };
  const left = loop(t.lx, t.ly);
  const right = loop(t.rx, t.ry);
  const centre = loop(t.cx, t.cy);
  const road = new Path2D();
  road.addPath(left);
  road.addPath(right);
  p = { road, left, right, centre };
  pathCache.set(t, p);
  return p;
}

export function beginFrame(ctx: CanvasRenderingContext2D, w: number, h: number, dpr: number, cam: Camera, bg = '#0a0e15') {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w * dpr, h * dpr);
  const k = cam.zoom * dpr;
  ctx.setTransform(k, 0, 0, k, (w / 2 - cam.x * cam.zoom) * dpr, (h / 2 - cam.y * cam.zoom) * dpr);
}

export interface TrackStyle {
  showCentre?: boolean;
  line?: Reference | null;
  grid?: boolean;
  accent?: string;
}

export function drawTrack(ctx: CanvasRenderingContext2D, t: Track, cam: Camera, w: number, h: number, st: TrackStyle = {}) {
  const p = paths(t);
  const px = 1 / cam.zoom; // one screen pixel in metres
  if (st.grid) {
    const step = cam.zoom > 1.2 ? 10 : cam.zoom > 0.35 ? 50 : 200;
    const x0 = cam.x - w / 2 / cam.zoom;
    const x1 = cam.x + w / 2 / cam.zoom;
    const y0 = cam.y - h / 2 / cam.zoom;
    const y1 = cam.y + h / 2 / cam.zoom;
    ctx.strokeStyle = 'rgba(120,150,200,0.07)';
    ctx.lineWidth = px;
    ctx.beginPath();
    for (let x = Math.floor(x0 / step) * step; x <= x1; x += step) {
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y1);
    }
    for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) {
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
    }
    ctx.stroke();
  }
  // asphalt
  ctx.fillStyle = '#232b3a';
  ctx.fill(p.road, 'evenodd');
  // run-off shadow
  ctx.lineJoin = 'round';
  ctx.strokeStyle = 'rgba(0,0,0,0.35)';
  ctx.lineWidth = Math.max(px * 6, 1.4);
  ctx.stroke(p.left);
  ctx.stroke(p.right);
  // kerb stripes
  const kw = Math.max(px * 2.2, 0.55);
  ctx.lineWidth = kw;
  ctx.strokeStyle = '#ff4d6d';
  ctx.stroke(p.left);
  ctx.stroke(p.right);
  ctx.strokeStyle = '#ffffff';
  ctx.setLineDash([Math.max(2.2, px * 7), Math.max(2.2, px * 7)]);
  ctx.stroke(p.left);
  ctx.stroke(p.right);
  ctx.setLineDash([]);
  if (st.showCentre !== false) {
    ctx.strokeStyle = 'rgba(255,255,255,0.18)';
    ctx.lineWidth = Math.max(px * 1.2, 0.25);
    ctx.setLineDash([Math.max(3, px * 9), Math.max(5, px * 12)]);
    ctx.stroke(p.centre);
    ctx.setLineDash([]);
  }
  if (st.line) {
    const r = st.line;
    ctx.strokeStyle = st.accent ?? 'rgba(51,224,161,0.7)';
    ctx.lineWidth = Math.max(px * 1.6, 0.35);
    ctx.beginPath();
    ctx.moveTo(r.px[0], r.py[0]);
    for (let i = 1; i < t.n; i++) ctx.lineTo(r.px[i], r.py[i]);
    ctx.closePath();
    ctx.stroke();
  }
  // start / finish line (checkerboard across the road)
  const nx = t.nx[0];
  const ny = t.ny[0];
  const tx = t.tx[0];
  const ty = t.ty[0];
  const hw = t.hw[0];
  const cells = Math.max(4, Math.round(hw));
  const cw = (2 * hw) / cells;
  const depth = Math.min(1.6, cw);
  for (let c = 0; c < cells; c++) {
    for (let r = 0; r < 2; r++) {
      ctx.fillStyle = (c + r) % 2 === 0 ? '#ffffff' : '#10151f';
      const a = -hw + c * cw;
      const ox = t.cx[0] + nx * a + tx * (r * depth - depth);
      const oy = t.cy[0] + ny * a + ty * (r * depth - depth);
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ox + nx * cw, oy + ny * cw);
      ctx.lineTo(ox + nx * cw + tx * depth, oy + ny * cw + ty * depth);
      ctx.lineTo(ox + tx * depth, oy + ty * depth);
      ctx.closePath();
      ctx.fill();
    }
  }
}

export interface CarDraw {
  x: number;
  y: number;
  th: number;
  length: number;
  width: number;
  color: string;
  label?: string;
  dim?: boolean;
  rays?: { ang: number[]; dist: number[] } | null;
  steer?: number;
}

export function drawCar(ctx: CanvasRenderingContext2D, c: CarDraw, cam: Camera) {
  const px = 1 / cam.zoom;
  ctx.save();
  ctx.translate(c.x, c.y);
  ctx.rotate(c.th);
  ctx.globalAlpha = c.dim ? 0.45 : 1;
  const L = c.length;
  const W = c.width;
  // shadow
  ctx.fillStyle = 'rgba(0,0,0,0.35)';
  roundRect(ctx, -L / 2 + 0.25, -W / 2 + 0.25, L, W, W * 0.28);
  ctx.fill();
  // body
  ctx.fillStyle = c.color;
  roundRect(ctx, -L / 2, -W / 2, L, W, W * 0.28);
  ctx.fill();
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  roundRect(ctx, -L * 0.1, -W * 0.36, L * 0.3, W * 0.72, W * 0.12);
  ctx.fill();
  ctx.fillStyle = 'rgba(255,255,255,0.85)';
  ctx.fillRect(L * 0.38, -W * 0.38, L * 0.06, W * 0.2);
  ctx.fillRect(L * 0.38, W * 0.18, L * 0.06, W * 0.2);
  ctx.fillStyle = 'rgba(255,60,60,0.9)';
  ctx.fillRect(-L / 2, -W * 0.4, L * 0.04, W * 0.2);
  ctx.fillRect(-L / 2, W * 0.2, L * 0.04, W * 0.2);
  ctx.restore();
  if (c.rays) {
    ctx.save();
    ctx.lineWidth = Math.max(px * 1, 0.12);
    for (let i = 0; i < c.rays.ang.length; i++) {
      const a = c.th + c.rays.ang[i];
      const d = c.rays.dist[i];
      const hit = d < 1e8;
      ctx.strokeStyle = hit ? 'rgba(255,214,59,0.5)' : 'rgba(77,171,247,0.25)';
      ctx.beginPath();
      ctx.moveTo(c.x, c.y);
      ctx.lineTo(c.x + Math.cos(a) * d, c.y + Math.sin(a) * d);
      ctx.stroke();
      if (hit) {
        ctx.fillStyle = 'rgba(255,214,59,0.9)';
        ctx.beginPath();
        ctx.arc(c.x + Math.cos(a) * d, c.y + Math.sin(a) * d, Math.max(px * 2, 0.5), 0, 6.283);
        ctx.fill();
      }
    }
    ctx.restore();
  }
}

export function drawLabel(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string, cam: Camera) {
  const s = 1 / cam.zoom;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(s, s);
  ctx.font = '600 11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  const w = ctx.measureText(text).width + 8;
  ctx.fillStyle = 'rgba(8,12,20,0.78)';
  ctx.fillRect(-w / 2, -26, w, 16);
  ctx.fillStyle = color;
  ctx.fillText(text, 0, -14);
  ctx.restore();
}

export function drawPolyline(ctx: CanvasRenderingContext2D, pts: [number, number][], cam: Camera, color: string, closed: boolean, width = 2) {
  if (!pts.length) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width / cam.zoom;
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  if (closed) ctx.closePath();
  ctx.stroke();
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

/** Static thumbnail of a track. */
export function drawThumb(canvas: HTMLCanvasElement, t: Track, line?: Reference | null) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = canvas.clientWidth || 160;
  const h = canvas.clientHeight || 110;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d')!;
  const cam = fitCamera(t, w, h, 10);
  beginFrame(ctx, w, h, dpr, cam, '#0d121b');
  drawTrack(ctx, t, cam, w, h, { showCentre: false, line: line ?? null });
}

export function screenToWorld(cam: Camera, w: number, h: number, sx: number, sy: number): [number, number] {
  return [cam.x + (sx - w / 2) / cam.zoom, cam.y + (sy - h / 2) / cam.zoom];
}
