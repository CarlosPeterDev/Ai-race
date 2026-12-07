import { forwardRef, useEffect, useImperativeHandle, useRef, useState, type ReactNode } from 'react';
import type { Track } from '../core/track';
import { beginFrame, fitCamera, screenToWorld, type Camera } from './render';
import { useCanvasSize, useFullscreen, useRaf } from './hooks';

export type CamMode = 'follow' | 'fit' | 'free';

export interface StageApi {
  cam: () => Camera;
  setCam: (c: Partial<Camera>) => void;
  fit: () => void;
  size: () => { w: number; h: number };
}

export interface PointerHooks {
  down?: (wx: number, wy: number, e: PointerEvent, cam: Camera) => boolean; // return true to capture (no panning)
  move?: (wx: number, wy: number, e: PointerEvent, cam: Camera) => void;
  up?: (wx: number, wy: number, e: PointerEvent, cam: Camera) => void;
}

export interface StageProps {
  bounds: { minX: number; minY: number; maxX: number; maxY: number } | null;
  mode: CamMode;
  onModeChange?: (m: CamMode) => void;
  follow?: () => { x: number; y: number; th: number; speed: number } | null;
  draw: (ctx: CanvasRenderingContext2D, cam: Camera, w: number, h: number, dt: number) => void;
  pointer?: PointerHooks;
  height?: number | string;
  children?: ReactNode; // overlay HUD
  showControls?: boolean;
  className?: string;
  tick?: (dt: number) => void; // called every frame before drawing
  grid?: boolean;
}

export const Stage = forwardRef<StageApi, StageProps>(function Stage(props, apiRef) {
  const wrap = useRef<HTMLDivElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const { w, h, dpr } = useCanvasSize(wrap);
  const cam = useRef<Camera>({ x: 0, y: 0, zoom: 1 });
  const user = useRef(1); // user zoom multiplier in follow mode
  const ptrs = useRef(new Map<number, { x: number; y: number }>());
  const gesture = useRef<{ d: number; cx: number; cy: number } | null>(null);
  const captured = useRef(false);
  const fs = useFullscreen(wrap);
  const [, force] = useState(0);
  const bnd = useRef(props.bounds);
  bnd.current = props.bounds;
  const sizeRef = useRef({ w, h });
  sizeRef.current = { w, h };
  const fitKey = useRef('');

  const doFit = () => {
    const b = bnd.current;
    if (!b) return;
    cam.current = fitCamera(b, sizeRef.current.w, sizeRef.current.h);
  };

  useImperativeHandle(apiRef, () => ({
    cam: () => cam.current,
    setCam: (c) => {
      cam.current = { ...cam.current, ...c };
    },
    fit: doFit,
    size: () => sizeRef.current,
  }));

  // refit when the map or the viewport changes in fit mode
  useEffect(() => {
    const b = props.bounds;
    const key = b ? `${b.minX | 0},${b.minY | 0},${b.maxX | 0},${b.maxY | 0}|${w}x${h}` : '';
    if (key !== fitKey.current && (props.mode === 'fit' || !fitKey.current.startsWith(key.split('|')[0]))) {
      doFit();
    }
    fitKey.current = key;
  });

  useRaf((dt) => {
    const c = cv.current;
    if (!c) return;
    const { w: W, h: H } = sizeRef.current;
    if (c.width !== Math.floor(W * dpr) || c.height !== Math.floor(H * dpr)) {
      c.width = Math.floor(W * dpr);
      c.height = Math.floor(H * dpr);
    }
    props.tick?.(dt);
    const cm = cam.current;
    if (props.mode === 'fit') {
      const b = bnd.current;
      if (b) {
        const t = fitCamera(b, W, H);
        cm.x += (t.x - cm.x) * Math.min(1, dt * 8);
        cm.y += (t.y - cm.y) * Math.min(1, dt * 8);
        cm.zoom += (t.zoom - cm.zoom) * Math.min(1, dt * 8);
      }
    } else if (props.mode === 'follow') {
      const f = props.follow?.();
      if (f) {
        // zoom out a little at speed so you can see what is coming
        const base = Math.min(W, H) / (95 + f.speed * 1.4);
        const target = base * user.current;
        cm.zoom += (target - cm.zoom) * Math.min(1, dt * 3);
        const look = Math.min(18, f.speed * 0.35) / 1;
        const tx = f.x + Math.cos(f.th) * look;
        const ty = f.y + Math.sin(f.th) * look;
        const k = Math.min(1, dt * 7);
        cm.x += (tx - cm.x) * k;
        cm.y += (ty - cm.y) * k;
      }
    }
    const ctx = c.getContext('2d')!;
    beginFrame(ctx, W, H, dpr, cm);
    props.draw(ctx, cm, W, H, dt);
  });

  const pos = (e: React.PointerEvent | PointerEvent) => {
    const r = wrap.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  const setMode = (m: CamMode) => props.onModeChange?.(m);

  const onDown = (e: React.PointerEvent) => {
    (e.target as Element).setPointerCapture?.(e.pointerId);
    const p = pos(e);
    ptrs.current.set(e.pointerId, p);
    if (ptrs.current.size === 1) {
      const [wx, wy] = screenToWorld(cam.current, sizeRef.current.w, sizeRef.current.h, p.x, p.y);
      captured.current = !!props.pointer?.down?.(wx, wy, e.nativeEvent, cam.current);
    } else {
      captured.current = false;
    }
    if (ptrs.current.size === 2) {
      const [a, b] = [...ptrs.current.values()];
      gesture.current = { d: Math.hypot(a.x - b.x, a.y - b.y), cx: (a.x + b.x) / 2, cy: (a.y + b.y) / 2 };
    }
  };

  const onMove = (e: React.PointerEvent) => {
    const prev = ptrs.current.get(e.pointerId);
    const p = pos(e);
    const { w: W, h: H } = sizeRef.current;
    if (!prev) {
      const [wx, wy] = screenToWorld(cam.current, W, H, p.x, p.y);
      props.pointer?.move?.(wx, wy, e.nativeEvent, cam.current);
      return;
    }
    ptrs.current.set(e.pointerId, p);
    if (ptrs.current.size === 2) {
      const [a, b] = [...ptrs.current.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const cx = (a.x + b.x) / 2;
      const cy = (a.y + b.y) / 2;
      const g = gesture.current;
      if (g && g.d > 5) {
        if (props.mode !== 'free') setMode('free');
        const k = d / g.d;
        zoomAt(cx, cy, k);
        cam.current.x -= (cx - g.cx) / cam.current.zoom;
        cam.current.y -= (cy - g.cy) / cam.current.zoom;
      }
      gesture.current = { d, cx, cy };
      return;
    }
    const [wx, wy] = screenToWorld(cam.current, W, H, p.x, p.y);
    if (captured.current) {
      props.pointer?.move?.(wx, wy, e.nativeEvent, cam.current);
      return;
    }
    // pan
    const dx = p.x - prev.x;
    const dy = p.y - prev.y;
    if (Math.abs(dx) + Math.abs(dy) > 0) {
      if (props.mode !== 'free') setMode('free');
      cam.current.x -= dx / cam.current.zoom;
      cam.current.y -= dy / cam.current.zoom;
    }
  };

  const onUp = (e: React.PointerEvent) => {
    const p = pos(e);
    const [wx, wy] = screenToWorld(cam.current, sizeRef.current.w, sizeRef.current.h, p.x, p.y);
    if (ptrs.current.size === 1 && captured.current) props.pointer?.up?.(wx, wy, e.nativeEvent, cam.current);
    ptrs.current.delete(e.pointerId);
    if (ptrs.current.size < 2) gesture.current = null;
    if (ptrs.current.size === 0) captured.current = false;
  };

  const zoomAt = (sx: number, sy: number, k: number) => {
    const { w: W, h: H } = sizeRef.current;
    const before = screenToWorld(cam.current, W, H, sx, sy);
    cam.current.zoom = Math.max(0.03, Math.min(40, cam.current.zoom * k));
    const after = screenToWorld(cam.current, W, H, sx, sy);
    cam.current.x += before[0] - after[0];
    cam.current.y += before[1] - after[1];
  };

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const k = Math.exp(-e.deltaY * 0.0015);
      if (props.mode === 'follow') {
        user.current = Math.max(0.3, Math.min(5, user.current * k));
      } else {
        if (props.mode !== 'free') setMode('free');
        zoomAt(e.clientX - r.left, e.clientY - r.top, k);
      }
      force((n) => n + 1);
    };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  });

  const btnZoom = (k: number) => {
    if (props.mode === 'follow') user.current = Math.max(0.3, Math.min(5, user.current * k));
    else {
      if (props.mode !== 'free') setMode('free');
      zoomAt(sizeRef.current.w / 2, sizeRef.current.h / 2, k);
    }
  };

  return (
    <div
      ref={wrap}
      className={`stage ${props.className ?? ''}`}
      style={{ height: fs.on ? '100vh' : (props.height ?? 420) }}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onUp}
      onContextMenu={(e) => e.preventDefault()}
    >
      <canvas ref={cv} />
      {props.children}
      {props.showControls !== false && (
        <div className="hud br" onPointerDown={(e) => e.stopPropagation()}>
          <div className="seg">
            <button onClick={() => btnZoom(1 / 1.3)} aria-label="Zoom out">
              −
            </button>
            <button onClick={() => btnZoom(1.3)} aria-label="Zoom in">
              +
            </button>
          </div>
          <button className="btn sm" onClick={fs.toggle} title="Full screen">
            {fs.on ? '⤡' : '⤢'}
          </button>
        </div>
      )}
    </div>
  );
});

export function CamModeSwitch({ mode, onChange, hasFollow = true }: { mode: CamMode; onChange: (m: CamMode) => void; hasFollow?: boolean }) {
  return (
    <div className="seg" role="group" aria-label="Camera">
      {hasFollow && (
        <button className={mode === 'follow' ? 'on' : ''} onClick={() => onChange('follow')} title="Camera follows the car">
          🎥 Follow
        </button>
      )}
      <button className={mode === 'fit' ? 'on' : ''} onClick={() => onChange('fit')} title="Zoom out to the whole map">
        🗺 Whole map
      </button>
      <button className={mode === 'free' ? 'on' : ''} onClick={() => onChange('free')} title="Drag to scroll, pinch or wheel to zoom">
        ✋ Scroll
      </button>
    </div>
  );
}
