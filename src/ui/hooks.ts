import { useEffect, useRef, useState, useSyncExternalStore, type RefObject } from 'react';
import { engine } from '../store/engine';

export function useEngine() {
  useSyncExternalStore(engine.subscribe, engine.getVersion);
  return engine;
}

/** Keep a canvas sized to its container, with devicePixelRatio, and report its CSS size. */
export function useCanvasSize(ref: RefObject<HTMLElement | null>) {
  const [size, setSize] = useState({ w: 300, h: 200, dpr: 1 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      setSize({ w: Math.max(50, Math.floor(r.width)), h: Math.max(50, Math.floor(r.height)), dpr: Math.min(2.5, window.devicePixelRatio || 1) });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    window.addEventListener('orientationchange', update);
    document.addEventListener('fullscreenchange', update);
    return () => {
      ro.disconnect();
      window.removeEventListener('orientationchange', update);
      document.removeEventListener('fullscreenchange', update);
    };
  }, [ref]);
  return size;
}

export function useFullscreen(ref: RefObject<HTMLElement | null>) {
  const [on, setOn] = useState(false);
  useEffect(() => {
    const h = () => setOn(!!document.fullscreenElement);
    document.addEventListener('fullscreenchange', h);
    document.addEventListener('webkitfullscreenchange', h as any);
    return () => {
      document.removeEventListener('fullscreenchange', h);
      document.removeEventListener('webkitfullscreenchange', h as any);
    };
  }, []);
  const toggle = async () => {
    const el: any = ref.current ?? document.documentElement;
    const d: any = document;
    try {
      if (d.fullscreenElement || d.webkitFullscreenElement) {
        await (d.exitFullscreen?.() ?? d.webkitExitFullscreen?.());
      } else if (el.requestFullscreen) await el.requestFullscreen({ navigationUI: 'hide' });
      else if (el.webkitRequestFullscreen) el.webkitRequestFullscreen();
      else setOn((v) => !v); // iOS Safari: fall back to a CSS "immersive" mode
    } catch {
      setOn((v) => !v);
    }
  };
  const supported = typeof document !== 'undefined' && !!(document.documentElement.requestFullscreen || (document.documentElement as any).webkitRequestFullscreen);
  return { on, toggle, supported };
}

export function useRaf(cb: (dt: number, t: number) => void, active = true) {
  const ref = useRef(cb);
  ref.current = cb;
  useEffect(() => {
    if (!active) return;
    let id = 0;
    let last = performance.now();
    const loop = (t: number) => {
      const dt = Math.min(0.1, (t - last) / 1000);
      last = t;
      ref.current(dt, t);
      id = requestAnimationFrame(loop);
    };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [active]);
}

export function useLocalState<T>(key: string, init: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    try {
      const s = localStorage.getItem(key);
      return s ? (JSON.parse(s) as T) : init;
    } catch {
      return init;
    }
  });
  const set = (n: T) => {
    setV(n);
    try {
      localStorage.setItem(key, JSON.stringify(n));
    } catch {
      /* ignore */
    }
  };
  return [v, set];
}
