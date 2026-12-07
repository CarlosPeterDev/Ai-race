import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useCanvasSize } from './hooks';

export function Card({ title, right, children, className = '', tone }: { title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string; tone?: 'warn' | 'good' | 'bad' }) {
  return (
    <section className={`card ${tone ? 'tone-' + tone : ''} ${className}`}>
      {(title || right) && (
        <header className="card-h">
          <h3>{title}</h3>
          <div className="card-r">{right}</div>
        </header>
      )}
      {children}
    </section>
  );
}

export function Btn({
  children,
  onClick,
  kind = 'default',
  disabled,
  small,
  title,
  type = 'button',
}: {
  children: ReactNode;
  onClick?: () => void;
  kind?: 'default' | 'primary' | 'danger' | 'ghost' | 'good';
  disabled?: boolean;
  small?: boolean;
  title?: string;
  type?: 'button' | 'submit';
}) {
  return (
    <button type={type} className={`btn ${kind} ${small ? 'sm' : ''}`} onClick={onClick} disabled={disabled} title={title}>
      {children}
    </button>
  );
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'good' | 'bad' | 'warn' }) {
  return (
    <div className={`stat ${tone ?? ''}`}>
      <div className="stat-l">{label}</div>
      <div className="stat-v">{value}</div>
      {sub !== undefined && <div className="stat-s">{sub}</div>}
    </div>
  );
}

export function Chip({ children, on, onClick, tone }: { children: ReactNode; on?: boolean; onClick?: () => void; tone?: string }) {
  return (
    <button type="button" className={`chip ${on ? 'on' : ''} ${tone ?? ''}`} onClick={onClick}>
      {children}
    </button>
  );
}

export function Bar({ value, max = 1, color = 'var(--accent)', label }: { value: number; max?: number; color?: string; label?: string }) {
  const p = Math.max(0, Math.min(1, value / max));
  return (
    <div className="bar" title={label}>
      <div style={{ width: `${p * 100}%`, background: color }} />
    </div>
  );
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  }, [onClose]);
  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <header>
          <h3>{title}</h3>
          <button className="btn ghost sm" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </header>
        <div className="modal-b">{children}</div>
      </div>
    </div>
  );
}

let toastSet: ((t: { id: number; kind: string; text: string }[]) => void) | null = null;
let toasts: { id: number; kind: string; text: string }[] = [];
export function toast(text: string, kind: 'info' | 'good' | 'warn' | 'bad' = 'info') {
  const id = Date.now() + Math.random();
  toasts = [...toasts, { id, kind, text }].slice(-4);
  toastSet?.(toasts);
  setTimeout(() => {
    toasts = toasts.filter((t) => t.id !== id);
    toastSet?.(toasts);
  }, 4200);
}
export function Toasts() {
  const [list, setList] = useState<typeof toasts>([]);
  useEffect(() => {
    toastSet = setList;
    return () => {
      toastSet = null;
    };
  }, []);
  return (
    <div className="toasts" aria-live="polite">
      {list.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`}>
          {t.text}
        </div>
      ))}
    </div>
  );
}

/* ---------------- charts ---------------- */

export interface Series {
  name: string;
  color: string;
  data: (number | null)[];
  fmt?: (v: number) => string;
}

export function LineChart({
  series,
  xs,
  height = 150,
  yMin,
  yMax,
  title,
  xLabel,
  smooth = 0,
  fmtX,
}: {
  series: Series[];
  xs: number[];
  height?: number;
  yMin?: number;
  yMax?: number;
  title?: string;
  xLabel?: string;
  smooth?: number;
  fmtX?: (v: number) => string;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const { w, dpr } = useCanvasSize(wrap);
  const [hover, setHover] = useState<number | null>(null);
  const h = height;

  const prepared = series.map((s) => {
    if (!smooth) return s.data;
    let acc: number | null = null;
    return s.data.map((v) => {
      if (v === null || !isFinite(v)) return null;
      acc = acc === null ? v : acc * smooth + v * (1 - smooth);
      return acc;
    });
  });

  useEffect(() => {
    const c = cv.current;
    if (!c) return;
    c.width = w * dpr;
    c.height = h * dpr;
    const ctx = c.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const padL = 42;
    const padR = 8;
    const padT = 8;
    const padB = 20;
    const n = xs.length;
    let lo = Infinity;
    let hi = -Infinity;
    for (const d of prepared)
      for (const v of d)
        if (v !== null && isFinite(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
    if (!isFinite(lo)) {
      lo = 0;
      hi = 1;
    }
    if (yMin !== undefined) lo = yMin;
    if (yMax !== undefined) hi = yMax;
    if (hi - lo < 1e-9) {
      hi = lo + 1;
    }
    const pad = (hi - lo) * 0.06;
    if (yMin === undefined) lo -= pad;
    if (yMax === undefined) hi += pad;
    const X = (i: number) => padL + (n <= 1 ? 0 : (i / (n - 1)) * (w - padL - padR));
    const Y = (v: number) => padT + (1 - (v - lo) / (hi - lo)) * (h - padT - padB);
    ctx.font = '10px system-ui, sans-serif';
    ctx.fillStyle = 'rgba(160,175,200,0.9)';
    ctx.strokeStyle = 'rgba(120,140,180,0.15)';
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    for (let g = 0; g <= 4; g++) {
      const v = lo + ((hi - lo) * g) / 4;
      const y = Y(v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(axisFmt(v), padL - 5, y + 3);
    }
    ctx.textAlign = 'center';
    if (n > 1) {
      for (const f of [0, 0.5, 1]) {
        const i = Math.round(f * (n - 1));
        ctx.fillText(fmtX ? fmtX(xs[i]) : String(Math.round(xs[i])), X(i), h - 6);
      }
    }
    prepared.forEach((d, si) => {
      ctx.strokeStyle = series[si].color;
      ctx.lineWidth = 1.8;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      let pen = false;
      d.forEach((v, i) => {
        if (v === null || !isFinite(v)) {
          pen = false;
          return;
        }
        if (!pen) {
          ctx.moveTo(X(i), Y(v));
          pen = true;
        } else ctx.lineTo(X(i), Y(v));
      });
      ctx.stroke();
    });
    if (hover !== null && n > 0) {
      const i = Math.max(0, Math.min(n - 1, hover));
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.beginPath();
      ctx.moveTo(X(i), padT);
      ctx.lineTo(X(i), h - padB);
      ctx.stroke();
      prepared.forEach((d, si) => {
        const v = d[i];
        if (v === null || v === undefined || !isFinite(v)) return;
        ctx.fillStyle = series[si].color;
        ctx.beginPath();
        ctx.arc(X(i), Y(v), 3, 0, 6.283);
        ctx.fill();
      });
    }
  });

  const onMove = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const x = e.clientX - r.left - 42;
    const n = xs.length;
    if (n < 2) return setHover(null);
    setHover(Math.round((x / (r.width - 50)) * (n - 1)));
  };
  const hi = hover !== null && xs.length ? Math.max(0, Math.min(xs.length - 1, hover)) : xs.length - 1;

  return (
    <div className="chart">
      <div className="chart-h">
        <b>{title}</b>
        <span className="legend">
          {series.map((s, i) => {
            const v = prepared[i][hi];
            return (
              <span key={s.name} className="lg">
                <i style={{ background: s.color }} />
                {s.name}
                {v !== null && v !== undefined && isFinite(v) ? <em>{s.fmt ? s.fmt(v) : axisFmt(v)}</em> : null}
              </span>
            );
          })}
        </span>
      </div>
      <div ref={wrap} style={{ height }} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <canvas ref={cv} style={{ width: '100%', height: '100%', display: 'block' }} />
      </div>
      {xLabel && <div className="chart-x">{xLabel}</div>}
    </div>
  );
}

function axisFmt(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (a >= 1e4) return (v / 1e3).toFixed(0) + 'k';
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a === 0) return '0';
  return v.toFixed(3);
}

export function NumberField({
  value,
  onChange,
  min,
  max,
  step,
  width,
}: {
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  width?: number;
}) {
  const [txt, setTxt] = useState(String(value));
  useEffect(() => setTxt(String(value)), [value]);
  return (
    <input
      className="num"
      style={{ width }}
      inputMode="decimal"
      value={txt}
      onChange={(e) => {
        setTxt(e.target.value);
        const v = parseFloat(e.target.value);
        if (isFinite(v)) onChange(Math.min(max, Math.max(min, v)));
      }}
      onBlur={() => setTxt(String(value))}
      step={step}
    />
  );
}
