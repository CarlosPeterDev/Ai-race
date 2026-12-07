import { useMemo, useRef, useState } from 'react';
import { Arena } from '../sim/arena';
import { engine } from '../store/engine';
import { drawCar, drawLabel, drawTrack, CAR_COLORS } from './render';
import { CamModeSwitch, Stage, type CamMode } from './Stage';
import { Btn, Card } from './common';
import { useEngine, useLocalState } from './hooks';
import { fmtTime } from '../core/util';

/** Watch the brain that is being trained, driving at normal speed with real physics. */
export function LiveWatch() {
  const eng = useEngine();
  const tr = eng.trainer;
  const cat = useMemo(() => eng.catalogue(), [eng.version]);
  const [mapId, setMapId] = useLocalState('ai-race.watch.map', 'auto');
  const [which, setWhich] = useLocalState<'current' | 'best'>('ai-race.watch.which', 'current');
  const [speed, setSpeed] = useLocalState('ai-race.watch.speed', 1);
  const [rays, setRays] = useLocalState('ai-race.watch.rays', true);
  const [line, setLine] = useLocalState('ai-race.watch.line', false);
  const [versus, setVersus] = useLocalState('ai-race.watch.versus', false);
  const [collide, setCollide] = useLocalState('ai-race.watch.collide', false);
  const [mode, setMode] = useState<CamMode>('follow');
  const [paused, setPaused] = useState(false);
  const [hud, setHud] = useState('');
  const arena = useRef<Arena | null>(null);
  const acc = useRef(0);
  const overAt = useRef(0);
  const tag = useRef('');
  const [, bump] = useState(0);

  const pickMap = () => {
    if (mapId !== 'auto') return cat.find((m) => m.id === mapId) ?? cat[0];
    const un = tr ? tr.describeMaps().unlocked : cat.slice(0, 2);
    // show the map the brain is currently weakest on (the one it is learning)
    let best = un[un.length - 1] ?? cat[0];
    let low = 2;
    for (const m of un) {
      const v = tr?.mastery[m.id] ?? 0;
      if (v < low) {
        low = v;
        best = m;
      }
    }
    return best;
  };

  const make = () => {
    if (!tr) return;
    const entrants = [];
    const a = engine.makeBrain(which, which === 'best' ? 'Best' : 'Current');
    if (!a) return;
    entrants.push({ key: 'a', brain: a, name: which === 'best' ? 'Best' : 'Current', color: CAR_COLORS[0] });
    if (versus) {
      const o = engine.makeBrain(which === 'best' ? 'current' : 'best', which === 'best' ? 'Current' : 'Best');
      if (o) entrants.push({ key: 'b', brain: o, name: o.name, color: CAR_COLORS[1] });
    }
    const def = pickMap();
    tag.current = def.id;
    try {
      arena.current = new Arena(def, entrants, { laps: 1, collisions: collide, ownCars: true, standing: true, settings: eng.settings, crash: 'out' });
    } catch {
      arena.current = null;
    }
    acc.current = 0;
    overAt.current = 0;
    bump((x) => x + 1);
  };

  const tick = (dt: number) => {
    if (!tr) return;
    let a = arena.current;
    if (!a) {
      make();
      a = arena.current;
      if (!a) return;
    }
    if (paused) return;
    if (a.over) {
      overAt.current += dt;
      if (overAt.current > 1.4) make(); // next run, always with the freshest brain
      return;
    }
    const dts = a.sim.env.dt;
    acc.current += dt * speed;
    let n = 0;
    while (acc.current >= dts && n < 60 && !a.over) {
      a.step();
      acc.current -= dts;
      n++;
    }
    if (n >= 60) acc.current = 0;
    const c = a.sim.cars[0];
    const st = a.standings()[0];
    setHud(`${tag.current} · ${Math.round(Math.hypot(c.u, c.v) * 3.6)} km/h · ${a.time.toFixed(1)} s${a.over ? (c.finishReason === 'finished' ? ' · 🏁 ' + fmtTime(c.finishTime) : ' · ✖ ' + (c.finishReason || 'out')) : ''} · ${Math.round(Math.max(0, st?.prog ?? 0) / a.track.length * 100)}%`);
  };

  if (!tr) return null;
  const a0 = arena.current;
  const bounds = a0 ? { minX: a0.track.minX, minY: a0.track.minY, maxX: a0.track.maxX, maxY: a0.track.maxY } : null;

  return (
    <Card
      title="👁 Watch it drive (normal speed)"
      right={
        <>
          <Btn small onClick={() => setPaused((p) => !p)}>
            {paused ? '▶' : '⏸'}
          </Btn>
          <Btn small onClick={make}>↻ New run</Btn>
        </>
      }
    >
      <div className="row" style={{ marginBottom: 8 }}>
        <select style={{ width: 'auto' }} value={mapId} onChange={(e) => { setMapId(e.target.value); arena.current = null; }}>
          <option value="auto">Map: auto (weakest)</option>
          {cat.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name}
            </option>
          ))}
        </select>
        <div className="seg">
          <button className={which === 'current' ? 'on' : ''} onClick={() => { setWhich('current'); arena.current = null; }}>Current brain</button>
          <button className={which === 'best' ? 'on' : ''} onClick={() => { setWhich('best'); arena.current = null; }}>Best brain</button>
        </div>
        <div className="seg">
          {[0.5, 1, 2, 4].map((s) => (
            <button key={s} className={speed === s ? 'on' : ''} onClick={() => setSpeed(s)}>
              {s}×
            </button>
          ))}
        </div>
        <CamModeSwitch mode={mode} onChange={setMode} />
        <label className="chk"><input type="checkbox" checked={rays} onChange={(e) => setRays(e.target.checked)} />Sensors</label>
        <label className="chk"><input type="checkbox" checked={line} onChange={(e) => setLine(e.target.checked)} />Ideal line</label>
        <label className="chk"><input type="checkbox" checked={versus} onChange={(e) => { setVersus(e.target.checked); arena.current = null; }} />Current vs best</label>
        {versus && <label className="chk"><input type="checkbox" checked={collide} onChange={(e) => { setCollide(e.target.checked); arena.current = null; }} />Collide</label>}
      </div>
      <Stage
        bounds={bounds}
        mode={mode}
        onModeChange={setMode}
        follow={() => {
          const c = arena.current?.sim.cars[0];
          return c ? { x: c.x, y: c.y, th: c.th, speed: Math.hypot(c.u, c.v) } : null;
        }}
        tick={tick}
        height="min(56vh, 520px)"
        draw={(ctx, cam, w, h) => {
          const a = arena.current;
          if (!a) return;
          drawTrack(ctx, a.track, cam, w, h, { grid: false, line: line ? a.sim.ref : null });
          for (let i = a.n - 1; i >= 0; i--) {
            const c = a.sim.cars[i];
            drawCar(ctx, { x: c.x, y: c.y, th: c.th, length: c.spec.params.length, width: c.spec.params.width, color: a.entrants[i].color, dim: c.finished && c.finishReason !== 'finished', rays: rays && i === 0 && !c.finished ? a.rayView(i) : null }, cam);
          }
          if (a.n > 1 && cam.zoom > 0.25) for (let i = 0; i < a.n; i++) drawLabel(ctx, a.entrants[i].name, a.sim.cars[i].x, a.sim.cars[i].y - 1.5, a.entrants[i].color, cam);
        }}
      >
        <div className="board"><div className="r"><span>{hud}</span></div></div>
      </Stage>
      <small className="mut">Each new run uses the latest weights, so you watch the car improve while training continues. Drawing this costs a little training speed; hide it by pausing or leaving the Train tab.</small>
    </Card>
  );
}
