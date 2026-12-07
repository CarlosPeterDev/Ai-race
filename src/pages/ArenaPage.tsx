import { useEffect, useMemo, useRef, useState } from 'react';
import type { Shared } from '../App';
import { BUILTIN_MAPS, copyText, readFileText, saveBrain } from '../store/library';
import { parseBrain, type BrainFile } from '../rl/brain';
import { Arena, benchmarkBrain, type BenchResult, type Standing } from '../sim/arena';
import { Btn, Card, Chip, Stat, toast } from '../ui/common';
import { Stage, CamModeSwitch, type CamMode, type StageApi } from '../ui/Stage';
import { CAR_COLORS, drawCar, drawLabel, drawTrack } from '../ui/render';
import { useEngine, useLocalState } from '../ui/hooks';
import { fmtTime } from '../core/util';
import { extractJson } from '../ai/prompts';
import { lsGet, lsSet } from '../store/db';

interface Entry {
  key: string;
  brain: BrainFile;
  saved: boolean;
}

interface Rec {
  brain: string;
  map: string;
  mapId: string;
  best: number;
  avg: number;
  top: number;
  pace: number;
  laps: number;
  at: number;
}

export function ArenaPage({ sh }: { sh: Shared }) {
  const eng = useEngine();
  const maps = useMemo(() => [...BUILTIN_MAPS, ...sh.maps], [sh.maps]);
  const [mapId, setMapId] = useState(maps[0].id);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [laps, setLaps] = useLocalState('ai-race.arena.laps', 3);
  const [collide, setCollide] = useLocalState('ai-race.arena.collide', true);
  const [own, setOwn] = useLocalState('ai-race.arena.own', true);
  const [standing, setStanding] = useLocalState('ai-race.arena.standing', true);
  const [crash, setCrash] = useLocalState<'bounce' | 'out'>('ai-race.arena.crash', 'bounce');
  const [speed, setSpeed] = useState(1);
  const [mode, setMode] = useState<CamMode>('follow');
  const [rays, setRays] = useState(false);
  const [line, setLine] = useState(false);
  const [followIdx, setFollowIdx] = useState(-1);
  const [phase, setPhase] = useState<'setup' | 'racing' | 'finished'>('setup');
  const [rows, setRows] = useState<Standing[]>([]);
  const [paste, setPaste] = useState('');
  const [countdown, setCountdown] = useState(0);
  const [paused, setPaused] = useState(false);
  const arena = useRef<Arena | null>(null);
  const acc = useRef(0);
  const cd = useRef(0);
  const lastRows = useRef(0);
  const stageRef = useRef<StageApi>(null);
  const [sort, setSort] = useState(0);

  const mapDef = maps.find((m) => m.id === mapId) ?? maps[0];

  // consume "send to arena" requests from other pages
  useEffect(() => {
    const q = sh.arenaQueue;
    if (!q) return;
    if (q.mapId && maps.find((m) => m.id === q.mapId)) setMapId(q.mapId);
    if (q.brains.length) addEntries(q.brains, true);
    sh.setArenaQueue(null);
  }, [sh.arenaQueue]);

  const addEntries = (bs: BrainFile[], saved: boolean) => {
    setEntries((cur) => {
      const out = [...cur];
      for (const b of bs) {
        if (out.length >= 8) break;
        if (out.some((e) => e.brain.id === b.id)) continue;
        out.push({ key: `${b.id}-${out.length}-${Date.now()}`, brain: b, saved });
      }
      return out;
    });
  };

  const start = () => {
    if (!entries.length) return toast('Add at least one brain first.', 'warn');
    try {
      const a = new Arena(
        mapDef,
        entries.map((e, i) => ({ key: e.key, brain: e.brain, name: uniqueName(entries, i), color: CAR_COLORS[i % CAR_COLORS.length] })),
        { laps, collisions: collide, ownCars: own, standing, settings: eng.settings, crash },
      );
      arena.current = a;
      acc.current = 0;
      cd.current = 3.2;
      setCountdown(3);
      setPhase('racing');
      setPaused(false);
      setRows(a.standings());
      setMode('follow');
    } catch (e: any) {
      toast(`Could not start the race: ${e?.message || e}`, 'bad');
    }
  };

  const tick = (dt: number) => {
    const a = arena.current;
    if (!a || phase !== 'racing' || paused) return;
    if (cd.current > 0) {
      cd.current -= dt;
      setCountdown(Math.max(0, Math.ceil(cd.current - 0.2)));
      return;
    }
    const dts = a.sim.env.dt;
    if (speed === 0) {
      // "Max": spend a time budget each frame
      const t0 = performance.now();
      while (!a.over && performance.now() - t0 < 10) for (let i = 0; i < 20 && !a.over; i++) a.step();
    } else {
      acc.current += dt * speed;
      let n = 0;
      while (acc.current >= dts && n < 60 && !a.over) {
        a.step();
        acc.current -= dts;
        n++;
      }
      if (n >= 60) acc.current = 0;
    }
    const now = performance.now();
    if (now - lastRows.current > 120 || a.over) {
      lastRows.current = now;
      setRows(a.standings());
    }
    if (a.over) {
      setPhase('finished');
      const st = a.standings();
      setRows(st);
      const win = st[0];
      if (win && win.finished && win.reason === 'finished') toast(`🏆 ${win.name} wins in ${fmtTime(win.finishTime)}!`, 'good');
    }
  };

  const follow = () => {
    const a = arena.current;
    if (!a) return null;
    let i = followIdx;
    if (i < 0 || i >= a.n) i = rows[0]?.idx ?? 0;
    const c = a.sim.cars[i];
    return { x: c.x, y: c.y, th: c.th, speed: Math.hypot(c.u, c.v) };
  };

  const track = arena.current?.track;
  const idleTrack = useMemo(() => null, []);
  void idleTrack;

  const bounds = useMemo(() => {
    const a = arena.current;
    if (a && phase !== 'setup') return { minX: a.track.minX, minY: a.track.minY, maxX: a.track.maxX, maxY: a.track.maxY };
    return null;
  }, [phase, mapId]);

  const reset = () => {
    arena.current = null;
    setPhase('setup');
    setRows([]);
  };

  return (
    <>
      {phase === 'setup' ? (
        <>
          <Card title="Arena: race brains against each other" right={<Btn kind="primary" onClick={start} disabled={!entries.length}>🏁 Start race</Btn>}>
            <p className="mut">
              Pick a map, add two or more trained brains (from your library, a file, pasted JSON, or the one training right now) and race them with real physics.
            </p>
            <div className="grid g2">
              <label className="f">
                Map
                <select value={mapId} onChange={(e) => setMapId(e.target.value)}>
                  {maps.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} (difficulty {m.difficulty})
                    </option>
                  ))}
                </select>
              </label>
              <label className="f">
                Laps: {laps}
                <input type="range" min={1} max={25} value={laps} onChange={(e) => setLaps(+e.target.value)} />
              </label>
            </div>
            <div className="row" style={{ marginTop: 10 }}>
              <div className="seg">
                <button className={collide ? 'on' : ''} onClick={() => setCollide(true)}>
                  💥 Cars collide
                </button>
                <button className={!collide ? 'on' : ''} onClick={() => setCollide(false)}>
                  👻 Ghost (pass through)
                </button>
              </div>
              <div className="seg">
                <button className={crash === 'bounce' ? 'on' : ''} onClick={() => setCrash('bounce')}>
                  Walls: bounce & continue
                </button>
                <button className={crash === 'out' ? 'on' : ''} onClick={() => setCrash('out')}>
                  Walls: crash = out
                </button>
              </div>
              <div className="seg">
                <button className={standing ? 'on' : ''} onClick={() => setStanding(true)}>
                  Standing start
                </button>
                <button className={!standing ? 'on' : ''} onClick={() => setStanding(false)}>
                  Rolling start
                </button>
              </div>
              <label className="chk">
                <input type="checkbox" checked={own} onChange={(e) => setOwn(e.target.checked)} />
                Each brain keeps its own car set-up
              </label>
            </div>
          </Card>

          <Card title={`Entrants (${entries.length}/8)`}>
            <div className="col">
              {entries.map((e, i) => (
                <div key={e.key} className="row between" style={{ background: '#0d1320', borderRadius: 10, padding: '6px 10px', border: '1px solid var(--line)' }}>
                  <div className="row">
                    <span style={{ width: 12, height: 12, borderRadius: 3, background: CAR_COLORS[i % CAR_COLORS.length] }} />
                    <b>{e.brain.name}</b>
                    <small className="mut">
                      {e.brain.sensors.angles?.length ?? e.brain.sensors.count} sensors · {e.brain.hidden.join('×')} · {(e.brain.meta.steps / 1e6).toFixed(1)}M steps
                    </small>
                  </div>
                  <div className="row">
                    {!e.saved && (
                      <Btn small onClick={async () => { await saveBrain(e.brain); await sh.refreshBrains(); setEntries((c) => c.map((x) => (x.key === e.key ? { ...x, saved: true } : x))); toast('Saved to library.', 'good'); }}>
                        Save
                      </Btn>
                    )}
                    <Btn small kind="danger" onClick={() => setEntries((c) => c.filter((x) => x.key !== e.key))}>
                      Remove
                    </Btn>
                  </div>
                </div>
              ))}
              {!entries.length && <div className="msg">No brains yet. Add some below.</div>}
            </div>
            <h4 style={{ margin: '14px 0 6px' }}>Add from library</h4>
            <div className="row">
              {sh.brains.map((b) => (
                <Chip key={b.id} onClick={() => addEntries([b], true)}>
                  ＋ {b.name}
                </Chip>
              ))}
              {eng.trainer && (
                <>
                  <Chip tone="live" onClick={() => { const b = eng.makeBrain('best', 'Training: best so far'); if (b) addEntries([b], false); }}>
                    ＋ Live training (best)
                  </Chip>
                  <Chip onClick={() => { const b = eng.makeBrain('current', 'Training: current'); if (b) addEntries([b], false); }}>
                    ＋ Live training (current)
                  </Chip>
                </>
              )}
              {!sh.brains.length && !eng.trainer && <small className="mut">Your library is empty. Train a brain or import one below.</small>}
            </div>
            <h4 style={{ margin: '14px 0 6px' }}>Import another brain</h4>
            <div className="row">
              <label className="btn" style={{ display: 'inline-flex', alignItems: 'center' }}>
                Choose .json file(s)
                <input
                  type="file"
                  accept=".json,application/json"
                  multiple
                  hidden
                  onChange={async (e) => {
                    for (const f of Array.from(e.target.files ?? [])) {
                      try {
                        const c = parseBrain(JSON.parse(await readFileText(f)));
                        if (c.brain) addEntries([c.brain], false);
                        else toast(`${f.name}: ${c.errors[0]}`, 'bad');
                      } catch {
                        toast(`${f.name}: not a valid JSON file`, 'bad');
                      }
                    }
                    e.target.value = '';
                  }}
                />
              </label>
            </div>
            <div className="row" style={{ marginTop: 8, alignItems: 'stretch' }}>
              <textarea className="mono" style={{ flex: 1, minHeight: 60, fontSize: 12 }} value={paste} onChange={(e) => setPaste(e.target.value)} placeholder="…or paste brain JSON here" />
              <Btn
                onClick={() => {
                  const j = extractJson(paste);
                  if (j.error) return toast(j.error, 'bad');
                  const c = parseBrain(j.value);
                  if (!c.brain) return toast(c.errors[0], 'bad');
                  addEntries([c.brain], false);
                  setPaste('');
                }}
              >
                Add
              </Btn>
            </div>
          </Card>
        </>
      ) : (
        <Card
          title={`${mapDef.name} · ${laps} lap${laps > 1 ? 's' : ''} · ${collide ? 'collisions on' : 'ghost mode'}`}
          right={
            <>
              <Btn small onClick={() => setPaused((p) => !p)} disabled={phase === 'finished'}>
                {paused ? '▶ Resume' : '⏸ Pause'}
              </Btn>
              <Btn small onClick={start}>↻ Restart</Btn>
              <Btn small kind="danger" onClick={reset}>
                ✕ Close race
              </Btn>
            </>
          }
        >
          <div className="row" style={{ marginBottom: 10 }}>
            <CamModeSwitch mode={mode} onChange={setMode} />
            <div className="seg" title="Playback speed">
              {[0.5, 1, 2, 4, 8].map((s) => (
                <button key={s} className={speed === s ? 'on' : ''} onClick={() => setSpeed(s)}>
                  {s}×
                </button>
              ))}
              <button className={speed === 0 ? 'on' : ''} onClick={() => setSpeed(0)}>
                Max
              </button>
            </div>
            <label className="chk">
              <input type="checkbox" checked={rays} onChange={(e) => setRays(e.target.checked)} />
              Sensors
            </label>
            <label className="chk">
              <input type="checkbox" checked={line} onChange={(e) => setLine(e.target.checked)} />
              Ideal line
            </label>
            <select style={{ width: 'auto' }} value={followIdx} onChange={(e) => setFollowIdx(+e.target.value)} aria-label="Camera target">
              <option value={-1}>Camera: leader</option>
              {entries.map((e, i) => (
                <option key={e.key} value={i}>
                  Camera: {uniqueName(entries, i)}
                </option>
              ))}
            </select>
          </div>
          <Stage
            ref={stageRef}
            bounds={bounds}
            mode={mode}
            onModeChange={setMode}
            follow={follow}
            tick={tick}
            height="min(66vh, 620px)"
            draw={(ctx, cam, w, h) => {
              const a = arena.current;
              if (!a) return;
              drawTrack(ctx, a.track, cam, w, h, { grid: false, line: line ? a.sim.ref : null });
              const fi = followIdx >= 0 ? followIdx : rows[0]?.idx ?? 0;
              for (let i = a.n - 1; i >= 0; i--) {
                const c = a.sim.cars[i];
                drawCar(
                  ctx,
                  {
                    x: c.x,
                    y: c.y,
                    th: c.th,
                    length: c.spec.params.length,
                    width: c.spec.params.width,
                    color: a.entrants[i].color,
                    dim: c.finished && c.finishReason !== 'finished',
                    rays: rays && i === fi && !c.finished ? a.rayView(i) : null,
                  },
                  cam,
                );
              }
              if (cam.zoom > 0.25) for (let i = 0; i < a.n; i++) {
                const c = a.sim.cars[i];
                drawLabel(ctx, a.entrants[i].name, c.x, c.y - 1.5, a.entrants[i].color, cam);
              }
            }}
          >
            <div className="board">
              {rows.map((r) => (
                <div className="r" key={r.idx}>
                  <b>{r.pos}</b>
                  <span className="sw" style={{ background: r.color }} />
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{r.name}</span>
                  <span className="mut">{r.finished ? (r.reason === 'finished' ? '🏁' : '✖ ' + r.reason) : `L${r.lap}/${laps}`}</span>
                  <span>{r.finished ? (r.reason === 'finished' ? fmtTime(r.finishTime) : '') : `${Math.round(r.speed * 3.6)} km/h`}</span>
                </div>
              ))}
            </div>
            {countdown > 0 && (
              <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', pointerEvents: 'none', fontSize: 88, fontWeight: 800, color: '#fff', textShadow: '0 4px 30px #000' }}>
                {countdown}
              </div>
            )}
          </Stage>
          {phase === 'finished' && <Results rows={rows} laps={laps} track={track?.length ?? 0} mapName={mapDef.name} />}
        </Card>
      )}

      {phase === 'setup' && <SpeedTest sh={sh} maps={maps} entries={entries} sort={sort} setSort={setSort} />}
    </>
  );
}

function uniqueName(entries: Entry[], i: number): string {
  const n = entries[i].brain.name;
  const same = entries.filter((e) => e.brain.name === n);
  if (same.length < 2) return n;
  return `${n} #${entries.slice(0, i + 1).filter((e) => e.brain.name === n).length}`;
}

function Results({ rows, laps, track, mapName }: { rows: Standing[]; laps: number; track: number; mapName: string }) {
  return (
    <div className="scroll-x" style={{ marginTop: 12 }}>
      <table className="t">
        <thead>
          <tr>
            <th>#</th>
            <th>Brain</th>
            <th>Result</th>
            <th>Total</th>
            <th>Gap</th>
            <th>Best lap</th>
            <th>Last lap</th>
            <th>Laps</th>
            <th>Damage</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.idx}>
              <td>{r.pos}</td>
              <td>
                <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 3, background: r.color, marginRight: 8 }} />
                {r.name}
              </td>
              <td className={r.reason === 'finished' ? 'good' : 'bad'}>{r.reason || '–'}</td>
              <td>{r.reason === 'finished' ? fmtTime(r.finishTime) : '–'}</td>
              <td>{r.pos === 1 || r.reason !== 'finished' ? '–' : '+' + r.gap.toFixed(2) + 's'}</td>
              <td>{fmtTime(r.best)}</td>
              <td>{fmtTime(r.last)}</td>
              <td>
                {r.lapsDone}/{laps}
              </td>
              <td>{r.damage.toFixed(1)} kJ</td>
            </tr>
          ))}
        </tbody>
      </table>
      <small className="mut">
        {mapName} · {Math.round(track)} m per lap
      </small>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Speed test                                                         */
/* ------------------------------------------------------------------ */

function SpeedTest({ sh, maps, entries, sort, setSort }: { sh: Shared; maps: { id: string; name: string; difficulty: number; points: any }[]; entries: Entry[]; sort: number; setSort: (n: number) => void }) {
  const eng = useEngine();
  const [mapId, setMapId] = useState(maps[0].id);
  const [brainKey, setBrainKey] = useState('');
  const [laps, setLaps] = useState(3);
  const [own, setOwn] = useState(true);
  const [running, setRunning] = useState(false);
  const [prog, setProg] = useState({ f: 0, t: '' });
  const [res, setRes] = useState<BenchResult | null>(null);
  const [recs, setRecs] = useState<Rec[]>(() => lsGet<Rec[]>('ai-race.bench', []));
  const cancel = useRef({ stop: false });
  void sort;
  void setSort;

  const pool: { key: string; brain: BrainFile }[] = useMemo(() => {
    const out = sh.brains.map((b) => ({ key: 'lib:' + b.id, brain: b }));
    for (const e of entries) if (!out.some((o) => o.brain.id === e.brain.id)) out.push({ key: 'ent:' + e.brain.id, brain: e.brain });
    return out;
  }, [sh.brains, entries]);

  useEffect(() => {
    if (!brainKey && pool.length) setBrainKey(pool[0].key);
  }, [pool, brainKey]);

  const run = async () => {
    const sel = pool.find((p) => p.key === brainKey);
    const def = maps.find((m) => m.id === mapId);
    if (!sel || !def) return toast('Choose a brain and a map.', 'warn');
    setRunning(true);
    setRes(null);
    cancel.current = { stop: false };
    try {
      const r = await benchmarkBrain(def as any, sel.brain, laps, eng.settings, own, (f, t) => setProg({ f, t }), cancel.current);
      setRes(r);
      if (r.completed) {
        const rec: Rec = { brain: r.brain, map: r.map, mapId, best: r.best, avg: r.avg, top: r.topSpeed, pace: r.paceVsIdeal, laps: r.laps, at: Date.now() };
        const next = [...recs.filter((x) => !(x.brain === rec.brain && x.mapId === rec.mapId)), rec];
        setRecs(next);
        lsSet('ai-race.bench', next.slice(-200));
      }
    } catch (e: any) {
      toast(`Speed test failed: ${e?.message || e}`, 'bad');
    } finally {
      setRunning(false);
    }
  };

  const board = recs.filter((r) => r.mapId === mapId).sort((a, b) => a.best - b.best);

  return (
    <Card title="⏱ Speed test (benchmark a brain)" right={<small className="mut">Runs headless, much faster than real time</small>}>
      <div className="grid g3">
        <label className="f">
          Brain
          <select value={brainKey} onChange={(e) => setBrainKey(e.target.value)}>
            {!pool.length && <option value="">(no brains yet)</option>}
            {pool.map((p) => (
              <option key={p.key} value={p.key}>
                {p.brain.name}
              </option>
            ))}
          </select>
        </label>
        <label className="f">
          Map
          <select value={mapId} onChange={(e) => setMapId(e.target.value)}>
            {maps.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        </label>
        <label className="f">
          Laps: {laps}
          <input type="range" min={1} max={10} value={laps} onChange={(e) => setLaps(+e.target.value)} />
        </label>
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <label className="chk">
          <input type="checkbox" checked={own} onChange={(e) => setOwn(e.target.checked)} />
          Use the brain's own car set-up
        </label>
        {!running ? (
          <Btn kind="primary" onClick={run} disabled={!pool.length}>
            ▶ Run speed test
          </Btn>
        ) : (
          <Btn kind="danger" onClick={() => (cancel.current.stop = true)}>
            Cancel ({Math.round(prog.f * 100)}% · {prog.t})
          </Btn>
        )}
      </div>
      {res && (
        <div style={{ marginTop: 12 }} className="col">
          <div className={`msg ${res.completed ? 'ok' : 'err'}`}>
            {res.completed ? `Finished ${res.laps} laps cleanly.` : `Did not finish: ${res.reason}. Completed ${res.lapTimes.length}/${res.laps} laps.`}
          </div>
          <div className="kpis">
            <Stat label="Best lap" value={fmtTime(res.best)} tone="good" sub={`ideal ${fmtTime(res.idealLap)}`} />
            <Stat label="Average lap" value={fmtTime(res.avg)} />
            <Stat label="Pace vs physical limit" value={res.best ? Math.round(res.paceVsIdeal * 100) + '%' : '–'} sub="100% = reference driver" />
            <Stat label="Top speed" value={`${Math.round(res.topSpeed * 3.6)} km/h`} />
            <Stat label="Average speed" value={`${Math.round(res.avgSpeed * 3.6)} km/h`} />
            <Stat label="Sim speed" value={`${Math.round(res.simStepsPerSec / 30)}×`} sub="faster than real time" />
          </div>
          <small className="mut">Laps: {res.lapTimes.map((t) => fmtTime(t)).join(' · ') || '–'}</small>
        </div>
      )}
      {board.length > 0 && (
        <div style={{ marginTop: 12 }}>
          <h4 style={{ marginBottom: 6 }}>Leaderboard on {maps.find((m) => m.id === mapId)?.name}</h4>
          <div className="scroll-x">
            <table className="t">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Brain</th>
                  <th>Best lap</th>
                  <th>Avg lap</th>
                  <th>Pace</th>
                  <th>Top speed</th>
                </tr>
              </thead>
              <tbody>
                {board.slice(0, 10).map((r, i) => (
                  <tr key={r.brain + r.at}>
                    <td>{i + 1}</td>
                    <td>{r.brain}</td>
                    <td>{fmtTime(r.best)}</td>
                    <td>{fmtTime(r.avg)}</td>
                    <td>{Math.round(r.pace * 100)}%</td>
                    <td>{Math.round(r.top * 3.6)} km/h</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ marginTop: 6 }}>
            <Btn small kind="ghost" onClick={() => { setRecs(recs.filter((r) => r.mapId !== mapId)); lsSet('ai-race.bench', recs.filter((r) => r.mapId !== mapId)); }}>
              Clear this leaderboard
            </Btn>
          </div>
        </div>
      )}
    </Card>
  );
}
void copyText;
