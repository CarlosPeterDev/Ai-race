import { useEffect, useMemo, useState } from 'react';
import type { Shared } from '../App';
import { applyPatch, fmtDuration, probeDevice, recommend, runBenchmark, type Bench, type DeviceInfo, type Recommendation } from '../core/device';
import { COMPS } from '../core/sim';
import { BUILTIN_MAPS, copyText, downloadText, saveBrain } from '../store/library';
import { engine } from '../store/engine';
import { Bar, Btn, Card, Chip, LineChart, Stat, toast } from '../ui/common';
import { useEngine, useLocalState } from '../ui/hooks';
import { fmtInt, fmtTime } from '../core/util';
import { LiveWatch } from '../ui/LiveWatch';

interface DevResult {
  info: DeviceInfo;
  bench: Bench;
  rec: Recommendation;
  at: number;
}

const COMP_COLORS = ['#33e0a1', '#8d99ae', '#4dabf7', '#ff6b6b', '#ffd43b', '#b197fc', '#63e6be', '#ffa94d', '#74c0fc', '#f783ac', '#a9e34b', '#ffc078', '#ffe066', '#fa5252', '#868e96', '#e599f7'];

export function TrainPage({ sh }: { sh: Shared }) {
  const eng = useEngine();
  const [dev, setDev] = useLocalState<DevResult | null>('ai-race.device', null);
  const [busy, setBusy] = useState(false);
  const [prog, setProg] = useState({ msg: '', frac: 0 });
  const tr = eng.trainer;
  const st = eng.status;
  const idle = st === 'idle';
  const s = eng.settings;
  const rep = eng.last;
  const cat = useMemo(() => eng.catalogue(), [eng.version, sh.maps]);

  const analyze = async () => {
    if (busy || !idle) return;
    setBusy(true);
    try {
      setProg({ msg: 'Reading device info…', frac: 0.02 });
      const info = await probeDevice();
      const bench = await runBenchmark(info, (msg, frac) => setProg({ msg, frac }));
      const rec = recommend(info, bench);
      setDev({ info, bench, rec, at: Date.now() });
    } catch (e: any) {
      toast(`Analysis failed: ${e?.message || e}`, 'bad');
    }
    setBusy(false);
  };

  // analyse once on the very first visit
  useEffect(() => {
    if (!dev && idle) void analyze();
  }, []);

  const applyRec = async () => {
    if (!dev) return;
    const next = applyPatch(eng.settings, dev.rec.patch);
    await eng.setSettings(next);
    toast('Recommended settings applied.', 'good');
  };

  const start = async (resume: boolean) => {
    await eng.start(resume);
    if (engine.error) toast(engine.error, 'bad');
  };

  const hist = tr?.history ?? [];
  const xs = hist.map((h) => h.steps / 1e6);
  const col = <K extends keyof (typeof hist)[number]>(k: K) => hist.map((h) => (isFinite(h[k] as number) ? (h[k] as number) : null));
  const evalCol = hist.map((h) => (h.evalScore !== 0 && isFinite(h.evalScore) ? h.evalScore : null));
  const lapCol = hist.map((h) => (h.bestLap > 0 ? h.bestLap : null));
  const fmtM = (v: number) => `${v.toFixed(2)}M`;

  const compTotals = rep?.comps ?? [];
  const maxComp = Math.max(1e-6, ...compTotals.map((v) => Math.abs(v)));

  const mapName = (id: string) => cat.find((m) => m.id === id)?.name ?? id;
  const exam = eng.lastEval;
  const { unlocked, locked } = tr ? tr.describeMaps() : { unlocked: [], locked: [] };
  const mastery = tr?.mastery ?? {};
  const records = tr?.records ?? {};

  const toggleMap = (id: string) => {
    const ids = eng.choice.ids.includes(id) ? eng.choice.ids.filter((x) => x !== id) : [...eng.choice.ids, id];
    eng.setChoice({ mode: 'manual', ids });
  };

  const saveBest = async (which: 'best' | 'current') => {
    const b = eng.makeBrain(which, `${which === 'best' ? 'Best' : 'Current'} brain · update ${tr?.it ?? 0}`);
    if (!b) return toast('Nothing to save yet.', 'warn');
    await saveBrain(b);
    await sh.refreshBrains();
    toast('Saved to the brain library.', 'good');
    return b;
  };

  const exportBrain = async (which: 'best' | 'current') => {
    const b = eng.makeBrain(which, `${which}-brain-${tr?.it ?? 0}`);
    if (!b) return toast('Nothing to export yet.', 'warn');
    downloadText(`${b.name}.brain.json`, JSON.stringify(b));
  };

  return (
    <>
      {eng.interrupted && idle && (
        <Card tone="warn" title={eng.interrupted.dirty ? '⚠ Your last session ended unexpectedly' : 'Saved run found'}>
          <p>
            A saved run is ready: update <b>{fmtInt(eng.interrupted.it)}</b>, {(eng.interrupted.steps / 1e6).toFixed(2)}M steps, saved {new Date(eng.interrupted.savedAt).toLocaleString()}.
            {eng.interrupted.dirty && ' The page was closed while training, but nothing was lost: it saves automatically in two alternating slots.'}
          </p>
          <div className="row">
            <Btn kind="primary" onClick={() => start(true)}>
              ▶ Resume where I stopped
            </Btn>
            <Btn
              kind="danger"
              onClick={async () => {
                if (confirm('Delete the saved run? Saved brains in your library are not affected.')) await eng.discardSaved();
              }}
            >
              Delete saved run
            </Btn>
          </div>
        </Card>
      )}

      <Card
        title="Training"
        right={
          <>
            {idle && (
              <Btn kind="primary" onClick={() => start(false)}>
                ▶ Start new training
              </Btn>
            )}
            {st === 'running' && <Btn onClick={() => eng.pause()}>⏸ Pause</Btn>}
            {st === 'paused' && (
              <Btn kind="primary" onClick={() => eng.resume()}>
                ▶ Continue
              </Btn>
            )}
            {(st === 'running' || st === 'paused') && (
              <Btn kind="danger" onClick={() => void eng.stop()}>
                ■ Stop &amp; save
              </Btn>
            )}
            {st === 'starting' && <span className="mut">Starting…</span>}
            {st === 'stopping' && <span className="mut">Saving…</span>}
          </>
        }
      >
        {eng.error && <div className="msg err">{eng.error}</div>}
        <div className="row" style={{ marginBottom: 8 }}>
          <label className="f" style={{ minWidth: 190 }}>
            Learning method
            <select
              disabled={!idle}
              value={s.train.mode}
              onChange={(e) => void eng.setSettings({ ...s, train: { ...s.train, mode: e.target.value as any } })}
            >
              <option value="ppo">PPO · deep RL (recommended)</option>
              <option value="hybrid">Hybrid · evolution → PPO</option>
              <option value="es">Evolution strategies</option>
            </select>
          </label>
          <label className="f" style={{ minWidth: 190 }}>
            Cars meeting on track
            <select
              value={s.env.carCollisions ? 'real' : 'ghost'}
              onChange={(e) => void eng.setSettings({ ...s, env: { ...s.env, carCollisions: e.target.value === 'real', carsPerEnv: e.target.value === 'real' ? Math.max(2, s.env.carsPerEnv) : s.env.carsPerEnv } })}
            >
              <option value="ghost">Ghost · cars pass through each other</option>
              <option value="real">Real · cars collide with real physics</option>
            </select>
          </label>
          <label className="f" style={{ minWidth: 120 }}>
            Cars per world
            <select value={s.env.carsPerEnv} onChange={(e) => void eng.setSettings({ ...s, env: { ...s.env, carsPerEnv: +e.target.value } })}>
              {[1, 2, 3, 4, 6, 8].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="row">
          <Chip on={eng.choice.mode === 'curriculum'} onClick={() => eng.setChoice({ mode: 'curriculum', ids: eng.choice.ids })}>
            Curriculum (easy → hard)
          </Chip>
          <Chip on={eng.choice.mode === 'manual'} onClick={() => eng.setChoice({ mode: 'manual', ids: eng.choice.ids })}>
            Only my selected maps ({eng.choice.ids.length})
          </Chip>
          <Btn small kind="ghost" onClick={() => sh.go('settings')}>
            ⚙ All settings
          </Btn>
        </div>
        {eng.choice.mode === 'manual' && (
          <div className="row" style={{ marginTop: 8 }}>
            {cat.map((m) => (
              <Chip key={m.id} on={eng.choice.ids.includes(m.id)} onClick={() => toggleMap(m.id)}>
                {m.name}
              </Chip>
            ))}
          </div>
        )}
        {eng.choice.mode === 'manual' && !eng.choice.ids.length && <div className="msg wr" style={{ marginTop: 8 }}>No map selected: curriculum will be used.</div>}
        <small className="mut">
          {s.sensors.angles?.length ?? s.sensors.count} distance sensors · network {s.net.hidden.join('×')} · {s.train.workers || 'auto'} workers × {s.train.envsPerWorker} cars · {BUILTIN_MAPS.length} built-in + {sh.maps.length} custom maps
        </small>
      </Card>

      <Card
        title="Device analysis"
        right={
          <Btn small disabled={busy || !idle} onClick={analyze}>
            {busy ? 'Testing…' : dev ? '↻ Re-test' : 'Analyze my device'}
          </Btn>
        }
      >
        {busy && (
          <div>
            <Bar value={prog.frac} />
            <small className="mut">{prog.msg}</small>
          </div>
        )}
        {!busy && !dev && <p className="mut">Measures your CPU with a short benchmark (about 10 seconds), then recommends workers, network size and batch size.</p>}
        {!busy && dev && (
          <div className="col">
            <div className="grid g-auto">
              <Stat label="Class" value={dev.rec.tierLabel} sub={dev.info.mobile ? 'phone / tablet' : 'computer'} />
              <Stat label="CPU threads" value={dev.info.cores} sub={dev.info.memoryGB ? `${dev.info.memoryGB}+ GB RAM` : undefined} />
              <Stat label="Simulation speed" value={`${fmtInt(Math.round(dev.bench.totalSps / 1000))}k/s`} sub={`${dev.bench.bestWorkers} workers`} />
              <Stat label="Est. training speed" value={`${fmtInt(Math.round(dev.rec.estSps / 1000))}k/s`} sub="steps per second" />
              <Stat label="Good driver in" value={`≈ ${fmtDuration(dev.rec.eta.good)}`} sub="1.5M steps" />
              <Stat label="Great driver in" value={`≈ ${fmtDuration(dev.rec.eta.great)}`} sub="6M steps" />
            </div>
            <ul style={{ margin: 0 }}>
              {dev.rec.reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
            {dev.rec.warnings.map((w, i) => (
              <div key={i} className="msg wr">
                {w}
              </div>
            ))}
            <div className="row">
              <Btn kind="primary" onClick={applyRec} disabled={!idle}>
                ✓ Apply recommended settings
              </Btn>
              <small className="mut">GPU: {dev.info.gpu}</small>
            </div>
          </div>
        )}
      </Card>

      {tr && (st === 'running' || st === 'paused') && <LiveWatch />}

      {tr && (
        <>
          <div className="grid g-auto">
            <Stat label="Updates" value={fmtInt(tr.it)} sub={`${(tr.steps / 1e6).toFixed(2)}M steps`} />
            <Stat label="Speed" value={`${rep ? fmtInt(Math.round(rep.sps / 1000)) : 0}k/s`} sub="steps / second" />
            <Stat label="Completion" value={`${Math.round((rep?.completion ?? 0) * 100)}%`} sub="laps finished" tone={(rep?.completion ?? 0) > 0.5 ? 'good' : undefined} />
            <Stat label="Crashes" value={`${Math.round((rep?.crash ?? 0) * 100)}%`} tone={(rep?.crash ?? 0) > 0.6 ? 'bad' : undefined} />
            <Stat label="Exam score" value={exam ? exam.score.toFixed(1) : '–'} sub={exam ? `${Math.round(exam.completionRate * 100)}% laps` : 'runs every few updates'} />
            <Stat label="Best lap" value={rep && rep.bestLap > 0 ? fmtTime(rep.bestLap) : '–'} />
            <Stat label="Avg speed" value={`${((rep?.avgSpeed ?? 0) * 3.6).toFixed(0)} km/h`} sub={`max ${((rep?.maxSpeed ?? 0) * 3.6).toFixed(0)}`} />
            <Stat label="Maps unlocked" value={`${rep?.unlocked ?? tr.unlocked}/${rep?.totalMaps ?? cat.length}`} />
          </div>

          <div className="grid g2">
            <Card title="Reward per episode">
              <LineChart xs={xs} fmtX={fmtM} xLabel="million steps" smooth={0.6} series={[{ name: 'reward', color: '#33e0a1', data: col('reward') }]} />
            </Card>
            <Card title="Progress · completion · crashes">
              <LineChart
                xs={xs}
                fmtX={fmtM}
                yMin={0}
                yMax={1}
                smooth={0.6}
                series={[
                  { name: 'progress', color: '#4dabf7', data: col('progress') },
                  { name: 'completion', color: '#33e0a1', data: col('completion') },
                  { name: 'crash', color: '#ff6b6b', data: col('crash') },
                ]}
              />
            </Card>
            <Card title="Exam score">
              <LineChart xs={xs} fmtX={fmtM} series={[{ name: 'exam score', color: '#ffd43b', data: evalCol }]} />
            </Card>
            <Card title="Best lap time (s)">
              <LineChart xs={xs} fmtX={fmtM} series={[{ name: 'best lap', color: '#b197fc', data: lapCol }]} />
            </Card>
            <Card title="Throughput (steps/s)">
              <LineChart xs={xs} fmtX={fmtM} smooth={0.5} series={[{ name: 'steps/s', color: '#74c0fc', data: col('sps') }]} />
            </Card>
            <Card title="Learning health">
              <LineChart
                xs={xs}
                fmtX={fmtM}
                smooth={0.5}
                series={[
                  { name: 'entropy', color: '#ffa94d', data: col('entropy') },
                  { name: 'KL ×100', color: '#f783ac', data: hist.map((h) => h.kl * 100) },
                  { name: 'value fit', color: '#63e6be', data: col('vexp') },
                ]}
              />
              <small className="mut">
                lr {rep?.lr.toExponential(1)} · KL {rep?.kl.toFixed(4)} · clipped {Math.round((rep?.clipFrac ?? 0) * 100)}% · action noise {rep?.std.toFixed(2)} · collect {rep ? Math.round(rep.collectMs) : 0} ms / update {rep ? Math.round(rep.updateMs) : 0} ms
              </small>
            </Card>
          </div>

          <Card title="What the judge is rewarding (per episode)">
            <div className="col" style={{ gap: 6 }}>
              {COMPS.map((c, i) => {
                const v = compTotals[i] ?? 0;
                return (
                  <div key={c} style={{ display: 'grid', gridTemplateColumns: '90px 1fr 64px', gap: 8, alignItems: 'center' }}>
                    <span className="mut">{c}</span>
                    <Bar value={Math.abs(v)} max={maxComp} color={v >= 0 ? COMP_COLORS[i] : 'var(--bad, #ff6b6b)'} label={String(v)} />
                    <span style={{ textAlign: 'right' }} className={v < 0 ? 'bad' : ''}>
                      {v >= 0 ? '+' : ''}
                      {v.toFixed(1)}
                    </span>
                  </div>
                );
              })}
            </div>
          </Card>

          <Card title="Maps">
            <div className="scroll-x">
              <table className="t">
                <thead>
                  <tr>
                    <th>Map</th>
                    <th>Level</th>
                    <th>Exam</th>
                    <th>Mastery</th>
                    <th>Record</th>
                  </tr>
                </thead>
                <tbody>
                  {unlocked.map((m) => {
                    const r = exam?.results.find((x) => x.id === m.id);
                    return (
                      <tr key={m.id}>
                        <td>{m.name}</td>
                        <td>{m.difficulty}</td>
                        <td>{r ? (r.completed ? <span className="good">✓ {fmtTime(r.lapTime)}</span> : <span className="bad">{r.reason || `${Math.round(r.progress * 100)}%`}</span>) : '–'}</td>
                        <td style={{ minWidth: 90 }}>
                          <Bar value={mastery[m.id] ?? 0} />
                        </td>
                        <td>{records[m.id] ? fmtTime(records[m.id]) : '–'}</td>
                      </tr>
                    );
                  })}
                  {locked.map((m) => (
                    <tr key={m.id} className="mut">
                      <td>🔒 {m.name}</td>
                      <td>{m.difficulty}</td>
                      <td colSpan={3}>unlocks at 80% laps on the maps above</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title="Brain & data">
            <div className="row">
              <Btn onClick={async () => void (await eng.saveNow('manual'), toast('Checkpoint saved.', 'good'))}>💾 Save checkpoint</Btn>
              <Btn
                disabled={st === 'idle'}
                onClick={async () => {
                  toast('Running exam…');
                  await eng.evaluateNow();
                }}
              >
                📝 Run exam now
              </Btn>
              <Btn kind="primary" onClick={() => saveBest('best')}>
                ⭐ Save best brain
              </Btn>
              <Btn onClick={() => saveBest('current')}>Save current brain</Btn>
              <Btn onClick={() => exportBrain('best')}>⬇ Export best</Btn>
              <Btn
                onClick={async () => {
                  const b = eng.makeBrain('best', 'best');
                  if (b) toast((await copyText(JSON.stringify(b))) ? 'Brain JSON copied.' : 'Copy failed.', 'good');
                }}
              >
                📋 Copy JSON
              </Btn>
              <Btn
                onClick={async () => {
                  const b = await saveBest('best');
                  if (b) {
                    sh.setArenaQueue({ brains: [b] });
                    sh.go('arena');
                  }
                }}
              >
                🏁 Test in Arena
              </Btn>
              <Btn
                kind="danger"
                disabled={st === 'starting' || st === 'stopping'}
                onClick={async () => {
                  if (confirm('Delete this training run (weights, history, saved checkpoints)? Brains already in your library stay.')) {
                    await eng.clearEverything();
                    toast('Training progress deleted.');
                  }
                }}
              >
                🗑 Delete progress
              </Btn>
            </div>
            {eng.saveInfo && (
              <small className="mut">
                Last auto-save: update {eng.saveInfo.it}, {new Date(eng.saveInfo.at).toLocaleTimeString()} {eng.saveInfo.persistent ? '' : '(browser storage unavailable: kept in memory only)'}
              </small>
            )}
          </Card>
        </>
      )}

      <Card title="Log">
        <div className="log">
          {[...eng.log].reverse().slice(0, 40).map((l, i) => (
            <div key={i} className={l.kind === 'good' ? 'good' : l.kind === 'bad' ? 'bad' : l.kind === 'warn' ? 'warn' : 'mut'}>
              {new Date(l.t).toLocaleTimeString()} · {l.text}
            </div>
          ))}
          {!eng.log.length && <span className="mut">Nothing yet.</span>}
        </div>
      </Card>
      <span hidden>{mapName('')}</span>
    </>
  );
}
