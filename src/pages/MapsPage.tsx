import { useEffect, useMemo, useRef, useState } from 'react';
import type { Shared } from '../App';
import { BUILTIN_MAPS, copyText, deleteCustomMap, downloadText, readFileText, saveCustomMap } from '../store/library';
import { Track, parseMapJson, type MapDef } from '../core/track';
import { bounds, nearestPoint, nearestSegment, scalePts, strokeToPoints, type Pt } from '../core/mapedit';
import { defaultSettings } from '../core/settings';
import { buildMapPrompt, extractJson } from '../ai/prompts';
import { Btn, Card, Chip, Modal, toast } from '../ui/common';
import { Stage, CamModeSwitch, type CamMode, type StageApi } from '../ui/Stage';
import { drawCar, drawPolyline, drawThumb, drawTrack } from '../ui/render';
import { useEngine, useLocalState } from '../ui/hooks';
import { fmtTime } from '../core/util';

function Thumb({ def }: { def: MapDef }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const t = Track.build(def, 3);
    drawThumb(ref.current, t);
  }, [def]);
  return <canvas ref={ref} className="thumb" />;
}

function Difficulty({ d }: { d: number }) {
  return (
    <span className={`diff ${d >= 8 ? 'hard' : d >= 5 ? 'mid' : ''}`} title={`Difficulty ${d}/10`}>
      {Array.from({ length: 10 }, (_, i) => (
        <i key={i} className={i < d ? 'on' : ''} />
      ))}
    </span>
  );
}

export function MapsPage({ sh }: { sh: Shared }) {
  const eng = useEngine();
  const [edit, setEdit] = useState<MapDef | null>(null);
  const [isNew, setIsNew] = useState(false);
  const [showAI, setShowAI] = useState(false);
  const all = useMemo(() => [...BUILTIN_MAPS, ...sh.maps], [sh.maps]);
  const sel = eng.choice;

  const toggleSel = (id: string) => {
    const ids = sel.ids.includes(id) ? sel.ids.filter((x) => x !== id) : [...sel.ids, id];
    eng.setChoice({ mode: ids.length ? 'manual' : 'curriculum', ids });
  };

  const importFile = async (f: File | undefined) => {
    if (!f) return;
    try {
      const txt = await readFileText(f);
      const j = extractJson(txt);
      if (j.error) return toast(j.error, 'bad');
      const chk = parseMapJson(j.value, f.name.replace(/\.json$/i, ''));
      if (!chk.def) return toast(chk.errors[0], 'bad');
      await saveCustomMap(chk.def);
      await sh.refreshMaps();
      toast(`Imported “${chk.def.name}”.`, 'good');
    } catch (e: any) {
      toast(String(e?.message || e), 'bad');
    }
  };

  const newDraft = (): MapDef => ({
    id: `map_${Date.now().toString(36)}`,
    name: 'My track',
    world: { width: 1000, height: 700 },
    trackWidth: 14,
    points: [],
    difficulty: 5,
  });

  if (edit) {
    return (
      <MapEditor
        initial={edit}
        isNew={isNew}
        onClose={() => setEdit(null)}
        onSaved={async (d) => {
          await saveCustomMap(d);
          await sh.refreshMaps();
          toast(`Saved “${d.name}”.`, 'good');
          setEdit(null);
        }}
        sh={sh}
      />
    );
  }

  const bestOf = (id: string) => eng.trainer?.records[id] ?? eng.bestEverLap[id];

  return (
    <>
      <Card
        title="Race courses"
        right={
          <>
            <Btn kind="primary" onClick={() => { setIsNew(true); setEdit(newDraft()); }}>
              ✏️ Draw a new map
            </Btn>
            <Btn onClick={() => setShowAI(true)}>🤖 Make with AI</Btn>
            <label className="btn" style={{ display: 'inline-flex', alignItems: 'center' }}>
              Import JSON
              <input type="file" accept=".json,application/json,text/plain" hidden onChange={(e) => { void importFile(e.target.files?.[0]); e.target.value = ''; }} />
            </label>
          </>
        }
      >
        <p className="mut">
          {BUILTIN_MAPS.length} built-in courses and {sh.maps.length} of yours. Tap the checkmark to train on specific maps only (otherwise the curriculum starts easy and unlocks harder tracks as the car masters them).
          {sel.mode === 'manual' && <b className="good"> Training on {sel.ids.length} selected map(s).</b>}
        </p>
        {sel.mode === 'manual' && (
          <Btn small onClick={() => eng.setChoice({ mode: 'curriculum', ids: [] })}>
            Back to automatic curriculum
          </Btn>
        )}
      </Card>

      <div className="grid g-auto">
        {all.map((m) => {
          const on = sel.ids.includes(m.id);
          const t = Track.build(m, 4);
          const rec = bestOf(m.id);
          return (
            <div key={m.id} className={`card mapcard ${on ? 'sel' : ''}`}>
              <Thumb def={m} />
              <div className="row between">
                <b>{m.name}</b>
                <Difficulty d={m.difficulty} />
              </div>
              <small className="mut">
                {Math.round(t.length)} m · width {m.trackWidth} m{m.builtin ? '' : ' · custom'}
                {rec ? ` · best ${fmtTime(rec)}` : ''}
              </small>
              {m.description && <small className="mut">{m.description}</small>}
              <div className="row">
                <Chip on={on} onClick={() => toggleSel(m.id)}>
                  {on ? '✓ In training' : 'Train on this'}
                </Chip>
                <Btn small onClick={() => { sh.setArenaQueue({ brains: [], mapId: m.id }); sh.go('arena'); }}>
                  🏁 Race here
                </Btn>
                <Btn small onClick={() => { setIsNew(!m.builtin ? false : true); setEdit(m.builtin ? { ...m, id: `map_${Date.now().toString(36)}`, name: `${m.name} (copy)`, builtin: false } : m); }}>
                  {m.builtin ? 'Edit copy' : 'Edit'}
                </Btn>
                <Btn small kind="ghost" onClick={() => downloadText(`${m.name}.json`, JSON.stringify({ name: m.name, trackWidth: m.trackWidth, difficulty: m.difficulty, points: m.points, widths: m.widths }, null, 1))}>
                  ⬇ JSON
                </Btn>
                {!m.builtin && (
                  <Btn
                    small
                    kind="danger"
                    onClick={async () => {
                      if (!confirm(`Delete “${m.name}”?`)) return;
                      await deleteCustomMap(m.id);
                      if (sel.ids.includes(m.id)) toggleSel(m.id);
                      await sh.refreshMaps();
                      toast('Map deleted.');
                    }}
                  >
                    Delete
                  </Btn>
                )}
              </div>
            </div>
          );
        })}
      </div>
      {showAI && (
        <Modal title="Make a map with AI" onClose={() => setShowAI(false)}>
          <AIMapMaker
            onUse={(d) => {
              setShowAI(false);
              setIsNew(true);
              setEdit(d);
            }}
            onSave={async (d) => {
              await saveCustomMap(d);
              await sh.refreshMaps();
              setShowAI(false);
              toast(`Saved “${d.name}”.`, 'good');
            }}
          />
        </Modal>
      )}
    </>
  );
}

/* ------------------------------------------------------------------ */
/* AI map maker: describe -> prompt -> paste JSON -> map              */
/* ------------------------------------------------------------------ */

export function AIMapMaker({ onUse, onSave }: { onUse: (d: MapDef) => void; onSave: (d: MapDef) => void }) {
  const [desc, setDesc] = useLocalState('ai-race.mapdesc', '');
  const [difficulty, setDifficulty] = useState(6);
  const [length, setLength] = useState(1800);
  const [width, setWidth] = useState(12);
  const [varW, setVarW] = useState(false);
  const [pasted, setPasted] = useState('');
  const [step, setStep] = useState<1 | 2>(1);
  const prompt = useMemo(
    () => buildMapPrompt({ description: desc, difficulty, lengthMeters: length, trackWidth: width, variableWidth: varW, carWidth: defaultSettings().car.width }),
    [desc, difficulty, length, width, varW],
  );
  const parsed = useMemo(() => {
    if (!pasted.trim()) return null;
    const j = extractJson(pasted);
    if (j.error) return { def: null as MapDef | null, errors: [j.error], warnings: [] as string[] };
    return parseMapJson(j.value, 'AI map');
  }, [pasted]);
  const track = useMemo(() => (parsed?.def ? Track.build(parsed.def, 3) : null), [parsed]);
  const thumb = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (thumb.current && track) drawThumb(thumb.current, track);
  }, [track]);

  return (
    <div className="col">
      <div className="seg">
        <button className={step === 1 ? 'on' : ''} onClick={() => setStep(1)}>
          1 · Describe → copy prompt
        </button>
        <button className={step === 2 ? 'on' : ''} onClick={() => setStep(2)}>
          2 · Paste the AI's JSON
        </button>
      </div>
      {step === 1 ? (
        <>
          <label className="f">
            Describe the track you want
            <textarea value={desc} onChange={(e) => setDesc(e.target.value)} placeholder="e.g. A fast circuit with a very long straight, a tight hairpin at the end, then a flowing chicane section and a final sweeping curve" />
          </label>
          <div className="grid g2">
            <label className="f">
              Difficulty: {difficulty}/10
              <input type="range" min={1} max={10} value={difficulty} onChange={(e) => setDifficulty(+e.target.value)} />
            </label>
            <label className="f">
              Length: ~{length} m
              <input type="range" min={500} max={4000} step={100} value={length} onChange={(e) => setLength(+e.target.value)} />
            </label>
            <label className="f">
              Road width: {width} m
              <input type="range" min={6} max={30} value={width} onChange={(e) => setWidth(+e.target.value)} />
            </label>
            <label className="chk">
              <input type="checkbox" checked={varW} onChange={(e) => setVarW(e.target.checked)} />
              Let the AI vary the road width
            </label>
          </div>
          <label className="f">
            Ready-made prompt (copy it into ChatGPT, Claude, Gemini…)
            <textarea className="mono" readOnly value={prompt} style={{ minHeight: 200, fontSize: 12 }} onFocus={(e) => e.currentTarget.select()} />
          </label>
          <div className="row">
            <Btn kind="primary" onClick={async () => toast((await copyText(prompt)) ? 'Prompt copied. Paste it into your AI.' : 'Copy failed: select the text and copy manually.', 'good')}>
              📋 Copy prompt
            </Btn>
            <Btn onClick={() => setStep(2)}>Next: paste the answer →</Btn>
          </div>
        </>
      ) : (
        <>
          <label className="f">
            Paste the AI's answer here (the whole chat reply is fine)
            <textarea className="mono" value={pasted} onChange={(e) => setPasted(e.target.value)} placeholder='{"name": "...", "trackWidth": 12, "points": [[0,0], ...]}' style={{ minHeight: 160, fontSize: 12 }} />
          </label>
          {parsed?.errors.map((e, i) => (
            <div key={i} className="msg err">
              {e}
            </div>
          ))}
          {parsed?.warnings.map((e, i) => (
            <div key={i} className="msg wr">
              {e}
            </div>
          ))}
          {parsed?.def && track && (
            <div className="grid g2">
              <canvas ref={thumb} className="thumb" style={{ height: 180 }} />
              <div className="col">
                <div className="msg ok">
                  <b>{parsed.def.name}</b> · {Math.round(track.length)} m · width {parsed.def.trackWidth} m · difficulty {parsed.def.difficulty}/10 · {parsed.def.points.length} points
                </div>
                <div className="row">
                  <Btn kind="primary" onClick={() => onSave(parsed.def!)}>
                    Save map
                  </Btn>
                  <Btn onClick={() => onUse(parsed.def!)}>Open in editor</Btn>
                </div>
                <small className="mut">If the AI made a mistake (overlap, too tight), copy the error above back to it and ask for a fix.</small>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Map editor                                                         */
/* ------------------------------------------------------------------ */

type Tool = 'draw' | 'move' | 'add' | 'del';

function MapEditor({ initial, isNew, onClose, onSaved, sh }: { initial: MapDef; isNew: boolean; onClose: () => void; onSaved: (d: MapDef) => void; sh: Shared }) {
  const [draft, setDraft] = useState<MapDef>(initial);
  const [tool, setTool] = useState<Tool>(initial.points.length < 4 ? 'draw' : 'move');
  const [mode, setMode] = useState<CamMode>('fit');
  const [stroke, setStroke] = useState<Pt[]>([]);
  const [showAI, setShowAI] = useState(false);
  const [scaleWidth, setScaleWidth] = useState(true);
  const [undo, setUndo] = useState<MapDef[]>([]);
  const [showLine, setShowLine] = useState(true);
  const stageRef = useRef<StageApi>(null);
  const dragIdx = useRef(-1);
  const strokeRef = useRef<Pt[]>([]);
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const toolRef = useRef(tool);
  toolRef.current = tool;

  const track = useMemo(() => (draft.points.length >= 4 ? Track.build(draft, 2) : null), [draft]);
  const ref = useMemo(() => (track && track.valid ? track.reference(defaultSettings().car, 0.9) : null), [track]);
  const bnd = useMemo(() => {
    if (track) return { minX: track.minX - 20, minY: track.minY - 20, maxX: track.maxX + 20, maxY: track.maxY + 20 };
    if (draft.points.length) {
      const b = bounds(draft.points);
      return { minX: b.minX - 60, minY: b.minY - 60, maxX: b.maxX + 60, maxY: b.maxY + 60 };
    }
    return { minX: 0, minY: 0, maxX: draft.world.width, maxY: draft.world.height };
  }, [track, draft.points, draft.world]);

  const commit = (d: MapDef, pushUndo = true) => {
    if (pushUndo) setUndo((u) => [...u.slice(-30), draftRef.current]);
    setDraft(d);
  };

  const pick = (wx: number, wy: number, zoom: number) => {
    const pts = draftRef.current.points;
    const r = nearestPoint(pts, wx, wy);
    return r.idx >= 0 && r.d * zoom < 26 ? r.idx : -1;
  };

  const pointer = {
    down: (wx: number, wy: number, _e: PointerEvent, cam: { zoom: number }) => {
      const t = toolRef.current;
      const d = draftRef.current;
      if (t === 'draw') {
        strokeRef.current = [[wx, wy]];
        setStroke([[wx, wy]]);
        return true;
      }
      const idx = pick(wx, wy, cam.zoom);
      if (t === 'move') {
        if (idx >= 0) {
          setUndo((u) => [...u.slice(-30), d]);
          dragIdx.current = idx;
          return true;
        }
        return false; // empty space: pan
      }
      if (t === 'del') {
        if (idx >= 0) {
          if (d.points.length <= 4) toast('A track needs at least 4 points.', 'warn');
          else {
            const pts = d.points.filter((_, i) => i !== idx);
            commit({ ...d, points: pts, widths: d.widths?.filter((_, i) => i !== idx) });
          }
          return true;
        }
        return false;
      }
      if (t === 'add') {
        if (d.points.length < 4) return false;
        const s = nearestSegment(d.points, wx, wy);
        if (s.d * cam.zoom < 60) {
          const pts = [...d.points];
          pts.splice(s.idx + 1, 0, [Math.round(wx * 10) / 10, Math.round(wy * 10) / 10]);
          const widths = d.widths ? [...d.widths] : undefined;
          widths?.splice(s.idx + 1, 0, (d.widths![s.idx] + d.widths![(s.idx + 1) % d.points.length]) / 2);
          commit({ ...d, points: pts, widths });
          dragIdx.current = s.idx + 1;
          return true;
        }
        return false;
      }
      return false;
    },
    move: (wx: number, wy: number) => {
      if (toolRef.current === 'draw' && strokeRef.current.length) {
        const last = strokeRef.current[strokeRef.current.length - 1];
        const z = stageRef.current?.cam().zoom ?? 1;
        if (Math.hypot(wx - last[0], wy - last[1]) * z > 3) {
          strokeRef.current.push([wx, wy]);
          setStroke([...strokeRef.current]);
        }
      } else if (dragIdx.current >= 0) {
        const d = draftRef.current;
        const pts = d.points.map((p, i) => (i === dragIdx.current ? ([Math.round(wx * 10) / 10, Math.round(wy * 10) / 10] as Pt) : p));
        setDraft({ ...d, points: pts });
      }
    },
    up: () => {
      if (toolRef.current === 'draw') {
        const s = strokeRef.current;
        strokeRef.current = [];
        setStroke([]);
        if (!s.length) return;
        const z = stageRef.current?.cam().zoom ?? 1;
        const scaled = s;
        const pts = strokeToPoints(scaled);
        if (!pts) return toast('Draw a longer loop around the map (a full circuit).', 'warn');
        commit({ ...draftRef.current, points: pts, widths: undefined });
        setTool('move');
        void z;
      }
      dragIdx.current = -1;
    },
  };

  const length = track ? track.length : 0;
  const errors = track ? track.errors : draft.points.length < 4 ? ['Draw a closed loop with your finger or mouse to start.'] : [];
  const warnings = track?.warnings ?? [];

  const resize = (k: number) => {
    const d = draftRef.current;
    if (d.points.length < 4) return;
    const pts = scalePts(d.points, k).map(([x, y]) => [Math.round(x * 10) / 10, Math.round(y * 10) / 10] as Pt);
    commit({
      ...d,
      points: pts,
      trackWidth: scaleWidth ? Math.max(4, Math.min(40, Math.round(d.trackWidth * k * 10) / 10)) : d.trackWidth,
      widths: d.widths?.map((w) => (scaleWidth ? w * k : w)),
    });
    setMode('fit');
  };

  const reverse = () => {
    const d = draftRef.current;
    commit({ ...d, points: [...d.points].reverse(), widths: d.widths ? [...d.widths].reverse() : undefined });
  };
  const rotateStart = (k: number) => {
    const d = draftRef.current;
    const n = d.points.length;
    const rot = <T,>(a: T[]) => a.map((_, i) => a[(i + k + n) % n]);
    commit({ ...d, points: rot(d.points), widths: d.widths ? rot(d.widths) : undefined });
  };

  const doSave = () => {
    const chk = parseMapJson({ ...draft, points: draft.points, widths: draft.widths }, draft.name);
    if (!chk.def) return toast(chk.errors[0] ?? 'Map is not valid.', 'bad');
    onSaved({ ...chk.def, id: draft.id, name: draft.name.trim() || 'My track', difficulty: draft.difficulty, builtin: false });
  };

  return (
    <>
      <Card
        title={isNew ? 'New map' : 'Edit map'}
        right={
          <>
            <Btn onClick={() => setShowAI(true)}>🤖 AI</Btn>
            <Btn kind="ghost" onClick={onClose}>
              Cancel
            </Btn>
            <Btn kind="primary" onClick={doSave} disabled={errors.length > 0}>
              Save map
            </Btn>
          </>
        }
      >
        <div className="grid g2">
          <label className="f">
            Name
            <input type="text" value={draft.name} maxLength={60} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
          </label>
          <label className="f">
            Difficulty: {draft.difficulty}/10 (used to order the curriculum)
            <input type="range" min={1} max={10} value={draft.difficulty} onChange={(e) => setDraft({ ...draft, difficulty: +e.target.value })} />
          </label>
        </div>
      </Card>

      <Card
        title="Canvas"
        right={<CamModeSwitch mode={mode} onChange={setMode} hasFollow={false} />}
      >
        <div className="row" style={{ marginBottom: 10 }}>
          <div className="seg">
            {(
              [
                ['draw', '✏️ Draw loop'],
                ['move', '✥ Move points'],
                ['add', '＋ Add point'],
                ['del', '🗑 Remove point'],
              ] as [Tool, string][]
            ).map(([t, l]) => (
              <button key={t} className={tool === t ? 'on' : ''} onClick={() => setTool(t)}>
                {l}
              </button>
            ))}
          </div>
          <Btn small disabled={!undo.length} onClick={() => { const u = [...undo]; const p = u.pop(); if (p) { setDraft(p); setUndo(u); } }}>
            ↶ Undo
          </Btn>
          <label className="chk">
            <input type="checkbox" checked={showLine} onChange={(e) => setShowLine(e.target.checked)} />
            Show ideal racing line
          </label>
        </div>
        <Stage
          ref={stageRef}
          bounds={bnd}
          mode={mode}
          onModeChange={setMode}
          height="min(62vh, 560px)"
          grid
          pointer={pointer}
          draw={(ctx, cam, w, h) => {
            if (track && track.valid) drawTrack(ctx, track, cam, w, h, { grid: true, line: showLine ? ref : null });
            else {
              // gentle preview while the track is not valid / not complete
              if (track) drawTrack(ctx, track, cam, w, h, { grid: true });
              else {
                const g = { n: 0 };
                void g;
                ctx.fillStyle = 'rgba(120,150,200,0.07)';
              }
              if (draft.points.length >= 2) drawPolyline(ctx, draft.points, cam, 'rgba(255,214,59,0.7)', true, 2);
            }
            if (stroke.length > 1) drawPolyline(ctx, stroke, cam, '#33e0a1', false, 3);
            // start arrow + handles
            if (draft.points.length >= 2) {
              const p0 = draft.points[0];
              const p1 = draft.points[1];
              const a = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
              drawCar(ctx, { x: p0[0], y: p0[1], th: a, length: 4.4, width: 1.85, color: '#33e0a1' }, cam);
            }
            if (tool !== 'draw') {
              const r = 7 / cam.zoom;
              draft.points.forEach((p, i) => {
                ctx.beginPath();
                ctx.arc(p[0], p[1], r, 0, 6.283);
                ctx.fillStyle = i === 0 ? '#33e0a1' : tool === 'del' ? '#ff6b6b' : '#ffd43b';
                ctx.fill();
                ctx.lineWidth = 1.5 / cam.zoom;
                ctx.strokeStyle = '#0a0e15';
                ctx.stroke();
              });
            }
          }}
        >
          {draft.points.length < 4 && (
            <div className="hud tl" style={{ right: 8, pointerEvents: 'none' }}>
              <div className="msg" style={{ background: 'rgba(10,14,21,.85)' }}>
                ✏️ Draw one closed loop with your finger or mouse. It becomes a smooth track you can fine-tune.
              </div>
            </div>
          )}
        </Stage>
        <div className="grid g3" style={{ marginTop: 10 }}>
          <label className="f">
            Road width: {draft.trackWidth} m
            <input type="range" min={5} max={40} step={0.5} value={draft.trackWidth} onChange={(e) => setDraft({ ...draft, trackWidth: +e.target.value, widths: undefined })} />
          </label>
          <div className="f">
            Map size · {Math.round(length)} m long
            <div className="row">
              <Btn small onClick={() => resize(0.8)}>
                − Smaller
              </Btn>
              <Btn small onClick={() => resize(1.25)}>
                ＋ Bigger
              </Btn>
              <label className="chk">
                <input type="checkbox" checked={scaleWidth} onChange={(e) => setScaleWidth(e.target.checked)} />
                scale road too
              </label>
            </div>
          </div>
          <div className="f">
            Start line &amp; direction
            <div className="row">
              <Btn small onClick={reverse}>⇄ Reverse</Btn>
              <Btn small onClick={() => rotateStart(-1)}>◀ Start</Btn>
              <Btn small onClick={() => rotateStart(1)}>Start ▶</Btn>
            </div>
          </div>
        </div>
        {errors.map((e, i) => (
          <div key={i} className="msg err" style={{ marginTop: 8 }}>
            {e}
          </div>
        ))}
        {warnings.map((e, i) => (
          <div key={i} className="msg wr" style={{ marginTop: 8 }}>
            {e}
          </div>
        ))}
        {track && track.valid && ref && (
          <p className="mut" style={{ marginTop: 8 }}>
            Length {Math.round(length)} m · points {draft.points.length} · ideal lap for the default car ≈ {fmtTime(ref.lapTime)}. Tip: on a phone, use two fingers to zoom and scroll, or switch to “Whole map”.
          </p>
        )}
      </Card>
      {showAI && (
        <Modal title="Make a map with AI" onClose={() => setShowAI(false)}>
          <AIMapMaker
            onUse={(d) => {
              setDraft({ ...d, id: draft.id });
              setShowAI(false);
              setTool('move');
              setMode('fit');
            }}
            onSave={async (d) => {
              setDraft({ ...d, id: draft.id });
              setShowAI(false);
              setTool('move');
              setMode('fit');
            }}
          />
        </Modal>
      )}
    </>
  );
}
