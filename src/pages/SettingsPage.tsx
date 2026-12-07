import { useEffect, useMemo, useRef, useState } from 'react';
import type { Shared } from '../App';
import {
  SETTING_BOOLS,
  SETTING_ENUMS,
  SETTING_SPECS,
  defaultSettings,
  getSetting,
  makeAngles,
  mergeSettings,
  resolveAngles,
  setSetting,
  type Settings,
} from '../core/settings';
import { buildSettingsPrompt, extractJson } from '../ai/prompts';
import { copyText, downloadText, readFileText } from '../store/library';
import { Btn, Card, NumberField, toast } from '../ui/common';
import { useEngine } from '../ui/hooks';
import { deepClone } from '../core/util';

const LABELS: Record<string, string> = {
  'env.crashMode': 'Crash handling in training',
  'train.mode': 'Learning method',
  'sensors.imu': 'IMU inputs (speed, slip, accelerations)',
  'sensors.lane': 'Lane inputs (offset & heading to the road)',
  'sensors.lookahead': 'Road look-ahead (upcoming points & curvature)',
  'sensors.lookFar': 'Long-range pace notes (corners 100-200 m ahead, safe speed)',
  'sensors.detectCars': 'Sensors detect other cars',
  'env.carCollisions': 'Cars collide in training (off = ghost)',
  'reward.coachFade': 'Fade coach rewards as the car improves',
  'ppo.adaptiveLR': 'Adaptive learning rate (KL controlled)',
  'train.curriculum': 'Curriculum (easy → hard maps)',
};
const ENUM_LABELS: Record<string, Record<string, string>> = {
  'env.crashMode': { terminate: 'Crash ends the episode', soft: 'Soft: bounce and keep damage score' },
  'train.mode': { ppo: 'PPO (deep RL)', es: 'Evolution strategies', hybrid: 'Hybrid (ES warm-up → PPO)' },
};

const PRESETS: { name: string; desc: string; patch: any }[] = [
  { name: 'Balanced', desc: 'Defaults tuned for steady learning.', patch: {} },
  {
    name: 'Fast laps',
    desc: 'Higher reference pace and lap bonuses; accepts a little more risk.',
    patch: { reward: { aggression: 0.98, lapTime: 14, time: 0.08, crash: 8, pace: 0.9 } },
  },
  {
    name: 'Safe & steady',
    desc: 'Cautious pace with strong wall and stability penalties.',
    patch: { reward: { aggression: 0.8, crash: 16, clearance: 1.0, stability: 1.0, smooth: 0.6, danger: 1.8 } },
  },
  {
    name: 'Grippy race car',
    desc: 'More grip, downforce and power: higher speeds, harder to control.',
    patch: { car: { mu: 1.6, downforce: 1.6, power: 300000, engineForce: 11000, brakeForce: 17000, maxSpeed: 95 } },
  },
  {
    name: 'Slippery & tricky',
    desc: 'Low grip: forces the AI to learn braking and smooth steering.',
    patch: { car: { mu: 0.75, downforce: 0.2 } },
  },
];

export function SettingsPage({ sh }: { sh: Shared }) {
  const eng = useEngine();
  const [draft, setDraft] = useState<Settings>(() => deepClone(eng.settings));
  const [dirty, setDirty] = useState(false);
  const [angText, setAngText] = useState('');
  const [req, setReq] = useState('');
  const [pasted, setPasted] = useState('');
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const baseline = useRef(eng.settings);

  useEffect(() => {
    if (!dirty) setDraft(deepClone(eng.settings));
    baseline.current = eng.settings;
  }, [eng.settings, eng.version]);

  useEffect(() => setAngText(resolveAngles(draft.sensors).join(', ')), [draft.sensors.count, draft.sensors.angles]);

  const change = (fn: (s: Settings) => void) => {
    const n = deepClone(draft);
    fn(n);
    setDraft(n);
    setDirty(true);
  };

  const groups = useMemo(() => {
    const g: Record<string, typeof SETTING_SPECS> = {};
    for (const s of SETTING_SPECS) (g[s.group] ??= []).push(s);
    return g;
  }, []);

  const apply = async (s = draft) => {
    const needsFresh = eng.needsFresh(s);
    const msg = await eng.setSettings(s);
    setDirty(false);
    if (msg || needsFresh) toast('Saved. Sensor or network changes apply to the next fresh run (stop and start a new run).', 'warn');
    else toast(eng.trainer ? 'Applied to the running training (cars restart on their next episode).' : 'Settings saved.', 'good');
  };

  const mergeAI = useMemo(() => {
    if (!pasted.trim()) return null;
    const j = extractJson(pasted);
    if (j.error) return { error: j.error } as any;
    return mergeSettings(draft, j.value);
  }, [pasted, draft]);

  const setAngles = (txt: string) => {
    setAngText(txt);
    const nums = txt
      .split(/[\s,;]+/)
      .filter(Boolean)
      .map(Number);
    if (nums.length >= 7 && nums.length <= 41 && nums.every((x) => isFinite(x))) {
      change((s) => {
        s.sensors.angles = nums.map((x) => Math.max(-180, Math.min(180, x)));
        s.sensors.count = nums.length;
      });
    }
  };

  const prompt = useMemo(() => buildSettingsPrompt(req, draft), [req, draft]);

  return (
    <>
      <Card
        title="Car & training settings"
        right={
          <>
            {dirty && <span className="warn">unsaved changes</span>}
            <Btn onClick={() => { setDraft(defaultSettings()); setDirty(true); }}>Reset to defaults</Btn>
            <Btn kind="primary" disabled={!dirty} onClick={() => apply()}>
              Apply
            </Btn>
          </>
        }
      >
        <p className="mut">
          Everything about the car, sensors, reward judge and learning algorithm can be edited here, by hand or by an AI (see below). Most changes apply immediately to a running training; changing sensors or the network size needs a fresh run.
        </p>
        <div className="row">
          {PRESETS.map((p) => (
            <button
              key={p.name}
              className="chip"
              title={p.desc}
              onClick={() => {
                const base = p.name === 'Balanced' ? defaultSettings() : mergeSettings(draft, p.patch).settings;
                setDraft(base);
                setDirty(true);
                toast(`${p.name}: ${p.desc}`);
              }}
            >
              {p.name}
            </button>
          ))}
        </div>
      </Card>

      <div className="col">
        {Object.entries(groups).map(([name, specs]) => (
          <details key={name} className="grp" open={open[name] ?? name === 'Car physics'} onToggle={(e) => setOpen({ ...open, [name]: (e.target as HTMLDetailsElement).open })}>
            <summary>{name}</summary>
            <div style={{ paddingBottom: 8 }}>
              {specs.map((sp) => {
                const v = getSetting(draft, sp.path) as number;
                return (
                  <div className="setting" key={sp.path}>
                    <div>
                      <div className="nm">{sp.label}</div>
                      <div className="ds">{sp.desc}</div>
                    </div>
                    <div>
                      <input
                        type="range"
                        min={sp.min}
                        max={sp.max}
                        step={sp.step}
                        value={v}
                        onChange={(e) => change((s) => setSetting(s, sp.path, sp.int ? Math.round(+e.target.value) : +e.target.value))}
                      />
                    </div>
                    <NumberField value={v} min={sp.min} max={sp.max} step={sp.step} onChange={(x) => change((s) => setSetting(s, sp.path, sp.int ? Math.round(x) : x))} />
                  </div>
                );
              })}
              {name === 'Training' && (
                <>
                  {Object.entries(SETTING_ENUMS).filter(([p]) => p.startsWith('train.')).map(([p, opts]) => (
                    <div className="setting" key={p}>
                      <div className="nm">{LABELS[p]}</div>
                      <div />
                      <select style={{ width: 'auto' }} value={getSetting(draft, p)} onChange={(e) => change((s) => setSetting(s, p, e.target.value))}>
                        {opts.map((o) => (
                          <option key={o} value={o}>
                            {ENUM_LABELS[p]?.[o] ?? o}
                          </option>
                        ))}
                      </select>
                    </div>
                  ))}
                  <Toggle path="train.curriculum" draft={draft} change={change} />
                </>
              )}
              {name === 'Environment' && (
                <>
                  <div className="setting">
                    <div className="nm">{LABELS['env.crashMode']}</div>
                    <div />
                    <select style={{ width: 'auto' }} value={draft.env.crashMode} onChange={(e) => change((s) => (s.env.crashMode = e.target.value as any))}>
                      {SETTING_ENUMS['env.crashMode'].map((o) => (
                        <option key={o} value={o}>
                          {ENUM_LABELS['env.crashMode'][o]}
                        </option>
                      ))}
                    </select>
                  </div>
                  <Toggle path="env.carCollisions" draft={draft} change={change} />
                </>
              )}
              {name === 'Sensors' && (
                <>
                  <Toggle path="sensors.imu" draft={draft} change={change} />
                  <Toggle path="sensors.lane" draft={draft} change={change} />
                  <Toggle path="sensors.lookahead" draft={draft} change={change} />
                  <Toggle path="sensors.lookFar" draft={draft} change={change} />
                  <Toggle path="sensors.detectCars" draft={draft} change={change} />
                  <div style={{ padding: '10px 0' }}>
                    <div className="nm">Distance sensor angles (degrees, 0 = straight ahead, + = left)</div>
                    <input type="text" value={angText} onChange={(e) => setAngles(e.target.value)} style={{ marginTop: 6 }} />
                    <div className="row" style={{ marginTop: 6 }}>
                      <Btn small onClick={() => change((s) => { delete s.sensors.angles; })}>Auto layout for count</Btn>
                      <Btn small onClick={() => change((s) => { s.sensors.angles = [-90, -60, -35, -15, 0, 15, 35, 60, 90, 180, -150, 150].sort((a, b) => a - b); s.sensors.count = 12; })}>
                        Wide 12
                      </Btn>
                      <Btn small onClick={() => change((s) => { s.sensors.angles = makeAngles(21); s.sensors.count = 21; })}>
                        Dense 21
                      </Btn>
                    </div>
                    <SensorPreview angles={resolveAngles(draft.sensors)} />
                    <small className="mut">
                      {resolveAngles(draft.sensors).length} distance sensors + speed/slip/IMU + lane + look-ahead = {draft.sensors.count ? '' : ''}
                      {resolveAngles(draft.sensors).length + (draft.sensors.imu ? 6 : 0) + 2 + (draft.sensors.lane ? 4 : 0) + (draft.sensors.lookahead ? 10 : 0) + (draft.sensors.lookFar ? 8 : 0)} network inputs.
                    </small>
                  </div>
                </>
              )}
              {name === 'Reward judge' && (
                <>
                  <Toggle path="reward.coachFade" draft={draft} change={change} />
                  <small className="mut">Delete a reward by setting its weight to 0.</small>
                </>
              )}
              {name === 'PPO' && <Toggle path="ppo.adaptiveLR" draft={draft} change={change} />}
              {name === 'Car physics' && (
                <small className="mut">Car length/width: {draft.car.length} × {draft.car.width} m. Wheelbase {(draft.car.a + draft.car.b).toFixed(1)} m.</small>
              )}
            </div>
          </details>
        ))}
        <details className="grp">
          <summary>Network</summary>
          <div className="setting">
            <div>
              <div className="nm">Hidden layers</div>
              <div className="ds">Comma separated sizes, e.g. 128,128 (1–5 layers). Needs a fresh run.</div>
            </div>
            <div />
            <input type="text" style={{ width: 150 }} value={draft.net.hidden.join(',')} onChange={(e) => {
              const arr = e.target.value.split(/[ ,]+/).filter(Boolean).map((x) => Math.round(+x));
              if (arr.length >= 1 && arr.length <= 5 && arr.every((x) => x >= 8 && x <= 1024)) change((s) => (s.net.hidden = arr));
            }} />
          </div>
        </details>
      </div>

      <Card title="🤖 Let an AI edit the settings">
        <p className="mut">Tell an AI what you want ("make the car faster but safer", "more grip, harder to spin"). Copy the prompt, paste it into ChatGPT/Claude/Gemini, then paste its JSON answer back here.</p>
        <label className="f">
          What do you want to change?
          <textarea value={req} onChange={(e) => setReq(e.target.value)} placeholder="e.g. Make it a light, grippy car with strong brakes and train it to take risks on corners" />
        </label>
        <div className="row" style={{ margin: '10px 0' }}>
          <Btn kind="primary" onClick={async () => toast((await copyText(prompt)) ? 'Prompt copied. Paste it into your AI.' : 'Copy failed: select the text manually.', 'good')}>
            📋 Copy prompt
          </Btn>
          <small className="mut">{prompt.length.toLocaleString()} characters, includes every setting with its range and your current values.</small>
        </div>
        <details className="grp" style={{ marginBottom: 10 }}>
          <summary>Show prompt</summary>
          <textarea className="mono" readOnly value={prompt} style={{ minHeight: 220, fontSize: 11.5, marginBottom: 10 }} />
        </details>
        <label className="f">
          Paste the AI's JSON here
          <textarea className="mono" value={pasted} onChange={(e) => setPasted(e.target.value)} style={{ fontSize: 12 }} placeholder='{"car": {"mu": 1.4}, "reward": {"aggression": 0.95}}' />
        </label>
        {mergeAI?.error && <div className="msg err" style={{ marginTop: 8 }}>{mergeAI.error}</div>}
        {mergeAI && !mergeAI.error && (
          <div className="col" style={{ marginTop: 8 }}>
            {mergeAI.changes.length === 0 && <div className="msg wr">No valid changes found in that JSON.</div>}
            {mergeAI.changes.length > 0 && (
              <div className="msg ok">
                <b>{mergeAI.changes.length} change(s):</b>
                <div className="scroll-x">
                  <table className="t">
                    <tbody>
                      {mergeAI.changes.map((c: any) => (
                        <tr key={c.path}>
                          <td>{c.path}</td>
                          <td className="mut">{JSON.stringify(c.from)}</td>
                          <td>→</td>
                          <td className="good">{JSON.stringify(c.to)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
            {mergeAI.warnings.map((w: string, i: number) => (
              <div key={i} className="msg wr">
                {w}
              </div>
            ))}
            <div className="row">
              <Btn
                kind="primary"
                disabled={!mergeAI.changes.length}
                onClick={() => {
                  setDraft(mergeAI.settings);
                  setDirty(true);
                  setPasted('');
                  toast('Changes loaded. Press Apply to use them.', 'good');
                }}
              >
                Load these changes
              </Btn>
              <Btn
                disabled={!mergeAI.changes.length}
                onClick={async () => {
                  setPasted('');
                  await apply(mergeAI.settings);
                  setDraft(mergeAI.settings);
                }}
              >
                Load &amp; apply now
              </Btn>
            </div>
          </div>
        )}
      </Card>

      <Card title="Import / export settings">
        <div className="row">
          <Btn onClick={() => downloadText('ai-race-settings.json', JSON.stringify(draft, null, 1))}>⬇ Export settings</Btn>
          <label className="btn" style={{ display: 'inline-flex', alignItems: 'center' }}>
            Import settings file
            <input
              type="file"
              accept=".json,application/json"
              hidden
              onChange={async (e) => {
                const f = e.target.files?.[0];
                e.target.value = '';
                if (!f) return;
                try {
                  const j = extractJson(await readFileText(f));
                  if (j.error) return toast(j.error, 'bad');
                  const m = mergeSettings(draft, j.value);
                  setDraft(m.settings);
                  setDirty(true);
                  toast(`Loaded ${m.changes.length} changes. Press Apply.`, 'good');
                } catch (err: any) {
                  toast(String(err?.message || err), 'bad');
                }
              }}
            />
          </label>
        </div>
      </Card>
      <span hidden>{sh.maps.length}</span>
    </>
  );
}

function Toggle({ path, draft, change }: { path: string; draft: Settings; change: (fn: (s: Settings) => void) => void }) {
  void SETTING_BOOLS;
  return (
    <div className="setting">
      <div className="nm">{LABELS[path] ?? path}</div>
      <div />
      <label className="chk">
        <input type="checkbox" checked={!!getSetting(draft, path)} onChange={(e) => change((s) => setSetting(s, path, e.target.checked))} />
        {getSetting(draft, path) ? 'On' : 'Off'}
      </label>
    </div>
  );
}

function SensorPreview({ angles }: { angles: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = c.clientWidth || 300;
    const h = 150;
    c.width = w * dpr;
    c.height = h * dpr;
    const ctx = c.getContext('2d')!;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0c1220';
    ctx.fillRect(0, 0, w, h);
    const cx = w / 2;
    const cy = h / 2;
    const R = Math.min(w, h) / 2 - 8;
    ctx.strokeStyle = 'rgba(120,150,200,0.2)';
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, 6.283);
    ctx.stroke();
    angles.forEach((a) => {
      const r = (a * Math.PI) / 180;
      // 0 deg = up in the preview
      ctx.strokeStyle = Math.abs(a) > 100 ? 'rgba(255,107,107,0.8)' : 'rgba(77,171,247,0.85)';
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx - Math.sin(r) * R, cy - Math.cos(r) * R);
      ctx.stroke();
    });
    ctx.fillStyle = '#33e0a1';
    ctx.fillRect(cx - 7, cy - 14, 14, 28);
  }, [angles]);
  return <canvas ref={ref} style={{ width: '100%', height: 150, borderRadius: 10, margin: '8px 0', display: 'block' }} />;
}
