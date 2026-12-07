import { useState } from 'react';
import type { Shared } from '../App';
import { BUILTIN_MAPS, copyText, deleteBrain, downloadText, readFileText, renameBrain, saveBrain } from '../store/library';
import { parseBrain, type BrainFile } from '../rl/brain';
import { extractJson } from '../ai/prompts';
import { Btn, Card, toast } from '../ui/common';
import { useEngine } from '../ui/hooks';
import { fmtTime } from '../core/util';

export function BrainsPage({ sh }: { sh: Shared }) {
  const eng = useEngine();
  const [paste, setPaste] = useState('');
  const mapName = (id: string) => [...BUILTIN_MAPS, ...sh.maps].find((m) => m.id === id)?.name ?? id;

  const importFiles = async (files: FileList | null) => {
    for (const f of Array.from(files ?? [])) {
      try {
        const c = parseBrain(JSON.parse(await readFileText(f)));
        if (!c.brain) toast(`${f.name}: ${c.errors[0]}`, 'bad');
        else {
          await saveBrain(c.brain);
          toast(`Imported “${c.brain.name}”.`, 'good');
        }
      } catch {
        toast(`${f.name}: not a valid JSON file`, 'bad');
      }
    }
    await sh.refreshBrains();
  };

  const exportBrain = (b: BrainFile) => downloadText(`${b.name}.brain.json`, JSON.stringify(b));

  return (
    <>
      <Card
        title="Brain library"
        right={
          <label className="btn" style={{ display: 'inline-flex', alignItems: 'center' }}>
            Import brain file
            <input type="file" accept=".json,application/json" multiple hidden onChange={(e) => { void importFiles(e.target.files); e.target.value = ''; }} />
          </label>
        }
      >
        <p className="mut">
          Brains are saved in this browser. Export one as a file to share it or move it to another device, import brains from friends, race them in the Arena, or keep training them.
          The brain named “Auto-saved best of this run” is updated automatically whenever training finds a better one, so a sudden close never loses your best driver.
        </p>
        <div className="row" style={{ alignItems: 'stretch' }}>
          <textarea className="mono" style={{ flex: 1, minHeight: 56, fontSize: 12 }} value={paste} onChange={(e) => setPaste(e.target.value)} placeholder="…or paste brain JSON here" />
          <Btn
            onClick={async () => {
              const j = extractJson(paste);
              if (j.error) return toast(j.error, 'bad');
              const c = parseBrain(j.value);
              if (!c.brain) return toast(c.errors[0], 'bad');
              await saveBrain(c.brain);
              await sh.refreshBrains();
              setPaste('');
              toast(`Imported “${c.brain.name}”.`, 'good');
            }}
          >
            Import pasted
          </Btn>
        </div>
      </Card>

      {!sh.brains.length && <div className="msg">No saved brains yet. Start training and the best brain is saved automatically, or import one.</div>}

      <div className="grid g-auto" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))' }}>
        {sh.brains.map((b) => {
          const recs = Object.entries(b.meta.records ?? {}).sort((a, c) => (a[1] as number) - (c[1] as number));
          return (
            <Card key={b.id} title={b.name}>
              <dl className="kv">
                <dt>Created</dt>
                <dd>{new Date(b.created).toLocaleString()}</dd>
                <dt>Training</dt>
                <dd>
                  {(b.meta.steps / 1e6).toFixed(2)}M steps · {b.meta.iterations} updates
                </dd>
                <dt>Network</dt>
                <dd>{b.hidden.join('×')} (actor + critic)</dd>
                <dt>Sensors</dt>
                <dd>{b.sensors.angles?.length ?? b.sensors.count} rays, range {b.sensors.range} m</dd>
                <dt>Car</dt>
                <dd>
                  {b.car.mass} kg · {Math.round(b.car.power / 745.7)} hp · grip {b.car.mu}
                </dd>
                <dt>Exam score</dt>
                <dd>{b.meta.score ? b.meta.score.toFixed(2) : '–'}</dd>
              </dl>
              {recs.length > 0 && (
                <small className="mut">
                  Records: {recs.slice(0, 4).map(([id, t]) => `${mapName(id)} ${fmtTime(t as number)}`).join(' · ')}
                </small>
              )}
              <div className="row" style={{ marginTop: 10 }}>
                <Btn small kind="primary" onClick={() => { sh.setArenaQueue({ brains: [b] }); sh.go('arena'); }}>
                  🏁 Arena / test speed
                </Btn>
                <Btn
                  small
                  disabled={eng.status !== 'idle'}
                  title={eng.status !== 'idle' ? 'Stop the current run first' : 'Start a new run initialised from this brain'}
                  onClick={async () => {
                    sh.go('train');
                    await eng.startFromBrain(b);
                  }}
                >
                  🧠 Keep training
                </Btn>
                <Btn small onClick={() => exportBrain(b)}>
                  ⬇ Export
                </Btn>
                <Btn small onClick={async () => toast((await copyText(JSON.stringify(b))) ? 'Brain JSON copied.' : 'Copy failed.', 'good')}>
                  📋 Copy
                </Btn>
                <Btn
                  small
                  kind="ghost"
                  onClick={async () => {
                    const n = prompt('New name', b.name);
                    if (n && n.trim()) {
                      await renameBrain(b.id, n.trim());
                      await sh.refreshBrains();
                    }
                  }}
                >
                  Rename
                </Btn>
                <Btn
                  small
                  kind="danger"
                  onClick={async () => {
                    if (!confirm(`Delete brain “${b.name}”? This cannot be undone.`)) return;
                    await deleteBrain(b.id);
                    await sh.refreshBrains();
                    toast('Brain deleted.');
                  }}
                >
                  Delete
                </Btn>
              </div>
            </Card>
          );
        })}
      </div>
      {sh.brains.length > 1 && (
        <div>
          <Btn
            kind="danger"
            small
            onClick={async () => {
              if (!confirm(`Delete all ${sh.brains.length} brains?`)) return;
              for (const b of sh.brains) await deleteBrain(b.id);
              await sh.refreshBrains();
            }}
          >
            Delete all brains
          </Btn>
        </div>
      )}
    </>
  );
}
