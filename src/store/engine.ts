import { defaultSettings, mergeSettings, obsDimFor, type Settings } from '../core/settings';
import { deepClone } from '../core/util';
import type { MapDef } from '../core/track';
import { LocalPool, Trainer, type Checkpoint, type EvalSummary, type IterReport, type WorkerPool } from '../rl/trainer';
import { WebWorkerPool } from '../rl/pool';
import { brainFromTrainer, type BrainFile } from '../rl/brain';
import { checksumF32, b64ToF32 } from '../core/util';
import { dbGet, dbPut, dbDel, lsGet, lsSet } from './db';
import { BUILTIN_MAPS, saveBrain } from './library';

export type EngineStatus = 'idle' | 'starting' | 'running' | 'paused' | 'stopping';

interface SavedWrapper {
  seq: number;
  savedAt: number;
  settings: Settings;
  choice: { mode: 'curriculum' | 'manual'; ids: string[] };
  cp: Checkpoint;
}

export interface SaveInfo {
  at: number;
  it: number;
  ok: boolean;
  persistent: boolean;
}

export interface Interrupted {
  it: number;
  steps: number;
  savedAt: number;
  hidden: number[];
  dirty: boolean;
}

export interface LogLine {
  t: number;
  kind: 'info' | 'good' | 'warn' | 'bad';
  text: string;
}

type Listener = () => void;

export class Engine {
  status: EngineStatus = 'idle';
  settings: Settings = defaultSettings();
  customMaps: MapDef[] = [];
  choice: { mode: 'curriculum' | 'manual'; ids: string[] } = { mode: 'curriculum', ids: [] };
  trainer: Trainer | null = null;
  pool: WorkerPool | null = null;
  poolKind: 'workers' | 'main' | '' = '';
  last: IterReport | null = null;
  lastEval: EvalSummary | null = null;
  bestEverLap: Record<string, number> = {};
  log: LogLine[] = [];
  saveInfo: SaveInfo | null = null;
  interrupted: Interrupted | null = null;
  error = '';
  version = 0;
  workerCount = 0;
  private listeners = new Set<Listener>();
  private seq = 0;
  private lastSaveAt = 0;
  private saving = false;
  private lastEmit = 0;
  private runId = 0;
  private sessionStart = 0;

  constructor() {
    this.settings = lsGet<Settings | null>('ai-race.settings', null) ? mergeSettings(defaultSettings(), lsGet('ai-race.settings', {})).settings : defaultSettings();
    const ch = lsGet<{ mode: 'curriculum' | 'manual'; ids: string[] } | null>('ai-race.choice', null);
    if (ch) this.choice = ch;
    if (typeof window !== 'undefined') {
      const flush = () => {
        if (this.trainer && this.status !== 'idle') void this.saveNow('background');
      };
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden') flush();
      });
      window.addEventListener('pagehide', flush);
      window.addEventListener('beforeunload', flush);
    }
  }

  /* ---------------- subscription ---------------- */

  subscribe = (fn: Listener) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };
  getVersion = () => this.version;
  private emit(force = true) {
    const now = performance.now();
    if (!force && now - this.lastEmit < 180) return;
    this.lastEmit = now;
    this.version++;
    for (const l of this.listeners) l();
  }
  private note(kind: LogLine['kind'], text: string) {
    this.log.push({ t: Date.now(), kind, text });
    if (this.log.length > 120) this.log.splice(0, this.log.length - 120);
  }

  /* ---------------- catalogue / settings ---------------- */

  catalogue(): MapDef[] {
    return [...BUILTIN_MAPS, ...this.customMaps];
  }
  setCustomMaps(m: MapDef[]) {
    this.customMaps = m;
    this.trainer?.setMaps(this.catalogue());
    this.emit();
  }
  setChoice(c: { mode: 'curriculum' | 'manual'; ids: string[] }) {
    this.choice = c;
    lsSet('ai-race.choice', c);
    if (this.trainer) this.trainer.choice = c;
    this.emit();
  }

  /** Returns an error message if the change needs a fresh run. */
  async setSettings(s: Settings): Promise<string> {
    this.settings = deepClone(s);
    lsSet('ai-race.settings', this.settings);
    let msg = '';
    if (this.trainer) {
      try {
        await this.trainer.updateSettings(this.settings);
      } catch (e: any) {
        msg = String(e?.message || e);
      }
    }
    this.emit();
    return msg;
  }

  needsFresh(s: Settings): boolean {
    if (!this.trainer) return false;
    return obsDimFor(s.sensors) !== this.trainer.lay.obsDim || JSON.stringify(s.net.hidden) !== JSON.stringify(this.trainer.lay.hidden);
  }

  /* ---------------- crash / sudden close recovery ---------------- */

  async checkInterrupted() {
    const [a, b] = await Promise.all([dbGet<SavedWrapper>('checkpoints', 'A'), dbGet<SavedWrapper>('checkpoints', 'B')]);
    const w = [a, b].filter((x): x is SavedWrapper => !!x && !!x.cp).sort((x, y) => y.seq - x.seq)[0];
    const sess = await dbGet<{ dirty: boolean }>('kv', 'session');
    if (w) {
      this.seq = Math.max(this.seq, w.seq);
      this.interrupted = { it: w.cp.it, steps: w.cp.steps, savedAt: w.savedAt, hidden: w.cp.hidden, dirty: !!sess?.dirty };
    } else this.interrupted = null;
    this.emit();
  }

  private async readValidSlots(): Promise<SavedWrapper[]> {
    const [a, b] = await Promise.all([dbGet<SavedWrapper>('checkpoints', 'A'), dbGet<SavedWrapper>('checkpoints', 'B')]);
    const ok: SavedWrapper[] = [];
    for (const w of [a, b]) {
      if (!w || !w.cp) continue;
      try {
        const th = b64ToF32(w.cp.theta);
        if (checksumF32(th) === w.cp.thetaSum) ok.push(w);
      } catch {
        /* corrupt slot is ignored */
      }
    }
    return ok.sort((x, y) => y.seq - x.seq);
  }

  async discardSaved() {
    await Promise.all([dbDel('checkpoints', 'A'), dbDel('checkpoints', 'B'), dbPut('kv', 'session', { dirty: false })]);
    this.interrupted = null;
    this.saveInfo = null;
    this.emit();
  }

  /** Two-slot ping-pong write: the older slot is overwritten, so a crash can never destroy the last good save. */
  async saveNow(reason = 'autosave'): Promise<boolean> {
    const tr = this.trainer;
    if (!tr || this.saving) return false;
    this.saving = true;
    try {
      this.seq++;
      const w: SavedWrapper = { seq: this.seq, savedAt: Date.now(), settings: this.settings, choice: this.choice, cp: tr.snapshot() };
      const ok = await dbPut('checkpoints', this.seq % 2 === 0 ? 'A' : 'B', w);
      this.saveInfo = { at: Date.now(), it: tr.it, ok, persistent: ok };
      this.lastSaveAt = performance.now();
      if (reason === 'manual') this.note('good', `Saved checkpoint at update ${tr.it}.`);
      return ok;
    } catch (e: any) {
      this.note('warn', `Save failed: ${e?.message || e}`);
      return false;
    } finally {
      this.saving = false;
      this.emit(false);
    }
  }

  /* ---------------- lifecycle ---------------- */

  private makePool(): WorkerPool {
    const s = this.settings;
    const cores = Math.max(1, navigator.hardwareConcurrency || 2);
    let n = s.train.workers > 0 ? s.train.workers : Math.max(1, Math.min(cores - 1, 6));
    n = Math.max(1, Math.min(n, 32));
    this.workerCount = n;
    try {
      const p = new WebWorkerPool(n, Date.now() & 0xffff);
      this.poolKind = 'workers';
      return p;
    } catch (e) {
      this.poolKind = 'main';
      this.workerCount = 1;
      this.note('warn', 'Web Workers unavailable: training on the main thread (slower).');
      return new LocalPool(1, Date.now() & 0xffff);
    }
  }

  async start(resume: boolean, from?: BrainFile) {
    if (this.status !== 'idle') return;
    this.status = 'starting';
    this.error = '';
    this.emit();
    try {
      let wrapper: SavedWrapper | null = null;
      if (resume) {
        const slots = await this.readValidSlots();
        wrapper = slots[0] ?? null;
        if (!wrapper) this.note('warn', 'No valid saved run found; starting fresh.');
        else {
          this.settings = deepClone(wrapper.settings);
          lsSet('ai-race.settings', this.settings);
          this.choice = wrapper.choice;
        }
      } else {
        await this.discardSaved();
      }
      this.pool = this.makePool();
      const tr = new Trainer(this.pool, this.settings, this.catalogue(), Date.now() & 0xffff);
      tr.choice = this.choice;
      if (wrapper) {
        try {
          tr.restore(wrapper.cp);
          this.note('good', `Resumed from update ${wrapper.cp.it} (${(wrapper.cp.steps / 1e6).toFixed(2)}M steps).`);
        } catch (e: any) {
          this.note('bad', `Saved run could not be restored (${e?.message}); starting fresh.`);
        }
      }
      if (from && !wrapper) {
        try {
          tr.loadBrain(b64ToF32(from.theta), from.norm);
          this.note('good', `Fine-tuning from brain “${from.name}”.`);
        } catch (e: any) {
          this.note('bad', `Could not load brain: ${e?.message || e}`);
        }
      }
      await tr.init();
      this.trainer = tr;
      this.last = null;
      this.lastEval = null;
      this.sessionStart = performance.now();
      this.lastSaveAt = performance.now();
      await dbPut('kv', 'session', { dirty: true, at: Date.now() });
      this.interrupted = null;
      this.status = 'running';
      this.note('info', `Training started: ${this.workerCount} worker${this.workerCount > 1 ? 's' : ''}, mode ${this.settings.train.mode.toUpperCase()}, ${tr.lay.total.toLocaleString()} parameters.`);
      this.emit();
      void this.loop(++this.runId);
    } catch (e: any) {
      this.error = String(e?.message || e);
      this.status = 'idle';
      this.pool?.terminate();
      this.pool = null;
      this.emit();
    }
  }

  /** Fresh run initialised from a saved brain: adopts its sensors, network and car. */
  async startFromBrain(b: BrainFile) {
    if (this.status !== 'idle') return;
    const s = deepClone(this.settings);
    s.sensors = { ...s.sensors, lookFar: false, ...b.sensors };
    s.net.hidden = [...b.hidden];
    s.car = { ...b.car };
    this.settings = s;
    lsSet('ai-race.settings', s);
    await this.start(false, b);
  }

  pause() {
    if (this.status === 'running') {
      this.status = 'paused';
      void this.saveNow('manual');
      this.emit();
    }
  }
  resume() {
    if (this.status === 'paused') {
      this.status = 'running';
      this.emit();
      void this.loop(++this.runId);
    }
  }

  /** Stop and keep everything (the trainer stays inspectable). */
  async stop() {
    if (this.status === 'idle') return;
    this.status = 'stopping';
    this.emit();
    this.runId++;
    await new Promise((r) => setTimeout(r, 30));
    await this.saveNow('manual');
    await dbPut('kv', 'session', { dirty: false, at: Date.now() });
    this.pool?.terminate();
    this.pool = null;
    this.status = 'idle';
    this.note('info', 'Training stopped. Progress is saved; press Resume run to continue later.');
    await this.checkInterrupted();
    this.emit();
  }

  private async loop(id: number) {
    const tr = this.trainer;
    if (!tr) return;
    let fails = 0;
    while (this.status === 'running' && id === this.runId) {
      try {
        const s = tr.s;
        const useES = s.train.mode === 'es' || (s.train.mode === 'hybrid' && tr.it < s.es.warmIterations);
        const rep = useES ? await tr.iterateES() : await tr.iteratePPO();
        if (id !== this.runId) return;
        this.last = rep;
        fails = 0;
        if (rep.note && rep.note.includes('blow-up')) this.note('warn', rep.note);
        if (s.train.mode === 'hybrid' && tr.it === s.es.warmIterations) this.note('info', 'Hybrid: evolution warm-up finished, switching to PPO fine-tuning.');
        if (tr.it % Math.max(1, s.train.evalEvery) === 0) {
          const ev = await tr.evaluate();
          if (id !== this.runId) return;
          this.lastEval = ev;
          for (const r of ev.results) if (r.completed && (!this.bestEverLap[r.id] || r.lapTime < this.bestEverLap[r.id])) this.bestEverLap[r.id] = r.lapTime;
          if (ev.isBest) {
            this.note('good', `New best brain at update ${ev.it}: exam score ${ev.score.toFixed(2)} (${Math.round(ev.completionRate * 100)}% laps completed).`);
            const b = brainFromTrainer(tr, 'best', 'Auto-saved best of this run');
            b.id = 'auto-best';
            void saveBrain(b);
          }
        }
        if (s.train.maxSteps > 0 && tr.steps >= s.train.maxSteps) {
          this.note('info', `Reached the step budget (${(s.train.maxSteps / 1e6).toFixed(1)}M steps).`);
          await this.stop();
          return;
        }
        if ((performance.now() - this.lastSaveAt) / 1000 > s.train.autosaveSec) await this.saveNow('autosave');
        this.emit(false);
      } catch (e: any) {
        if (id !== this.runId) return;
        fails++;
        this.note('bad', `Training error: ${e?.message || e}`);
        if (fails >= 3) {
          this.error = String(e?.message || e);
          this.status = 'paused';
          await this.saveNow('manual');
          this.emit();
          return;
        }
      }
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  async evaluateNow(extra: MapDef[] = []) {
    const tr = this.trainer;
    if (!tr || !this.pool) return null;
    const ev = await tr.evaluate(extra);
    this.lastEval = ev;
    this.emit();
    return ev;
  }

  /** Export the brain currently held by the trainer. */
  makeBrain(which: 'best' | 'current', name: string) {
    if (!this.trainer) return null;
    return brainFromTrainer(this.trainer, which, name);
  }

  async clearEverything() {
    await this.stop();
    this.trainer = null;
    this.last = null;
    this.lastEval = null;
    this.bestEverLap = {};
    await this.discardSaved();
    this.emit();
  }

  get elapsedSession(): number {
    return this.sessionStart ? (performance.now() - this.sessionStart) / 1000 : 0;
  }
}

export const engine = new Engine();
