import type { WorkerPool } from './trainer';

/** Real Web Workers: training never touches the UI thread and is never rendered. */
export class WebWorkerPool implements WorkerPool {
  private workers: Worker[] = [];
  private pending = new Map<number, { res: (v: any) => void; rej: (e: Error) => void }>();
  private nextId = 1;
  size: number;

  constructor(size: number, seed = 1) {
    this.size = size;
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (e: MessageEvent) => {
        const { id, result, error } = e.data;
        const p = this.pending.get(id);
        if (!p) return;
        this.pending.delete(id);
        if (error) p.rej(new Error(error));
        else p.res(result);
      };
      w.onerror = (e) => {
        const err = new Error(`Worker crashed: ${e.message}`);
        for (const [, p] of this.pending) p.rej(err);
        this.pending.clear();
      };
      this.workers.push(w);
    }
    // fire and forget init (messages are ordered)
    this.workers.forEach((_, i) => this.call(i, 'init', [i, seed]));
  }

  call<T = any>(i: number, method: string, args: any[]): Promise<T> {
    return new Promise<T>((res, rej) => {
      const id = this.nextId++;
      this.pending.set(id, { res, rej });
      this.workers[i].postMessage({ id, method, args });
    });
  }

  terminate() {
    for (const w of this.workers) w.terminate();
    for (const [, p] of this.pending) p.rej(new Error('terminated'));
    this.pending.clear();
    this.workers = [];
  }
}
