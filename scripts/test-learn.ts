import { builtinMaps } from '../src/core/maps';
import { defaultSettings } from '../src/core/settings';
import { LocalPool, Trainer } from '../src/rl/trainer';
import { writeFileSync } from 'fs';
import { brainFromTrainer } from '../src/rl/brain';

const iters = Number(process.argv[2] ?? 5);
const s = defaultSettings();
s.train.envsPerWorker = Number(process.env.ENVS ?? 16);
s.train.stepsPerEnv = Number(process.env.STEPS ?? 128);
s.net.hidden = (process.env.HIDDEN ?? '64,64').split(',').map(Number);
s.ppo.epochs = Number(process.env.EPOCHS ?? 4);
s.ppo.minibatches = Number(process.env.MB ?? 4);

s.train.randomMapFraction = Number(process.env.RAND ?? 0);
if (process.env.RS) s.env.randomStart = Number(process.env.RS);
if (process.env.MINSTD) s.ppo.minStd = Number(process.env.MINSTD);
if (process.env.LR) s.ppo.lr = Number(process.env.LR);
const maps = builtinMaps();
const pool = new LocalPool(Number(process.env.W ?? 1), 1);
const tr = new Trainer(pool, s, maps, 1);
tr.choice = process.env.MAPS ? { mode: 'manual', ids: process.env.MAPS.split(',') } : { mode: 'curriculum', ids: [] };
const t0 = Date.now();
(async () => {
  await tr.init();
  for (let i = 0; i < iters; i++) {
    const r = await tr.iteratePPO();
    let ev = '';
    if ((i + 1) % Number(process.env.EVAL ?? 10) === 0) {
      const e = await tr.evaluate();
      ev = ` | EVAL score ${e.score.toFixed(2)} done ${(e.completionRate * 100).toFixed(0)}% ` + e.results.map((x) => `${x.id}:${x.completed ? x.lapTime.toFixed(1) + 's' : (x.progress * 100).toFixed(0) + '%' + (x.crashed ? 'X' : '') + '[' + x.reason + ']'}`).join(' ') + ` unlocked=${tr.unlocked}`;
      if (process.env.BRAIN && e.isBest) writeFileSync(process.env.BRAIN, JSON.stringify(brainFromTrainer(tr, 'best', process.env.BNAME ?? 'Trained brain')));
    }
    console.log(`it ${String(r.it).padStart(3)} t=${((Date.now() - t0) / 1000).toFixed(0)}s steps=${(r.steps / 1000).toFixed(0)}k eps=${r.episodes} R=${r.reward.toFixed(2)} len=${r.length.toFixed(0)} prog=${(r.progress * 100).toFixed(0)}% comp=${(r.completion * 100).toFixed(0)}% crash=${(r.crash * 100).toFixed(0)}% ent=${r.entropy.toFixed(2)} kl=${r.kl.toFixed(4)} std=${r.std.toFixed(2)} vexp=${r.vexp.toFixed(2)} sps=${r.sps.toFixed(0)} collect=${r.collectMs.toFixed(0)}ms upd=${r.updateMs.toFixed(0)}ms${ev}${r.note ? ' [' + r.note + ']' : ''}`);
  }
})();
