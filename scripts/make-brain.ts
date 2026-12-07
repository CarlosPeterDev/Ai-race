import { writeFileSync } from 'fs';
import { builtinMaps } from '../src/core/maps';
import { defaultSettings } from '../src/core/settings';
import { LocalPool, Trainer } from '../src/rl/trainer';
import { brainFromTrainer } from '../src/rl/brain';
const [out, iters, seed, name] = [process.argv[2], Number(process.argv[3]), Number(process.argv[4]), process.argv[5]];
const s = defaultSettings(); s.train.envsPerWorker = 16; s.net.hidden = [64, 64]; s.train.randomMapFraction = 0;
const tr = new Trainer(new LocalPool(1, seed), s, builtinMaps(), seed);
tr.choice = { mode: 'manual', ids: ['oval-warmup', 'rounded-square'] };
(async () => {
  await tr.init();
  for (let i = 0; i < iters; i++) { await tr.iteratePPO(); if ((i + 1) % 20 === 0) await tr.evaluate(); }
  const e = await tr.evaluate();
  console.log(name, 'exam', e.score.toFixed(2), e.results.map((r) => `${r.id}:${r.completed ? r.lapTime.toFixed(1) : (r.progress * 100).toFixed(0) + '%'}`).join(' '));
  writeFileSync(out, JSON.stringify(brainFromTrainer(tr, 'best', name)));
})();
