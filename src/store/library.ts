import { dbAll, dbDel, dbGet, dbPut } from './db';
import { builtinMaps } from '../core/maps';
import type { MapDef } from '../core/track';
import { parseBrain, type BrainFile } from '../rl/brain';

export const BUILTIN_MAPS: MapDef[] = builtinMaps();

export async function loadCustomMaps(): Promise<MapDef[]> {
  const rows = await dbAll<MapDef>('maps');
  return rows.map((r) => r.value).sort((a, b) => (a.name || '').localeCompare(b.name || ''));
}
export const saveCustomMap = (m: MapDef) => dbPut('maps', m.id, { ...m, builtin: false });
export const deleteCustomMap = (id: string) => dbDel('maps', id);

export async function loadBrains(): Promise<BrainFile[]> {
  const rows = await dbAll<BrainFile>('brains');
  const out: BrainFile[] = [];
  for (const r of rows) {
    const c = parseBrain(r.value);
    if (c.brain) out.push(c.brain);
  }
  return out.sort((a, b) => b.created - a.created);
}
export const saveBrain = (b: BrainFile) => dbPut('brains', b.id, b);
export const deleteBrain = (id: string) => dbDel('brains', id);
export async function renameBrain(id: string, name: string) {
  const b = await dbGet<BrainFile>('brains', id);
  if (b) await dbPut('brains', id, { ...b, name: name.slice(0, 60) });
}

export function downloadText(filename: string, text: string, mime = 'application/json') {
  const blob = new Blob([text], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename.replace(/[^\p{L}\p{N} ._-]/gu, '').trim() || 'file.json';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(a.href);
    a.remove();
  }, 1500);
}

export function readFileText(file: File): Promise<string> {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(String(r.result));
    r.onerror = () => rej(new Error('Could not read the file'));
    r.readAsText(file);
  });
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch {
      return false;
    }
  }
}
