import { useEffect, useRef, useState } from 'react';
import { engine } from './store/engine';
import { loadBrains, loadCustomMaps } from './store/library';
import { requestPersistence } from './store/db';
import { useEngine, useFullscreen } from './ui/hooks';
import { Toasts } from './ui/common';
import type { BrainFile } from './rl/brain';
import { TrainPage } from './pages/TrainPage';
import { MapsPage } from './pages/MapsPage';
import { ArenaPage } from './pages/ArenaPage';
import { BrainsPage } from './pages/BrainsPage';
import { SettingsPage } from './pages/SettingsPage';
import { GuidePage } from './pages/GuidePage';
import type { MapDef } from './core/track';

export type Tab = 'train' | 'maps' | 'arena' | 'brains' | 'settings' | 'guide';

const TABS: { id: Tab; label: string; ic: string }[] = [
  { id: 'train', label: 'Train', ic: '🧠' },
  { id: 'maps', label: 'Maps', ic: '🗺️' },
  { id: 'arena', label: 'Arena', ic: '🏁' },
  { id: 'brains', label: 'Brains', ic: '💾' },
  { id: 'settings', label: 'Settings', ic: '⚙️' },
  { id: 'guide', label: 'Guide', ic: '❓' },
];

export interface Shared {
  go: (t: Tab) => void;
  brains: BrainFile[];
  refreshBrains: () => Promise<void>;
  maps: MapDef[];
  refreshMaps: () => Promise<void>;
  arenaQueue: { brains: BrainFile[]; mapId?: string; bench?: boolean } | null;
  setArenaQueue: (q: Shared['arenaQueue']) => void;
  setImmersive: (v: boolean) => void;
}

export function App() {
  const eng = useEngine();
  const [tab, setTab] = useState<Tab>('train');
  const [brains, setBrains] = useState<BrainFile[]>([]);
  const [customMaps, setCustomMaps] = useState<MapDef[]>([]);
  const [arenaQueue, setArenaQueue] = useState<Shared['arenaQueue']>(null);
  const [immersive, setImmersive] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const fs = useFullscreen(root);

  const refreshBrains = async () => setBrains(await loadBrains());
  const refreshMaps = async () => {
    const m = await loadCustomMaps();
    setCustomMaps(m);
    engine.setCustomMaps(m);
  };

  useEffect(() => {
    void refreshBrains();
    void refreshMaps();
    void engine.checkInterrupted();
    void requestPersistence();
  }, []);

  const shared: Shared = {
    go: setTab,
    brains,
    refreshBrains,
    maps: customMaps,
    refreshMaps,
    arenaQueue,
    setArenaQueue,
    setImmersive,
  };

  const st = eng.status;
  const statusText =
    st === 'running' ? `Training · update ${eng.trainer?.it ?? 0}` : st === 'paused' ? 'Paused' : st === 'starting' ? 'Starting…' : st === 'stopping' ? 'Saving…' : 'Idle';

  return (
    <div ref={root} className={`app ${immersive || fs.on ? 'immersive' : ''}`}>
      <header className="topbar">
        <div className="logo">
          <i>▶</i>
          <span>Ai-Race</span>
        </div>
        <nav className="nav" aria-label="Sections">
          {TABS.map((t) => (
            <button key={t.id} className={tab === t.id ? 'on' : ''} onClick={() => setTab(t.id)}>
              <span className="ic">{t.ic}</span>
              {t.label}
            </button>
          ))}
        </nav>
        <div className="spacer" />
        <div className="status">
          <span className={`dot ${st === 'running' ? 'run' : st === 'paused' ? 'pause' : ''}`} />
          <span>{statusText}</span>
        </div>
        <button className="btn ghost sm" onClick={fs.toggle} title="Full screen" aria-label="Toggle full screen">
          {fs.on ? '⤡' : '⤢'}
        </button>
      </header>
      <main>
        <div className="page">
          {tab === 'train' && <TrainPage sh={shared} />}
          {tab === 'maps' && <MapsPage sh={shared} />}
          {tab === 'arena' && <ArenaPage sh={shared} />}
          {tab === 'brains' && <BrainsPage sh={shared} />}
          {tab === 'settings' && <SettingsPage sh={shared} />}
          {tab === 'guide' && <GuidePage />}
        </div>
      </main>
      <Toasts />
    </div>
  );
}
