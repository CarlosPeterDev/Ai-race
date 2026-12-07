# Ai-Race

Train AI racing cars in your browser with deep reinforcement learning (PPO), on 15 built-in 2D tracks, your own drawn tracks, and AI-generated tracks.

- **Headless training** in Web Workers (no rendering) with a live dashboard
- **Device analyzer** recommends workers, network size and batch size
- **Judge reward** (16 human-style components) with curriculum over maps
- **Real physics** (tyres, load transfer, collisions) with collide-or-ghost option in training and Arena
- **Map editor** (draw, resize, camera follow/fit/scroll) and **AI prompt makers** for maps and settings
- **Brain import/export**, Arena races with custom laps, headless speed benchmark
- **Crash-safe**: two-slot checksummed autosave, resume after sudden close
- Mobile friendly with fullscreen

## Run
```
npm install
npm run dev
npm run build
```
Tests: `npm run test:sim`, `npm run test:learn`. Deploys to Vercel as a static Vite app.
