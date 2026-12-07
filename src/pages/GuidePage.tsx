import { Card } from '../ui/common';

export function GuidePage() {
  return (
    <>
      <Card title="How Ai-Race works">
        <div className="col">
          <p>
            <b>1 · Train.</b> Press <i>Start training</i>. Many cars drive in parallel inside Web Workers, <b>without drawing anything</b>, so training runs as fast as your device allows. The car reads 13+ distance sensors plus speed, slip, lane and road look-ahead and outputs steering and throttle/brake.
          </p>
          <p>
            <b>2 · Learn.</b> The default method is <b>PPO</b>, a deep reinforcement-learning algorithm with an actor-critic neural network. You can also use evolution strategies or a hybrid. A <b>curriculum</b> starts on easy tracks and unlocks harder ones automatically, mixed with random generated tracks so the AI generalises.
          </p>
          <p>
            <b>3 · Judge.</b> Every move is scored by a human-style <i>reward judge</i> with 16 parts: progress, the right speed for each corner, whether it can still brake for what is ahead, racing line, smooth hands, stability, wall clearance, per-move pedal and steering coaching, sector times, laps, crashes and car contact. The dashboard shows how each part contributes.
          </p>
          <p>
            <b>4 · Test.</b> Every few updates the brain takes a deterministic <i>exam</i>: a standing-start lap on each unlocked map. The best brain is saved automatically.
          </p>
          <p>
            <b>5 · Race.</b> In the <i>Arena</i>, race several brains on any map with real physics (cars collide or pass through as ghosts), or run a headless <i>speed test</i> to measure lap times.
          </p>
        </div>
      </Card>
      <div className="grid g2">
        <Card title="Safe against sudden closes">
          <ul>
            <li>Progress is saved every few seconds into two alternating slots, so a crash while saving can never destroy the last good save.</li>
            <li>Each save carries a checksum; a damaged save is detected and skipped.</li>
            <li>It also saves when the tab is hidden or closed. After an unexpected close, a banner offers to resume exactly where you stopped.</li>
            <li>If the numbers ever blow up, training restores the last healthy weights automatically.</li>
            <li>The best brain is also written to your library whenever a new best is found.</li>
          </ul>
        </Card>
        <Card title="Tips">
          <ul>
            <li>Run <i>Analyze my device</i> first: it measures your CPU and picks workers, batch size and network size.</li>
            <li>Keep the tab visible while training. Browsers throttle hidden tabs, especially on phones.</li>
            <li>Good brains take roughly 2–10 million steps. Watch the exam score and completion rate rather than the raw reward.</li>
            <li>If the brain is stuck, raise “Crash penalty”, lower “Reference aggression”, or switch maps to a simpler set.</li>
            <li>Custom maps: draw them, scale them, or ask an AI via the prompt maker and paste the JSON back.</li>
          </ul>
        </Card>
        <Card title="Map JSON format">
          <pre style={{ whiteSpace: 'pre-wrap', fontSize: 12, margin: 0 }}>{`{
  "name": "My circuit",
  "trackWidth": 12,
  "difficulty": 6,
  "points": [[0,0],[200,0],[330,40], ...],
  "widths": [12,12,10, ...]   // optional, one per point
}`}</pre>
          <small className="mut">Units are metres, y points down. The centre line is closed and smoothed automatically.</small>
        </Card>
        <Card title="Brain files">
          <p className="mut">
            A brain file holds the network weights, observation scaling, the sensor layout and the car set-up it was trained with, plus a checksum. Brains from different sensor layouts can race each other in the Arena because each one keeps its own sensors.
          </p>
        </Card>
      </div>
    </>
  );
}
