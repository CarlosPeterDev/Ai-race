import { SETTING_ENUMS, SETTING_SPECS, SETTING_BOOLS, getSetting, type Settings } from '../core/settings';

/* ------------------------------------------------------------------ */
/* Pull JSON out of whatever an AI chat returned                      */
/* ------------------------------------------------------------------ */

export function extractJson(text: string): { value: any; error?: string } {
  const t = text.trim();
  if (!t) return { value: null, error: 'Nothing pasted yet.' };
  const candidates: string[] = [];
  const fence = /```(?:json|JSON)?\s*([\s\S]*?)```/g;
  let m: RegExpExecArray | null;
  while ((m = fence.exec(t))) candidates.push(m[1].trim());
  candidates.push(t);
  // first balanced { ... } or [ ... ]
  const start = t.search(/[{[]/);
  if (start >= 0) {
    const open = t[start];
    const close = open === '{' ? '}' : ']';
    let depth = 0;
    let inStr = false;
    let esc = false;
    for (let i = start; i < t.length; i++) {
      const c = t[i];
      if (inStr) {
        if (esc) esc = false;
        else if (c === '\\') esc = true;
        else if (c === '"') inStr = false;
        continue;
      }
      if (c === '"') inStr = true;
      else if (c === open) depth++;
      else if (c === close) {
        depth--;
        if (depth === 0) {
          candidates.push(t.slice(start, i + 1));
          break;
        }
      }
    }
  }
  let lastErr = '';
  for (const c of candidates) {
    for (const variant of [c, tidy(c)]) {
      try {
        return { value: JSON.parse(variant) };
      } catch (e: any) {
        lastErr = e?.message ?? String(e);
      }
    }
  }
  return { value: null, error: `Could not read JSON: ${lastErr}` };
}

/** Remove comments and trailing commas that chat models like to add. */
function tidy(s: string): string {
  return s
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:"'\\])\/\/.*$/gm, '$1')
    .replace(/,\s*([}\]])/g, '$1')
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2018\u2019]/g, "'");
}

/* ------------------------------------------------------------------ */
/* Map prompt                                                          */
/* ------------------------------------------------------------------ */

const EXAMPLE_MAP = {
  name: 'Example Hairpin Circuit',
  trackWidth: 12,
  difficulty: 6,
  points: [
    [0, 0],
    [200, 0],
    [330, 30],
    [380, 120],
    [330, 210],
    [220, 230],
    [120, 180],
    [40, 220],
    [-60, 180],
    [-90, 90],
  ],
};

export interface MapPromptOpts {
  description: string;
  difficulty: number;
  lengthMeters: number;
  trackWidth: number;
  variableWidth: boolean;
  carWidth: number;
}

export function buildMapPrompt(o: MapPromptOpts): string {
  const minRadius = Math.round(Math.max(10, o.trackWidth * 1.3 + 4));
  return `You are a race track designer. Design ONE closed-circuit 2D race track and return it as JSON that my racing-AI trainer can load.

# What I want
${o.description.trim() || '(no description given: invent an interesting, varied circuit)'}

Target difficulty: ${o.difficulty}/10 (1 = wide, gentle oval; 5 = mixed corners; 10 = narrow, tight, technical).
Target length: about ${o.lengthMeters} metres.
Track width: ${o.trackWidth} m${o.variableWidth ? ' (you may vary the width along the track with "widths")' : ' (constant)'}. The car is ${o.carWidth} m wide.

# Output format (reply with ONLY one JSON code block, no other text)
\`\`\`json
{
  "name": "short track name",
  "trackWidth": ${o.trackWidth},
  "difficulty": ${o.difficulty},
  "points": [[x, y], [x, y], ...]${o.variableWidth ? ',\n  "widths": [w, w, ...]' : ''}
}
\`\`\`

# Rules (the loader checks these)
- Units are metres. x grows to the right, y grows DOWN the screen. Any origin is fine.
- "points" is the CENTRE LINE of the road as an ordered list of control points going around the circuit once. The track is closed automatically: do NOT repeat the first point at the end.
- The car starts at the first point, driving towards the second point, so make the first segment a reasonably straight section.
- Use 12 to 60 points. The loader smooths them with a Catmull-Rom spline, so place MORE points where the track bends sharply and FEWER on straights. Keep consecutive points between 15 and 120 m apart.
- The smoothed centre line must NEVER cross or touch itself, and two different parts of the road must stay at least ${Math.round(o.trackWidth * 2 + 25)} m apart (no overlapping or very close parallel sections).
- Keep every corner radius above about ${minRadius} m (a hairpin is a U-turn made of about 4 to 6 points with a radius near ${minRadius + 2} to ${minRadius + 8} m). Sharper bends than that are shrunk automatically.
${o.variableWidth ? `- "widths" must contain exactly one number per point (between 6 and 30). Change it smoothly between neighbouring points.\n` : ''}- Make the layout interesting: a mix of straights, fast sweepers, hairpins and chicanes according to the difficulty. Higher difficulty = narrower road and tighter, more frequent corners.

# Valid example (a different track, shown only for the format)
\`\`\`json
${JSON.stringify(EXAMPLE_MAP)}
\`\`\`

Now return the JSON for my track.`;
}

/* ------------------------------------------------------------------ */
/* Settings prompt                                                     */
/* ------------------------------------------------------------------ */

export function buildSettingsPrompt(request: string, s: Settings): string {
  const lines: string[] = [];
  let group = '';
  for (const spec of SETTING_SPECS) {
    if (spec.group !== group) {
      group = spec.group;
      lines.push(`\n## ${group}`);
    }
    lines.push(
      `- ${spec.path} = ${fmt(getSetting(s, spec.path))}  (range ${fmt(spec.min)} to ${fmt(spec.max)}${spec.int ? ', integer' : ''}) ${spec.desc}`,
    );
  }
  lines.push('\n## Switches and choices');
  for (const [path, allowed] of Object.entries(SETTING_ENUMS)) lines.push(`- ${path} = "${getSetting(s, path)}"  (one of: ${allowed.join(', ')})`);
  for (const path of SETTING_BOOLS) lines.push(`- ${path} = ${getSetting(s, path)}  (true or false)`);
  lines.push(`- net.hidden = ${JSON.stringify(s.net.hidden)}  (array of 1 to 5 layer sizes, each 8 to 1024)`);
  lines.push(
    `- sensors.angles = ${s.sensors.angles ? JSON.stringify(s.sensors.angles) : 'auto'}  (optional: custom distance sensor angles in degrees, 0 = straight ahead, negative = right, at least 7 values; this also sets sensors.count)`,
  );
  return `You are tuning a racing-car AI simulator (a car with distance sensors trained by reinforcement learning). Change the settings below according to my request. Return ONLY a JSON code block that contains JUST the settings you want to change, using the same dotted paths as nested objects.

# My request
${request.trim() || '(no request given: suggest a well balanced, slightly more aggressive set-up)'}

# How the car and the trainer work (for your reasoning)
- The car is a physical bicycle-model car with real tyre grip, weight transfer, drag, wall and car collisions.
- A neural network reads the sensors + speed + road information and outputs steering and throttle/brake.
- The reward "judge" scores every move: progress, pace for the corner, danger prediction, racing line, smoothness, stability, wall clearance, coach terms, sector times, laps, crashes.
- Higher "reward.aggression" makes the reference pace closer to the grip limit (faster but riskier). Crash/time penalties trade safety against speed.
- Changing sensors or net.hidden requires starting a fresh training run; everything else can change during training.

# Current settings (path = value, allowed range)${lines.join('\n')}

# Output format
\`\`\`json
{
  "car": { "mu": 1.3, "power": 220000 },
  "reward": { "aggression": 0.95 },
  "ppo": { "lr": 0.0003 }
}
\`\`\`
Only include keys from the list above. Keep every value inside its range. Return ONLY the JSON code block.`;
}

const fmt = (v: any) => (typeof v === 'number' ? (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1) : String(Math.round(v * 1e6) / 1e6)) : JSON.stringify(v));
