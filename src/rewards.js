// Turns what happened on a step into a number, using the weights and rules the player has set.
import { SIGNALS, METRICS } from './env.js';

export const SIGNAL_INFO = {
  goal: { group: 'Outcomes', label: 'Reaches the goal', max: 20, unit: 'once' },
  death: { group: 'Outcomes', label: 'Dies', max: 20, unit: 'once' },
  timeout: { group: 'Outcomes', label: 'Runs out of time', max: 20, unit: 'once' },
  coin: { group: 'Outcomes', label: 'Collects a coin', max: 5, unit: 'each' },
  checkpoint: { group: 'Outcomes', label: 'Hits a checkpoint', max: 5, unit: 'each' },
  pathProgress: { group: 'Guidance', label: 'Gets closer, by walking route', max: 1, unit: 'per tile', hint: 'Follows the real route around walls and spikes. Moving away costs the same amount. While the goal is locked, this points to the nearest coin.' },
  straightProgress: { group: 'Guidance', label: 'Gets closer, in a straight line', max: 1, unit: 'per tile', hint: 'Ignores walls, so it can lure the agent into dead ends.' },
  explore: { group: 'Guidance', label: 'Enters a new tile', max: 0.5, unit: 'each' },
  step: { group: 'Habits', label: 'Time passing', max: 0.2, unit: 'per step', hint: 'One step is 0.1 seconds. A small penalty makes the agent hurry.' },
  idle: { group: 'Habits', label: 'Stands still', max: 0.2, unit: 'per step' },
  revisit: { group: 'Habits', label: 'Returns to an old tile', max: 0.5, unit: 'each' },
  bump: { group: 'Habits', label: 'Pushes against a wall', max: 0.2, unit: 'per step' },
  turn: { group: 'Habits', label: 'Changes direction sharply', max: 0.2, unit: 'each' },
  danger: { group: 'Habits', label: 'Is within 1 tile of danger', max: 0.5, unit: 'per step' },
  mud: { group: 'Habits', label: 'Wades through mud', max: 0.2, unit: 'per step' },
  zoneA: { group: 'Painted zones', label: 'Is in zone A', max: 0.5, unit: 'per step' },
  zoneB: { group: 'Painted zones', label: 'Is in zone B', max: 0.5, unit: 'per step' },
  zoneC: { group: 'Painted zones', label: 'Is in zone C', max: 0.5, unit: 'per step' },
};

const zeros = Object.fromEntries(SIGNALS.map((s) => [s, 0]));
export const RECIPES = {
  // Running out of time costs more than dying. The other way round, waiting safely beats trying.
  Balanced: { ...zeros, goal: 10, death: -3, timeout: -5, coin: 1, checkpoint: 1, pathProgress: 0.5, step: -0.02 },
  'Goal only': { ...zeros, goal: 10 },
  'Naive compass': { ...zeros, goal: 10, death: -3, timeout: -5, straightProgress: 0.5 },
  Speedrunner: { ...zeros, goal: 15, death: -2, timeout: -5, pathProgress: 0.5, step: -0.08, idle: -0.05 },
  Cautious: { ...zeros, goal: 10, death: -6, timeout: -8, coin: 1, checkpoint: 1, pathProgress: 0.5, step: -0.01, danger: -0.05 },
};

export const METRIC_INFO = {
  speed: { label: 'speed', unit: 'tiles/s' },
  hazardDist: { label: 'distance to danger', unit: 'tiles' },
  goalPath: { label: 'walking route left', unit: 'tiles' },
  goalStraight: { label: 'straight line to goal', unit: 'tiles' },
  time: { label: 'time elapsed', unit: 's' },
  timeOnTile: { label: 'time on the same tile', unit: 's' },
  coins: { label: 'coins held', unit: '' },
};

export const defaultRewards = () => ({ weights: { ...RECIPES.Balanced }, rules: [], feedbackWeight: 0.1 });

// Evaluates one environment's steps. `hits` lines up with [...SIGNALS, ...rules].
export class RewardFn {
  constructor(rewards) { this.configure(rewards); }

  configure({ weights, rules }) {
    this.weights = SIGNALS.map((s) => weights[s] ?? 0);
    this.rules = rules;
    this.hits = new Float32Array(SIGNALS.length + rules.length);
    this.fired = new Uint8Array(rules.length);
  }

  reset() { this.fired.fill(0); }

  evaluate(env) {
    let total = 0;
    for (let i = 0; i < SIGNALS.length; i++) {
      this.hits[i] = env.signals[i];
      total += this.weights[i] * env.signals[i];
    }
    for (let r = 0; r < this.rules.length; r++) {
      const rule = this.rules[r];
      const hit = !(rule.once && this.fired[r]) && rule.when.every(({ metric, op, value }) => {
        const m = METRICS[metric](env);
        return op === '<' ? m < value : m > value;
      });
      this.hits[SIGNALS.length + r] = hit ? 1 : 0;
      if (hit) { this.fired[r] = 1; total += rule.amount; }
    }
    return total;
  }
}

export function parseRewards(raw) {
  const num = (v, fallback = 0) => (Number.isFinite(v) ? Math.max(-100, Math.min(100, v)) : fallback);
  const rules = (Array.isArray(raw?.rules) ? raw.rules : []).slice(0, 12).map((r) => ({
    amount: num(r.amount),
    once: !!r.once,
    when: (Array.isArray(r.when) ? r.when : []).slice(0, 2)
      .filter((c) => Object.hasOwn(METRICS, c.metric))
      .map((c) => ({ metric: c.metric, op: c.op === '<' ? '<' : '>', value: num(c.value) })),
  })).filter((r) => r.when.length);
  return {
    weights: Object.fromEntries(SIGNALS.map((s) => [s, num(raw?.weights?.[s])])),
    rules,
    feedbackWeight: num(raw?.feedbackWeight, 0.1),
  };
}
