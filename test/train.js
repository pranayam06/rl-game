// Trains each built-in level headlessly and reports how quickly it is solved.
// Usage: npm run test:train [-- level-id [max-steps [seed]]]
import { PPO } from '../src/ppo.js';
import { PRESETS } from '../src/levels.js';
import { defaultRewards } from '../src/rewards.js';

const [only, max = 1_500_000, seed = 1] = process.argv.slice(2);
let failed = false;
for (const level of PRESETS.filter((l) => !only || l.id === only)) {
  const ppo = new PPO({ levels: [level], rewards: defaultRewards(), seed: +seed }), t0 = Date.now();
  let r;
  do r = ppo.iterate(); while (r.steps < +max && !(r.episodes >= 60 && r.goalRate >= 0.9));
  const secs = (Date.now() - t0) / 1000, ok = r.goalRate >= 0.9;
  failed ||= !ok;
  console.log(`${ok ? 'solved' : 'FAILED'}  ${level.name.padEnd(12)} goal ${(r.goalRate * 100).toFixed(0)}%  ${(r.steps / 1000).toFixed(0)}k steps  ${secs.toFixed(0)}s  (${(r.steps / secs).toFixed(0)}/s)`);
}
process.exit(failed ? 1 : 0);
