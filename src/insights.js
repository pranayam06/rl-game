// Reads the behaviour report and points out habits worth rewarding or punishing.
import { SIGNALS, SIG } from './env.js';
import { SIGNAL_INFO } from './rewards.js';

const pct = (v) => `${Math.round(v * 100)}%`;
const lower = (s) => s[0].toLowerCase() + s.slice(1);

// Each insight: { text, why?, fix?: { label, signal, value } }, most important first.
export function findInsights(report, rewards) {
  if (!report || report.episodes < 15) return [];
  const { hits, goalRate, deathRate, timeoutRate } = report, w = rewards.weights, out = [];
  const share = (s) => hits[SIG[s]] / hits[SIG.step];
  const adjust = (signal, by) => {
    const value = Math.round((w[signal] + by) * 1000) / 1000;
    return { signal, value };
  };
  const penalise = (signal, by, label) => ({ label, ...adjust(signal, -by) });

  const score = (h) => h.slice(0, SIGNALS.length).reduce((sum, v, i) => sum + v * w[SIGNALS[i]], 0);
  if (report.winHits && report.lossHits && score(report.lossHits) >= score(report.winHits)) {
    out.push({ text: 'Failed tries score as well as wins, so it has no reason to finish.', fix: { label: 'Raise the goal reward', ...adjust('goal', 10) } });
  }
  if (timeoutRate > 0.3 && w.death < w.timeout) {
    out.push({
      text: `Runs out of time in ${pct(timeoutRate)} of tries. Dying costs more than stalling, so waiting is the safe choice.`,
      fix: { label: 'Make stalling cost more', signal: 'timeout', value: w.death - 2 },
    });
  } else if (timeoutRate > 0.3) {
    out.push({ text: `Runs out of time in ${pct(timeoutRate)} of tries.`, fix: penalise('timeout', 3, 'Penalize running out of time') });
  }
  if (deathRate > 0.4) {
    out.push({ text: `Dies in ${pct(deathRate)} of tries.`, fix: share('danger') > 0.05 ? penalise('danger', 0.03, 'Penalize getting close to danger') : penalise('death', 2, 'Penalize dying more') });
  }
  if (goalRate < 0.3) {
    let top = null, best = 0.5;
    SIGNALS.forEach((s, i) => { if (s !== 'goal' && hits[i] * w[s] > best) { best = hits[i] * w[s]; top = s; } });
    if (top && !top.endsWith('Progress')) {
      out.push({ text: `Earns most of its reward from “${lower(SIGNAL_INFO[top].label)}” (+${best.toFixed(1)} a try) without finishing.`, fix: { label: 'Halve that reward', signal: top, value: w[top] / 2 } });
    }
    if (w.straightProgress > 0 && !w.pathProgress && timeoutRate > 0.3) {
      out.push({ text: 'The straight-line reward may be pulling it into a dead end.', fix: { label: 'Reward the walking route too', signal: 'pathProgress', value: 0.5 } });
    }
  }
  if (share('idle') > 0.25) out.push({ text: `Stands still ${pct(share('idle'))} of the time.`, fix: penalise('idle', 0.02, 'Penalize standing still') });
  if (hits[SIG.revisit] > 6 && hits[SIG.revisit] > hits[SIG.explore]) {
    out.push({ text: `Doubles back over ${Math.round(hits[SIG.revisit])} old tiles a try.`, fix: penalise('revisit', 0.03, 'Penalize returning to old tiles') });
  }
  if (share('bump') > 0.2) out.push({ text: `Pushes against walls ${pct(share('bump'))} of the time.`, fix: penalise('bump', 0.02, 'Penalize pushing walls') });
  if (share('turn') > 0.25) out.push({ text: `Jitters: it turns sharply on ${pct(share('turn'))} of steps.`, fix: penalise('turn', 0.02, 'Penalize sharp turns') });
  if (goalRate >= 0.9) out.push({ text: `Reaches the goal in ${pct(goalRate)} of tries. It’s ready for something harder.` });
  return out.slice(0, 2);
}
