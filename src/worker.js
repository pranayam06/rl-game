// Runs PPO off the main thread. Between iterations it yields, so edits apply while it trains.
import { PPO } from './ppo.js';

let ppo = null, running = false, looping = false;

const handlers = {
  init({ levels, rewards, settings, brain }) {
    ppo = new PPO({ levels, rewards, settings });
    if (brain) ppo.importBrain(brain);
    sendPolicy();
  },
  levels: ({ levels }) => ppo.setLevels(levels),
  rewards: ({ rewards }) => ppo.setRewards(rewards),
  settings: ({ settings }) => ppo.setSettings(settings),
  run({ on }) { running = on; if (on) loop(); },
  feedback({ moments, label }) { ppo.feedback.add(moments, label); postMessage({ type: 'feedback', counts: ppo.feedback.counts }); },
  clearFeedback() { ppo.feedback.clear(); postMessage({ type: 'feedback', counts: ppo.feedback.counts }); },
  exportBrain: ({ tag }) => postMessage({ type: 'brain', tag, brain: ppo.exportBrain() }),
  importBrain({ brain }) { ppo.importBrain(brain); sendPolicy(); },
  resetBrain() { ppo.resetBrain(); sendPolicy(); },
};

onmessage = ({ data }) => handlers[data.type](data);

const sendPolicy = () => postMessage({ type: 'policy', params: ppo.policy.params.slice(), steps: ppo.steps });

async function loop() {
  if (looping) return;
  looping = true;
  while (running) {
    const report = ppo.iterate();
    postMessage({
      type: 'iteration', report,
      params: ppo.policy.params.slice(),
      heat: ppo.levels.map((L, i) => ({ id: L.id, visits: ppo.heat[i].slice(), deaths: ppo.deaths.filter((d) => d.level === i) })),
    });
    await new Promise((r) => setTimeout(r));
  }
  looping = false;
}
