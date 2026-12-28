// Learns what the player likes from thumbs-up / thumbs-down on moments they watched.
// The model scores (observation, action) pairs in [-1, 1]; PPO receives that as extra reward.
import { MLP, Adam } from './nn.js';
import { OBS_SIZE, ACTIONS } from './env.js';

const SIZE = OBS_SIZE + ACTIONS.length;

export class FeedbackModel {
  constructor(rng) {
    this.rng = rng;
    this.clear();
  }

  clear() {
    this.net = new MLP([SIZE, 32, 1], this.rng, 0.01);
    this.opt = new Adam(this.net);
    this.samples = []; // { x, label }
    this.counts = { good: 0, bad: 0 };
  }

  encode(obs, at, action) {
    const x = new Float32Array(SIZE);
    for (let i = 0; i < OBS_SIZE; i++) x[i] = obs[at + i];
    x[OBS_SIZE + action] = 1;
    return x;
  }

  add(moments, label) {
    for (const { obs, action } of moments) this.samples.push({ x: this.encode(obs, 0, action), label });
    if (this.samples.length > 4000) this.samples.splice(0, this.samples.length - 4000);
    this.counts[label > 0 ? 'good' : 'bad']++;
  }

  score(obs, at, action) {
    return this.samples.length ? Math.tanh(this.net.forward(this.encode(obs, at, action))[0]) : 0;
  }

  // Fits labelled moments, while pulling ordinary behaviour gently toward zero so that
  // an opinion about one moment doesn't leak into everything the agent does.
  train(obs, actions, batches = 20) {
    if (!this.samples.length) return;
    const d = new Float32Array(1), fit = (x, target, weight) => {
      const y = Math.tanh(this.net.forward(x)[0]);
      d[0] = weight * (y - target) * (1 - y * y);
      this.net.backward(d);
    };
    for (let b = 0; b < batches; b++) {
      for (let k = 0; k < 32; k++) {
        const s = this.samples[(this.rng() * this.samples.length) | 0];
        fit(s.x, s.label, 1);
        const i = (this.rng() * actions.length) | 0;
        fit(this.encode(obs, i * OBS_SIZE, actions[i]), 0, 0.05);
      }
      this.opt.step(2e-3, 1 / 32, 1);
    }
  }
}
