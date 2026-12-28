// Proximal Policy Optimization (Schulman et al., 2017) with a clipped objective and GAE.
import { MLP, Adam, makeRng, softmax, sampleFrom } from './nn.js';
import { Env, compileLevel, OBS_SIZE, ACTIONS, SIGNALS } from './env.js';
import { RewardFn } from './rewards.js';
import { FeedbackModel } from './feedback.js';

const N_ENVS = 16;
const HORIZON = 128;
const BATCH = N_ENVS * HORIZON;
const MINIBATCH = 256;
const HIDDEN = 64;
const N_ACT = ACTIONS.length;
const RECENT = 100;

export const DEFAULT_SETTINGS = {
  lr: 0.0007, gamma: 0.99, lambda: 0.95, clip: 0.2, entropy: 0.01, epochs: 4,
  maxSteps: 300, randomStart: 0.25,
};

export const makePolicy = (rng) => new MLP([OBS_SIZE, HIDDEN, HIDDEN, N_ACT], rng, 0.01);

export class PPO {
  constructor({ levels, rewards, settings = {}, seed }) {
    this.rng = makeRng(seed);
    this.settings = { ...DEFAULT_SETTINGS, ...settings };
    this.rewards = rewards;
    this.feedback = new FeedbackModel(this.rng);
    this.obs = new Float32Array(BATCH * OBS_SIZE);
    this.actions = new Uint8Array(BATCH);
    this.logp = new Float32Array(BATCH);
    this.values = new Float32Array(BATCH);
    this.rews = new Float32Array(BATCH);
    this.dones = new Uint8Array(BATCH);
    this.adv = new Float32Array(BATCH);
    this.ret = new Float32Array(BATCH);
    this.probs = new Float32Array(N_ACT);
    this.resetBrain();
    this.setLevels(levels);
  }

  resetBrain() {
    this.policy = makePolicy(this.rng);
    this.critic = new MLP([OBS_SIZE, HIDDEN, HIDDEN, 1], this.rng, 1);
    this.policyOpt = new Adam(this.policy);
    this.criticOpt = new Adam(this.critic);
    this.steps = this.iterations = 0;
    this.returnVar = null;
    this.clearHistory();
  }

  setLevels(levels) {
    this.levels = levels.map(compileLevel);
    const { maxSteps, randomStart } = this.settings;
    this.slots = Array.from({ length: N_ENVS }, (_, k) => {
      const env = new Env(this.levels[k % this.levels.length], { maxSteps, randomStart }, this.rng);
      return { env, reward: new RewardFn(this.rewards), hits: null, ret: 0, running: 0 };
    });
    this.heat = this.levels.map((L) => new Float32Array(L.w * L.h));
    this.clearHistory();
  }

  setRewards(rewards) {
    const reshaped = JSON.stringify(rewards.rules) !== JSON.stringify(this.rewards.rules);
    this.rewards = rewards;
    for (const s of this.slots) s.reward.configure(rewards);
    if (reshaped) this.clearHistory(); // counts are stored per rule, so old ones no longer line up
  }

  setSettings(settings) {
    Object.assign(this.settings, settings);
    const { maxSteps, randomStart } = this.settings;
    for (const s of this.slots) s.env.opts = { maxSteps, randomStart };
  }

  clearHistory() {
    this.episodes = [];
    this.deaths = [];
    if (this.slots) for (const s of this.slots) this.beginEpisode(s);
  }

  beginEpisode(s) {
    s.env.reset();
    s.reward.reset();
    s.ret = 0;
    s.hits = new Float64Array(SIGNALS.length + this.rewards.rules.length + 1); // last slot: learned feedback
  }

  collect() {
    const { obs, actions, logp, values, rews, dones, probs, rng, feedback } = this;
    const { gamma } = this.settings, fbWeight = this.rewards.feedbackWeight;
    for (const h of this.heat) for (let i = 0; i < h.length; i++) h[i] *= 0.92;
    const discounted = [];
    for (let k = 0; k < N_ENVS; k++) {
      const s = this.slots[k], levelIndex = k % this.levels.length, heat = this.heat[levelIndex];
      for (let t = 0; t < HORIZON; t++) {
        const i = k * HORIZON + t, at = i * OBS_SIZE;
        obs.set(s.env.obs, at);
        softmax(this.policy.forward(obs, at), probs);
        const a = sampleFrom(probs, rng);
        actions[i] = a;
        logp[i] = Math.log(probs[a] + 1e-10);
        values[i] = this.critic.forward(obs, at)[0];
        const done = s.env.step(a);
        const liked = feedback.score(obs, at, a);
        const r = s.reward.evaluate(s.env) + fbWeight * liked;
        for (let j = 0; j < s.reward.hits.length; j++) s.hits[j] += s.reward.hits[j];
        s.hits[s.hits.length - 1] += liked;
        s.ret += r;
        s.running = s.running * gamma + r;
        discounted.push(s.running);
        rews[i] = r;
        dones[i] = done ? 1 : 0;
        heat[s.env.tile] += 1;
        if (done) {
          s.running = 0;
          if (s.env.outcome === 'death') {
            this.deaths.push({ level: levelIndex, x: s.env.x, y: s.env.y });
            if (this.deaths.length > 80) this.deaths.shift();
          }
          // Only episodes from the real start count toward the report.
          if (!s.env.randomised) {
            this.episodes.push({ level: levelIndex, outcome: s.env.outcome, ret: s.ret, length: s.env.t, hits: s.hits });
            if (this.episodes.length > RECENT * this.levels.length) this.episodes.shift();
          }
          this.beginEpisode(s);
        }
      }
    }
    this.steps += BATCH;

    // Keep rewards near unit scale for the critic, whatever magnitudes the player picks.
    const mean = discounted.reduce((a, b) => a + b, 0) / BATCH;
    const variance = discounted.reduce((a, b) => a + (b - mean) ** 2, 0) / BATCH;
    this.returnVar = this.returnVar === null ? variance : 0.9 * this.returnVar + 0.1 * variance;
    const scale = 1 / Math.max(Math.sqrt(this.returnVar), 1e-2);

    const { lambda } = this.settings;
    for (let k = 0; k < N_ENVS; k++) {
      let next = this.critic.forward(this.slots[k].env.obs)[0], gae = 0;
      for (let t = HORIZON - 1; t >= 0; t--) {
        const i = k * HORIZON + t, live = 1 - dones[i];
        const delta = Math.max(-10, Math.min(10, rews[i] * scale)) + gamma * next * live - values[i];
        gae = delta + gamma * lambda * live * gae;
        this.adv[i] = gae;
        this.ret[i] = gae + values[i];
        next = values[i];
      }
    }
  }

  update() {
    const { obs, actions, logp, adv, ret, probs } = this;
    const { lr, clip, entropy: entCoef, epochs } = this.settings;
    const order = Uint16Array.from({ length: BATCH }, (_, i) => i);
    const dLogits = new Float32Array(N_ACT), dValue = new Float32Array(1);
    let kl = 0, ent = 0, vLoss = 0, count = 0;
    for (let e = 0; e < epochs; e++) {
      for (let i = BATCH - 1; i > 0; i--) {
        const j = (this.rng() * (i + 1)) | 0;
        [order[i], order[j]] = [order[j], order[i]];
      }
      let epochKl = 0;
      for (let m = 0; m < BATCH; m += MINIBATCH) {
        let mean = 0, sq = 0;
        for (let q = m; q < m + MINIBATCH; q++) { mean += adv[order[q]]; sq += adv[order[q]] ** 2; }
        mean /= MINIBATCH;
        const std = Math.sqrt(Math.max(sq / MINIBATCH - mean * mean, 0)) + 1e-8;
        for (let q = m; q < m + MINIBATCH; q++) {
          const i = order[q], a = actions[i], A = (adv[i] - mean) / std;
          softmax(this.policy.forward(obs, i * OBS_SIZE), probs);
          const newLogp = Math.log(probs[a] + 1e-10), logRatio = newLogp - logp[i], ratio = Math.exp(logRatio);
          let H = 0;
          for (let j = 0; j < N_ACT; j++) H -= probs[j] * Math.log(probs[j] + 1e-10);
          // The clipped branch is flat, so it contributes no policy gradient.
          const clipped = A > 0 ? ratio > 1 + clip : ratio < 1 - clip;
          const dLogp = clipped ? 0 : -A * ratio;
          for (let j = 0; j < N_ACT; j++) {
            const dEntropy = -probs[j] * (Math.log(probs[j] + 1e-10) + H);
            dLogits[j] = dLogp * ((j === a ? 1 : 0) - probs[j]) - entCoef * dEntropy;
          }
          this.policy.backward(dLogits);
          dValue[0] = this.critic.forward(obs, i * OBS_SIZE)[0] - ret[i];
          this.critic.backward(dValue);
          epochKl += ratio - 1 - logRatio;
          ent += H;
          vLoss += 0.5 * dValue[0] ** 2;
          count++;
        }
        this.policyOpt.step(lr, 1 / MINIBATCH);
        this.criticOpt.step(lr, 1 / MINIBATCH);
      }
      kl = epochKl / BATCH;
      if (kl > 0.03) break; // the policy has moved far enough for this batch
    }
    return { kl, entropy: ent / count, valueLoss: vLoss / count };
  }

  iterate() {
    this.collect();
    const learn = this.update();
    this.feedback.train(this.obs, this.actions);
    this.iterations++;
    return { ...learn, ...this.report() };
  }

  // What the agent has been doing lately, averaged over recent episodes.
  report() {
    const eps = this.episodes, width = SIGNALS.length + this.rewards.rules.length + 1;
    const average = (list) => {
      const out = new Array(width).fill(0);
      for (const e of list) for (let j = 0; j < width; j++) out[j] += e.hits[j] / list.length;
      return out;
    };
    const wins = eps.filter((e) => e.outcome === 'goal'), losses = eps.filter((e) => e.outcome !== 'goal');
    const rate = (list, outcome) => (list.length ? list.filter((e) => e.outcome === outcome).length / list.length : 0);
    return {
      steps: this.steps,
      episodes: eps.length,
      goalRate: rate(eps, 'goal'),
      deathRate: rate(eps, 'death'),
      timeoutRate: rate(eps, 'timeout'),
      meanReturn: eps.reduce((a, e) => a + e.ret, 0) / (eps.length || 1),
      meanLength: eps.reduce((a, e) => a + e.length, 0) / (eps.length || 1),
      hits: average(eps),
      winHits: wins.length ? average(wins) : null,
      lossHits: losses.length ? average(losses) : null,
      wins: wins.length,
      losses: losses.length,
      perLevel: this.levels.map((L, k) => {
        const mine = eps.filter((e) => e.level === k);
        return { id: L.id, goalRate: rate(mine, 'goal'), episodes: mine.length };
      }),
    };
  }

  exportBrain() {
    return { policy: Array.from(this.policy.params), critic: Array.from(this.critic.params), steps: this.steps, returnVar: this.returnVar };
  }

  importBrain(b) {
    if (!isBrain(b)) throw new Error('This brain doesn’t fit this version of the game.');
    this.resetBrain();
    this.policy.params.set(b.policy);
    this.critic.params.set(b.critic);
    this.steps = b.steps;
    this.returnVar = b.returnVar;
  }
}

const paramCount = (out) => (OBS_SIZE + 1) * HIDDEN + (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * out;
const finite = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
export const isBrain = (b) =>
  !!b && finite(b.policy, paramCount(N_ACT)) && finite(b.critic, paramCount(1)) && Number.isFinite(b.steps) &&
  (b.returnVar === null || Number.isFinite(b.returnVar));

