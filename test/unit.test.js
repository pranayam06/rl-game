import test from 'node:test';
import assert from 'node:assert/strict';
import { MLP, makeRng } from '../src/nn.js';
import { Env, compileLevel, levelProblem, OBS_SIZE, SIG } from '../src/env.js';
import { PRESETS, blankLevel, parseLevel, setCell } from '../src/levels.js';
import { RewardFn, defaultRewards, RECIPES } from '../src/rewards.js';
import { PPO, isBrain } from '../src/ppo.js';

const run = (env, action, n) => {
  const total = new Float64Array(env.signals.length);
  for (let i = 0; i < n; i++) {
    const done = env.step(action);
    env.signals.forEach((v, j) => (total[j] += v));
    if (done) break;
  }
  return total;
};
const corridor = (row) => parseLevel({ w: row.length, h: 4, rows: ['#'.repeat(row.length), row, '#'.repeat(row.length), '#'.repeat(row.length)] });

test('backprop matches numerical gradients', () => {
  const rng = makeRng(3), net = new MLP([5, 7, 6, 3], rng), x = Float32Array.from({ length: 5 }, rng), c = [0.3, -1, 0.7];
  const loss = () => net.forward(x).reduce((s, v, i) => s + c[i] * v, 0);
  loss();
  net.backward(Float32Array.from(c));
  for (let i = 0; i < net.params.length; i += 3) {
    const p = net.params[i], h = 1e-2;
    net.params[i] = p + h; const up = loss();
    net.params[i] = p - h; const down = loss();
    net.params[i] = p;
    assert.ok(Math.abs((up - down) / (2 * h) - net.grads[i]) < 2e-3, `param ${i}`);
  }
});

test('every built-in level is valid and solvable', () => {
  for (const l of PRESETS) {
    assert.doesNotThrow(() => parseLevel(l), l.name);
    assert.equal(levelProblem(l), null, l.name);
  }
});

test('level problems are reported', () => {
  const l = blankLevel();
  for (let y = 0; y < l.h; y++) setCell(l.rows, 8, y, '#');
  assert.match(levelProblem(l), /reached/);
  assert.throws(() => parseLevel({ w: 3, h: 3 }));
  assert.throws(() => parseLevel({ ...l, rows: l.rows.map(() => '<') }));
});

test('observations are finite and fill the vector', () => {
  for (const l of PRESETS) {
    const env = new Env(compileLevel(l), {}, makeRng(1)), rng = makeRng(2);
    env.obs.fill(NaN);
    for (let i = 0; i < 500; i++) {
      if (env.step((rng() * 9) | 0)) env.reset();
      assert.equal(env.obs.length, OBS_SIZE);
      assert.ok(env.obs.every((v) => Number.isFinite(v) && Math.abs(v) < 3));
      assert.notEqual(env.L.tiles[env.tile], '#');
    }
  }
});

test('observations stay finite exactly on tile edges', () => {
  const env = new Env(compileLevel(PRESETS[0]));
  for (const [x, y] of [[1, 1], [0.3, 1], [2.5, 2], [2, 2.5]]) {
    Object.assign(env, { x, y });
    assert.ok(env.observe().every(Number.isFinite), `${x},${y}`);
  }
});

test('walking to the goal, into spikes, and into a wall', () => {
  let env = new Env(compileLevel(corridor('S.......G')));
  let s = run(env, 1, 100);
  assert.equal(env.outcome, 'goal');
  assert.ok(Math.abs(s[SIG.pathProgress] - 7.6) < 0.5);
  env = new Env(compileLevel(corridor('S..^....G')));
  run(env, 1, 100);
  assert.equal(env.outcome, 'death');
  env = new Env(compileLevel(corridor('GS..#....')), { maxSteps: 50 });
  s = run(env, 1, 100);
  assert.equal(env.outcome, 'timeout');
  assert.ok(s[SIG.bump] > 20);
  assert.ok(s[SIG.idle] > 20);
});

test('a locked goal opens only after every coin, and guides toward coins first', () => {
  const level = { ...corridor('oS...G.o'), lockGoal: true };
  const env = new Env(compileLevel(level));
  run(env, 1, 40);
  assert.equal(env.coinsTaken, 1);
  assert.equal(env.outcome, null);
  const s = run(env, 5, 80);
  assert.equal(env.coinsTaken, 2);
  assert.ok(s[SIG.pathProgress] > 5);
  run(env, 1, 60);
  assert.equal(env.outcome, 'goal');
});

test('progress reward cannot be farmed by going back and forth', () => {
  const env = new Env(compileLevel(PRESETS[1]), { maxSteps: 1000 });
  let sum = 0;
  const start = env.pathDist(env.x, env.y);
  for (let i = 0; i < 200; i++) { env.step(i % 20 < 10 ? 1 : 5); sum += env.signals[SIG.pathProgress]; }
  assert.ok(Math.abs(sum - (start - env.pathDist(env.x, env.y))) < 1e-2);
});

test('rules fire on their conditions, once or repeatedly', () => {
  const rule = (once) => ({ amount: -1, once, when: [{ metric: 'timeOnTile', op: '>', value: 0.5 }] });
  const env = new Env(compileLevel(PRESETS[0]));
  const fn = new RewardFn({ weights: {}, rules: [rule(true), rule(false)] });
  let total = 0;
  for (let i = 0; i < 20; i++) { env.step(0); total += fn.evaluate(env); }
  assert.equal(total, -1 - 15);
});

test('brains survive a round trip through JSON', () => {
  const make = () => new PPO({ levels: [PRESETS[0]], rewards: defaultRewards(), seed: 1 });
  const a = make(), b = make();
  a.iterate();
  const saved = JSON.parse(JSON.stringify(a.exportBrain()));
  assert.ok(isBrain(saved));
  b.importBrain(saved);
  assert.deepEqual(b.policy.params, a.policy.params);
  assert.ok(!isBrain({ policy: [1], critic: [], steps: 0 }));
});

// The point of the feedback feature: with no other reward, thumbs alone must change behaviour.
test('thumbs-down on standing still teaches the agent to move', () => {
  const idleShare = (ppo, n) => { let r; for (let i = 0; i < n; i++) r = ppo.iterate(); return r.hits[SIG.idle] / r.hits[SIG.step]; };
  const rewards = { weights: { ...RECIPES['Goal only'], goal: 0, idle: 0.1 }, rules: [], feedbackWeight: 0.3 };
  const ppo = new PPO({ levels: [PRESETS[0]], rewards, settings: { maxSteps: 60, randomStart: 0 }, seed: 5 });
  const lazy = idleShare(ppo, 20);
  assert.ok(lazy > 0.6, `should first learn to be lazy: ${lazy}`);
  ppo.setRewards({ ...rewards, weights: { ...rewards.weights, idle: 0 } });
  // React the way a player does: watch a few one-second clips, let it train, watch again.
  let after;
  for (let round = 0; round < 6; round++) {
    for (let clip = 0; clip < 8; clip++) {
      const first = clip * 250, moments = [];
      let still = 0;
      for (let i = first; i < first + 10; i++) {
        const obs = ppo.obs.slice(i * OBS_SIZE, (i + 1) * OBS_SIZE);
        if (Math.hypot(obs[34], obs[35]) < 0.1) still++;
        moments.push({ obs, action: ppo.actions[i] });
      }
      ppo.feedback.add(moments, still > 5 ? -1 : 1);
    }
    after = idleShare(ppo, 6);
  }
  assert.ok(after < lazy * 0.6, `idle share ${lazy} -> ${after}`);
});
