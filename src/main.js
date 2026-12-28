import { Env, compileLevel, levelProblem, ACTIONS, SIGNALS, STEP_SECONDS } from './env.js';
import { PRESETS, SIZES, TILES, blankLevel, newId, parseLevel, setCell } from './levels.js';
import { makePolicy, DEFAULT_SETTINGS, isBrain } from './ppo.js';
import { makeRng, softmax, sampleFrom, argmax } from './nn.js';
import { RewardFn, RECIPES, SIGNAL_INFO, METRIC_INFO, defaultRewards, parseRewards } from './rewards.js';
import { findInsights } from './insights.js';
import { ProgressChart } from './chart.js';
import { sizeCanvas, drawLevel, drawPatrol, drawTrail, drawAgent, CARROT, STICK } from './render.js';

const $ = (id) => document.getElementById(id);
const STORE = 'carrot-and-stick';
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
};
const signed = (v, digits = 2) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(digits);
const signClass = (v) => (v > 0 ? 'plus' : v < 0 ? 'minus' : '');

// ---------- State ----------

const state = { levels: [], current: null, multi: false, trainIds: [], rewards: null, settings: null, brains: [], autosave: null };
const ui = { mode: 'watch', tool: '#', tab: 'rewards', running: false, report: null, heat: [], thumbs: { good: 0, bad: 0 } };

function parseSettings(raw) {
  const limits = { lr: [1e-5, 0.01], gamma: [0.8, 0.999], lambda: [0.5, 1], clip: [0.05, 0.5], entropy: [0, 0.1], epochs: [1, 10], maxSteps: [50, 1000], randomStart: [0, 0.9] };
  return Object.fromEntries(Object.entries(DEFAULT_SETTINGS).map(([k, d]) => {
    const v = raw?.[k];
    return [k, Number.isFinite(v) ? Math.min(limits[k][1], Math.max(limits[k][0], v)) : d];
  }));
}

function restore() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(STORE)) ?? {}; } catch { /* unreadable save: start fresh */ }
  state.levels = (Array.isArray(saved.levels) ? saved.levels : []).flatMap((l) => { try { return [parseLevel(l)]; } catch { return []; } });
  if (!state.levels.length) state.levels = structuredClone(PRESETS);
  state.current = state.levels.some((l) => l.id === saved.current) ? saved.current : state.levels[0].id;
  state.multi = !!saved.multi;
  state.trainIds = Array.isArray(saved.trainIds) ? saved.trainIds : [];
  state.rewards = saved.rewards ? parseRewards(saved.rewards) : defaultRewards();
  state.settings = parseSettings(saved.settings);
  state.brains = (Array.isArray(saved.brains) ? saved.brains : []).filter((b) => isBrain(b.brain));
  state.autosave = isBrain(saved.autosave) ? saved.autosave : null;
}

let saveTimer;
function save() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveNow, 400);
}
function saveNow() {
  try {
    localStorage.setItem(STORE, JSON.stringify(state));
    return true;
  } catch {
    toast('Browser storage is full. Delete a saved brain, or export your work to a file.');
    return false;
  }
}
addEventListener('pagehide', saveNow);

const level = () => state.levels.find((l) => l.id === state.current);
const trainingLevels = () => {
  const picked = state.multi ? state.levels.filter((l) => state.trainIds.includes(l.id)) : [level()];
  return picked.length ? picked : [level()];
};
const trainingProblem = () => {
  for (const l of trainingLevels()) {
    const p = levelProblem(l);
    if (p) return trainingLevels().length > 1 ? `${l.name}: ${p}` : p;
  }
  return null;
};
// Five significant digits is plenty for a policy, and keeps saves small.
const slim = (b) => ({ ...b, policy: b.policy.map((v) => +v.toPrecision(5)), critic: b.critic.map((v) => +v.toPrecision(5)) });

// ---------- Trainer ----------

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const send = (type, data = {}) => worker.postMessage({ type, ...data });
const policy = makePolicy(makeRng());
const brainWaiters = new Map();
const askBrain = () => new Promise((resolve) => {
  const tag = newId();
  brainWaiters.set(tag, resolve);
  send('exportBrain', { tag });
});
let lastAutosave = 0;

worker.onerror = (e) => { setRunning(false); toast(`Training stopped: ${e.message}`); };
worker.onmessage = ({ data }) => {
  if (data.type === 'policy') { policy.params.set(data.params); $('s-steps').textContent = data.steps.toLocaleString(); }
  if (data.type === 'brain') { brainWaiters.get(data.tag)?.(slim(data.brain)); brainWaiters.delete(data.tag); }
  if (data.type === 'feedback') { ui.thumbs = data.counts; if (ui.tab === 'thumbs') renderPanel(); }
  if (data.type === 'iteration') {
    policy.params.set(data.params);
    ui.heat = data.heat;
    ui.report = data.report;
    if (data.report.episodes) {
      chart.add({ steps: data.report.steps, goalRate: data.report.goalRate, ret: data.report.meanReturn });
    }
    renderReport();
    if (Date.now() - lastAutosave > 15000) autosave();
  }
};

async function autosave() {
  lastAutosave = Date.now();
  state.autosave = await askBrain();
  save();
}

function setRunning(on) {
  if (on && trainingProblem()) on = false;
  if (ui.running && !on) autosave();
  ui.running = on;
  send('run', { on });
  $('train').textContent = on ? 'Pause training' : 'Start training';
  $('train').classList.toggle('on', on);
}

// Called after anything that changes which levels are trained, or what they look like.
let sentLevels = '';
function levelsChanged() {
  save();
  const problem = trainingProblem();
  $('problem').hidden = !problem;
  $('problem').textContent = problem ?? '';
  $('train').disabled = !!problem;
  resetWatch();
  if (problem) { setRunning(false); return; }
  const now = JSON.stringify(trainingLevels().map(({ name, ...rest }) => rest));
  if (now === sentLevels) return;
  sentLevels = now;
  clearReport();
  send('levels', { levels: trainingLevels() });
}

function clearReport() {
  ui.report = null;
  ui.heat = [];
  renderReport();
}

function rewardsChanged() {
  save();
  send('rewards', { rewards: state.rewards });
  viewReward.configure(state.rewards);
  if (ui.report) chart.mark(ui.report.steps);
  renderInsights();
}

// ---------- Watching and driving ----------

const canvas = $('canvas'), g = canvas.getContext('2d');
const viewRng = makeRng(), probs = new Float32Array(ACTIONS.length), viewReward = new RewardFn(defaultRewards());
let view = null; // the episode on screen

function resetWatch() {
  const usable = !levelProblem(level());
  view = usable ? { env: new Env(compileLevel(level()), { maxSteps: state.settings.maxSteps }, viewRng) } : null;
  if (view) startTry();
}

function startTry() {
  view.env.opts.maxSteps = state.settings.maxSteps;
  view.env.reset();
  viewReward.reset();
  Object.assign(view, { trail: [{ x: view.env.x, y: view.env.y, r: 0 }], pops: [], total: 0, hits: new Float64Array(SIGNALS.length + state.rewards.rules.length), moments: [], clock: 0, endedAt: 0, waiting: ui.mode === 'drive' });
  snapshot();
  renderTally();
}

const snapshot = () => { view.from = { x: view.env.x, y: view.env.y, patrols: view.env.patrols.map((p) => ({ x: p.x, y: p.y })) }; };

const held = new Set();
const KEYS = { ArrowRight: [1, 0], KeyD: [1, 0], ArrowLeft: [-1, 0], KeyA: [-1, 0], ArrowDown: [0, 1], KeyS: [0, 1], ArrowUp: [0, -1], KeyW: [0, -1] };
function drivenAction() {
  let x = 0, y = 0;
  for (const k of held) { x += KEYS[k][0]; y += KEYS[k][1]; }
  x = Math.sign(x); y = Math.sign(y);
  return ACTIONS.findIndex(([ax, ay]) => Math.sign(ax) === x && Math.sign(ay) === y);
}

function advance() {
  const { env } = view;
  let action;
  if (ui.mode === 'drive') action = drivenAction();
  else {
    const logits = policy.forward(env.obs);
    action = $('greedy').checked ? argmax(logits) : sampleFrom(softmax(logits, probs), viewRng);
    view.moments.push({ obs: env.obs.slice(), action });
    if (view.moments.length > 10) view.moments.shift();
  }
  snapshot();
  const done = env.step(action), r = viewReward.evaluate(env);
  view.total += r;
  viewReward.hits.forEach((h, i) => (view.hits[i] += h));
  view.trail.push({ x: env.x, y: env.y, r });
  if (Math.abs(r) >= 0.8) view.pops.push({ x: env.x, y: env.y, text: signed(r, 1), up: r > 0, born: performance.now() });
  if (done) view.endedAt = performance.now();
  renderTally();
}

const nameOf = (i) => (i < SIGNALS.length ? SIGNAL_INFO[SIGNALS[i]].label : `Rule ${i - SIGNALS.length + 1}`);
const weightOf = (i) => (i < SIGNALS.length ? state.rewards.weights[SIGNALS[i]] : state.rewards.rules[i - SIGNALS.length]?.amount ?? 0);

function renderTally() {
  const endings = { goal: 'Reached the goal', death: 'Died', timeout: 'Ran out of time' };
  const parts = Array.from(view.hits, (h, i) => ({ name: nameOf(i), v: h * weightOf(i) })).filter((p) => Math.abs(p.v) >= 0.005);
  parts.sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  $('tally').replaceChildren(
    el('strong', {}, `${endings[view.env.outcome] ?? 'This try'}: ${signed(view.total)}`),
    ...parts.slice(0, 5).map((p) => el('span', {}, `${p.name} `, el('span', { className: signClass(p.v) }, signed(p.v)))),
  );
}

let lastFrame = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  const L = level(), board = $('board'), { cell, dpr } = sizeCanvas(canvas, L, board.clientWidth, board.clientHeight);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const live = ui.mode !== 'build' && view;
  const heat = ui.mode === 'watch' && $('heat').checked ? ui.heat.find((h) => h.id === L.id) : null;
  if (!live) { drawLevel(g, L, cell); return; }

  const { env } = view;
  if (view.endedAt) {
    if (now - view.endedAt > 900) startTry();
  } else if (!view.waiting) {
    view.clock += dt * (ui.mode === 'watch' ? +$('speed').value : 1);
    while (view.clock >= STEP_SECONDS && !view.endedAt) { view.clock -= STEP_SECONDS; advance(); }
  }
  const k = view.endedAt ? 1 : Math.min(1, view.clock / STEP_SECONDS), mix = (a, b) => a + (b - a) * k;
  drawLevel(g, L, cell, { taken: env.taken, goalOpen: env.goalOpen, patrols: false, heat });
  drawTrail(g, view.trail.slice(0, view.endedAt ? undefined : -1), cell);
  env.patrols.forEach((p, i) => drawPatrol(g, mix(view.from.patrols[i].x, p.x) * cell, mix(view.from.patrols[i].y, p.y) * cell, cell));
  drawAgent(g, mix(view.from.x, env.x), mix(view.from.y, env.y), env.vx, env.vy, cell, env.outcome);
  view.pops = view.pops.filter((p) => now - p.born < 1000);
  g.textAlign = 'center';
  g.font = `700 ${Math.max(13, cell * 0.5)}px system-ui`;
  g.lineWidth = 4;
  g.strokeStyle = '#fff';
  for (const p of view.pops) {
    const age = (now - p.born) / 1000, x = Math.min(L.w - 0.8, Math.max(0.8, p.x)) * cell, y = Math.max(0.5, p.y - 0.6 - age * 0.6) * cell;
    g.globalAlpha = 1 - age ** 3;
    g.fillStyle = p.up ? CARROT : STICK;
    g.strokeText(p.text, x, y);
    g.fillText(p.text, x, y);
  }
  g.globalAlpha = 1;
}

function giveFeedback(label) {
  if (ui.mode !== 'watch' || !view?.moments.length) return;
  send('feedback', { moments: view.moments, label });
  view.moments = []; // the same second can't be judged twice
  view.pops.push({ x: view.env.x, y: view.env.y, text: label > 0 ? '👍' : '👎', up: label > 0, born: performance.now() });
  if (!ui.running) toast('Noted. It will learn from this when training runs.');
}

// ---------- Building ----------

const TOOLS = [
  ...['#', '^', 'o', 'c', '*', '~', 'h', 'v', 'S', 'G'].map((t) => ({ id: t, label: TILES[t] })),
  { id: 'A', label: 'Zone A', zone: true }, { id: 'B', label: 'Zone B', zone: true }, { id: 'C', label: 'Zone C', zone: true },
  { id: '.', label: 'Eraser' },
];
let undo = [], painting = null;

function paint(x, y, tool) {
  const L = level();
  if (x < 0 || y < 0 || x >= L.w || y >= L.h) return;
  if ('ABC'.includes(tool)) { setCell(L.zones, x, y, tool); return; }
  if (tool === '.') setCell(L.zones, x, y, '.');
  if (tool === 'S') L.rows = L.rows.map((r) => r.replace('S', '.'));
  setCell(L.rows, x, y, tool);
}

// Paints every tile between two points, so fast drags leave no gaps.
function paintLine(a, b, tool) {
  const n = Math.max(Math.abs(b.x - a.x), Math.abs(b.y - a.y), 1);
  for (let i = 0; i <= n; i++) paint(Math.round(a.x + ((b.x - a.x) * i) / n), Math.round(a.y + ((b.y - a.y) * i) / n), tool);
}

const cellAt = (e) => {
  const box = canvas.getBoundingClientRect(), L = level();
  return { x: Math.floor(((e.clientX - box.left) / box.width) * L.w), y: Math.floor(((e.clientY - box.top) / box.height) * L.h) };
};
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  if (ui.mode !== 'build' || e.button === 1) return;
  canvas.setPointerCapture(e.pointerId);
  undo.push({ id: state.current, rows: level().rows.slice(), zones: level().zones.slice() });
  if (undo.length > 100) undo.shift();
  painting = { tool: e.button === 2 ? '.' : ui.tool, last: cellAt(e) };
  paintLine(painting.last, painting.last, painting.tool);
});
canvas.addEventListener('pointermove', (e) => {
  if (!painting) return;
  const at = cellAt(e);
  paintLine(painting.last, at, painting.tool);
  painting.last = at;
});
const endStroke = () => { if (painting) { painting = null; levelsChanged(); } };
canvas.addEventListener('pointerup', endStroke);
canvas.addEventListener('pointercancel', endStroke);

function undoPaint() {
  const last = undo.pop(), target = last && state.levels.find((l) => l.id === last.id);
  if (!target) return;
  Object.assign(target, { rows: last.rows, zones: last.zones });
  if (target.id !== state.current) selectLevel(target.id);
  else levelsChanged();
}

function setMode(mode) {
  ui.mode = mode;
  for (const b of $('modes').children) b.setAttribute('aria-pressed', b.dataset.mode === mode);
  canvas.classList.toggle('build', mode === 'build');
  $('watch-bar').hidden = mode !== 'watch';
  $('drive-hint').hidden = mode !== 'drive';
  $('tally').hidden = mode === 'build';
  renderTools();
  held.clear();
  if (view) startTry();
}

function renderTools() {
  if (!$('tools').childElementCount) {
    for (const t of TOOLS) {
      const icon = el('canvas', { width: 44, height: 44 });
      const mini = { w: 1, h: 1, rows: [t.zone ? '.' : t.id], zones: [t.zone ? t.id : '.'] };
      drawLevel(icon.getContext('2d'), mini, 44);
      const b = el('button', { onclick: () => { ui.tool = t.id; setMode('build'); } }, icon, t.label);
      b.dataset.tool = t.id;
      $('tools').append(b);
    }
  }
  for (const b of $('tools').children) b.setAttribute('aria-pressed', ui.mode === 'build' && b.dataset.tool === ui.tool);
}

function selectLevel(id) {
  state.current = id;
  renderLevels();
  levelsChanged();
}

function renderLevels() {
  const L = level();
  $('levels').replaceChildren(...state.levels.map((l) => {
    const pick = el('button', { onclick: () => selectLevel(l.id) }, l.name);
    pick.setAttribute('aria-current', l.id === state.current);
    const li = el('li');
    if (state.multi) {
      const box = el('input', { type: 'checkbox', checked: trainingLevels().includes(l), onchange: () => {
        const ids = new Set(trainingLevels().map((t) => t.id));
        if (box.checked) ids.add(l.id); else ids.delete(l.id);
        state.trainIds = [...ids];
        renderLevels();
        levelsChanged();
      } });
      box.setAttribute('aria-label', `Train on ${l.name}`);
      li.append(box);
    }
    const rate = el('span', { className: 'rate' });
    rate.dataset.level = l.id;
    li.append(pick, rate);
    return li;
  }));
  $('level-name').value = L.name;
  $('lock').checked = L.lockGoal;
  $('delete-level').disabled = state.levels.length < 2;
  renderRates();
}

function renderRates() {
  for (const r of $('levels').querySelectorAll('.rate')) {
    const p = ui.report?.perLevel.find((q) => q.id === r.dataset.level);
    r.textContent = p?.episodes ? `${Math.round(p.goalRate * 100)}%` : '';
  }
}

function addLevel(l) {
  state.levels.push(l);
  selectLevel(l.id);
  setMode('build');
}

// ---------- Reports ----------

const chart = new ProgressChart($('chart'));

function renderReport() {
  const r = ui.report;
  $('s-goal').textContent = r?.episodes ? `${Math.round(r.goalRate * 100)}%` : '–';
  $('s-time').textContent = r?.episodes ? `${(r.meanLength * STEP_SECONDS).toFixed(1)} s` : '–';
  if (r) $('s-steps').textContent = r.steps.toLocaleString();
  renderRates();
  renderInsights();
  renderObserved();
  if ($('table').open) renderTable();
}

function renderTable() {
  $('table').querySelector('tbody').replaceChildren(...chart.points.slice(-10).reverse().map((p) =>
    el('tr', {}, el('td', {}, p.steps.toLocaleString()), el('td', {}, `${Math.round(p.goalRate * 100)}%`), el('td', {}, p.ret.toFixed(1)))));
}

let shownInsights = null;
function renderInsights() {
  const list = findInsights(ui.report, state.rewards), key = JSON.stringify(list);
  if (key === shownInsights) return; // keep buttons stable under the pointer
  shownInsights = key;
  if (!list.length) {
    $('insights').replaceChildren(el('p', { className: 'hint' }, ui.report?.episodes >= 15
      ? 'No bad habits stand out. Watch a few tries and judge for yourself.'
      : 'Start training. Habits worth rewarding or punishing will show up here.'));
    return;
  }
  $('insights').replaceChildren(...list.map(({ text, fix }) => {
    const box = el('div', { className: 'insight' }, el('p', {}, text));
    if (fix) {
      box.append(el('button', { onclick: () => {
        const before = state.rewards.weights[fix.signal];
        setWeight(fix.signal, fix.value);
        toast(`“${SIGNAL_INFO[fix.signal].label}” is now ${signed(fix.value)}.`, () => setWeight(fix.signal, before));
      } }, `${fix.label} (${signed(state.rewards.weights[fix.signal]) || 0} → ${signed(fix.value)})`));
    }
    return box;
  }));
}

function setWeight(signal, value) {
  state.rewards.weights[signal] = value;
  rewardsChanged();
  if (ui.tab === 'rewards') renderPanel();
}

// ---------- Right-hand panel ----------

const panel = $('panel');
let observed = []; // [{ node, index, weight }] rows to refresh as reports arrive

function renderObserved() {
  const r = ui.report;
  for (const { node, index, weight } of observed) {
    const count = r?.episodes ? r.hits[index] : undefined;
    if (count === undefined) { node.replaceChildren(); continue; }
    const v = count * weight();
    node.replaceChildren(
      el('span', {}, `Seen ${Math.abs(count) < 10 ? count.toFixed(1) : Math.round(count)} a try`),
      weight() ? el('span', { className: signClass(v) }, `${signed(v)} a try`) : '',
    );
  }
}

// A labelled slider and number box that stay in sync.
function weightRow({ label, unit, hint, max, get, set, index }) {
  const step = max > 2 ? 0.1 : max > 0.3 ? 0.01 : 0.001;
  const range = el('input', { type: 'range', min: -max, max, step, value: get() });
  const number = el('input', { type: 'number', step: 'any', value: get() });
  range.setAttribute('aria-label', `${label} slider`);
  number.setAttribute('aria-label', label);
  const seen = el('div', { className: 'seen' });
  const row = el('div', { className: 'rw', title: hint ?? '' }, el('div', { className: 'name' }, `${label} `, el('small', {}, unit)), number, range, el('span'), seen);
  const tone = () => { row.classList.toggle('pos', get() > 0); row.classList.toggle('neg', get() < 0); };
  range.oninput = () => {
    let v = +range.value;
    if (Math.abs(v) < max * 0.03) v = 0; // easy to land on zero
    set(v); number.value = v; tone(); renderObserved();
  };
  range.onchange = rewardsChanged;
  number.onchange = () => {
    const v = Number.isFinite(number.valueAsNumber) ? Math.max(-100, Math.min(100, number.valueAsNumber)) : 0;
    set(v); number.value = v; range.value = v; tone(); renderObserved(); rewardsChanged();
  };
  tone();
  observed.push({ node: seen, index, weight: get });
  return row;
}

const panels = {
  rewards() {
    const recipe = el('select', { onchange: () => {
      const before = state.rewards.weights;
      state.rewards.weights = { ...RECIPES[recipe.value] };
      rewardsChanged();
      renderPanel();
      toast('Rewards replaced.', () => { state.rewards.weights = before; rewardsChanged(); renderPanel(); });
    } }, el('option', { value: '', disabled: true, selected: true }, 'Start from a recipe…'), ...Object.keys(RECIPES).map((k) => el('option', {}, k)));
    const out = [el('p', { className: 'hint' }, 'Right of center rewards it, left punishes it. Changes apply while it trains.'), recipe];
    let group = '';
    SIGNALS.forEach((s, index) => {
      const info = SIGNAL_INFO[s];
      if (info.group !== group) out.push(el('h2', {}, (group = info.group)));
      out.push(weightRow({ ...info, index, get: () => state.rewards.weights[s], set: (v) => (state.rewards.weights[s] = v) }));
    });
    return out;
  },

  rules() {
    const { rules } = state.rewards;
    const changed = () => { rewardsChanged(); clearReport(); if (view) startTry(); };
    const redraw = () => { changed(); renderPanel(); };
    const condition = (rule, c, i) => {
      const metric = el('select', { onchange: () => { c.metric = metric.value; redraw(); } },
        ...Object.entries(METRIC_INFO).map(([k, m]) => el('option', { value: k, selected: k === c.metric }, m.label)));
      const op = el('select', { className: 'op', onchange: () => { c.op = op.value; changed(); } },
        el('option', { value: '>', selected: c.op === '>' }, 'above'), el('option', { value: '<', selected: c.op === '<' }, 'below'));
      const value = el('input', { type: 'number', step: 'any', value: c.value, onchange: () => { c.value = value.valueAsNumber || 0; value.value = c.value; changed(); } });
      metric.setAttribute('aria-label', 'Measure');
      op.setAttribute('aria-label', 'Comparison');
      value.setAttribute('aria-label', 'Threshold');
      return el('div', { className: 'row' }, i ? 'and' : 'When', metric, op, value, el('span', { className: 'unit' }, METRIC_INFO[c.metric].unit));
    };
    const cards = rules.map((rule, r) => {
      const amount = el('input', { type: 'number', step: 'any', value: rule.amount, onchange: () => { rule.amount = Math.max(-100, Math.min(100, amount.valueAsNumber || 0)); amount.value = rule.amount; changed(); } });
      amount.setAttribute('aria-label', 'Reward amount');
      const often = el('select', { onchange: () => { rule.once = often.value === 'once'; changed(); } },
        el('option', { value: 'step', selected: !rule.once }, 'every step'), el('option', { value: 'once', selected: rule.once }, 'once per try'));
      often.setAttribute('aria-label', 'How often');
      const seen = el('div', { className: 'seen hint' });
      observed.push({ node: seen, index: SIGNALS.length + r, weight: () => rule.amount });
      return el('div', { className: 'rule' },
        el('strong', {}, `Rule ${r + 1}`),
        ...rule.when.map((c, i) => condition(rule, c, i)),
        el('div', { className: 'row' }, 'give', amount, often),
        seen,
        el('div', { className: 'row' },
          el('button', { onclick: () => {
            if (rule.when.length > 1) rule.when.pop(); else rule.when.push({ metric: 'speed', op: '<', value: 1 });
            redraw();
          } }, rule.when.length > 1 ? 'Remove second condition' : 'Add a condition'),
          el('button', { onclick: () => { rules.splice(r, 1); redraw(); } }, 'Delete')));
    });
    return [
      el('p', { className: 'hint' }, 'Spotted a habit the sliders don’t cover? Describe it here. Use a negative number to punish it.'),
      ...cards,
      el('button', { disabled: rules.length >= 12, onclick: () => { rules.push({ amount: -0.05, once: false, when: [{ metric: 'timeOnTile', op: '>', value: 1 }] }); redraw(); } }, 'Add a rule'),
    ];
  },

  thumbs() {
    return [
      el('p', { className: 'hint' }, 'While watching, press G for good or B for bad. It judges the last second of play, learns what you like, and turns that into extra reward.'),
      el('p', { className: 'big' }, `👍 ${ui.thumbs.good}   👎 ${ui.thumbs.bad}`),
      el('h2', {}, 'How much your opinion counts'),
      weightRow({ label: 'Thumbs strength', unit: 'per step', max: 0.5, index: SIGNALS.length + state.rewards.rules.length, get: () => state.rewards.feedbackWeight, set: (v) => (state.rewards.feedbackWeight = Math.max(0, v)) }),
      el('p', { className: 'hint' }, 'Give a mix of both, and keep reacting as it changes. Thumbs are not saved when you close the page.'),
      el('button', { disabled: !ui.thumbs.good && !ui.thumbs.bad, onclick: () => send('clearFeedback') }, 'Clear all thumbs'),
    ];
  },

  brain() {
    const fields = [
      ['maxSteps', 'Time limit', 50, 1000, 10, (v) => `${(v * STEP_SECONDS).toFixed(0)} s`, 'How long a try lasts before it runs out of time.'],
      ['randomStart', 'Random starting spots', 0, 0.9, 0.05, (v) => `${Math.round(v * 100)}%`, 'Share of practice tries that begin somewhere random. Helps on long levels. These tries are left out of the results.'],
      ['entropy', 'Curiosity (entropy bonus)', 0, 0.1, 0.002, (v) => v.toFixed(3), 'Higher keeps it experimenting. Lower lets it settle.'],
      ['gamma', 'Foresight (gamma)', 0.8, 0.999, 0.001, (v) => v.toFixed(3), 'How much future rewards matter now.'],
      ['lr', 'Learning rate', 0.0001, 0.003, 0.0001, (v) => v.toFixed(4), 'Bigger learns faster but can become unstable.'],
      ['clip', 'PPO clip range', 0.05, 0.5, 0.01, (v) => v.toFixed(2), 'Limits how far one update can move the policy.'],
      ['epochs', 'Passes per batch', 1, 10, 1, (v) => `${v}`, 'How many times each batch of practice is reused.'],
    ];
    return [
      el('h2', {}, 'Saved brains'),
      el('p', { className: 'hint' }, 'Save before a risky reward change, or try a trained brain on a new level.'),
      ...state.brains.map((b, i) => el('div', { className: 'brain' },
        el('span', { title: b.name }, b.name),
        el('button', { onclick: () => loadBrain(b.brain, `Loaded ${b.name}.`) }, 'Load'),
        el('button', { onclick: () => {
          state.brains.splice(i, 1); save(); renderPanel();
          toast('Brain deleted.', () => { state.brains.splice(i, 0, b); save(); renderPanel(); });
        } }, 'Delete'))),
      el('button', { disabled: state.brains.length >= 10, onclick: async () => {
        const brain = await askBrain();
        state.brains.push({ name: `${level().name}, ${brain.steps.toLocaleString()} steps`, brain });
        if (!saveNow()) state.brains.pop();
        renderPanel();
      } }, 'Save current brain'),
      el('h2', {}, 'How it learns'),
      ...fields.map(([key, label, min, max, step, format, hint]) => {
        const value = el('span', { className: 'impact' }, format(state.settings[key]));
        const input = el('input', { type: 'range', min, max, step, value: state.settings[key] });
        input.setAttribute('aria-label', label);
        input.oninput = () => { state.settings[key] = +input.value; value.textContent = format(+input.value); };
        input.onchange = () => { save(); send('settings', { settings: state.settings }); };
        const row = el('div', { className: 'rw' }, el('div', { className: 'name' }, label), value, input, el('span'), el('div', { className: 'seen' }, hint));
        return row;
      }),
      el('button', { onclick: () => { state.settings = { ...DEFAULT_SETTINGS }; save(); send('settings', { settings: state.settings }); renderPanel(); } }, 'Restore defaults'),
    ];
  },
};

function renderPanel() {
  const top = panel.scrollTop;
  observed = [];
  panel.replaceChildren(...panels[ui.tab]());
  for (const b of $('tabs').children) b.setAttribute('aria-pressed', b.dataset.tab === ui.tab);
  renderObserved();
  panel.scrollTop = top;
}

async function loadBrain(brain, message) {
  const before = await askBrain();
  const use = (b) => { send('importBrain', { brain: b }); state.autosave = b; chart.clear(); clearReport(); save(); };
  use(brain);
  toast(message, () => use(before));
}

// ---------- Page controls ----------

let toastTimer;
function toast(message, onUndo) {
  const t = $('toast');
  t.replaceChildren(message);
  if (onUndo) t.append(el('button', { onclick: () => { t.hidden = true; onUndo(); } }, 'Undo'));
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), onUndo ? 8000 : 4000);
}

$('train').onclick = () => { setRunning(!ui.running); if (ui.running && ui.mode === 'build') setMode('watch'); };
$('reset').onclick = async () => {
  const before = await askBrain();
  send('resetBrain');
  state.autosave = null;
  chart.clear();
  clearReport();
  save();
  toast('It has forgotten everything.', () => { send('importBrain', { brain: before }); state.autosave = before; save(); });
};
for (const b of $('modes').children) b.onclick = () => { setMode(b.dataset.mode); b.blur(); };
for (const b of $('tabs').children) b.onclick = () => { ui.tab = b.dataset.tab; panel.scrollTop = 0; renderPanel(); };
$('good').onclick = () => giveFeedback(1);
$('bad').onclick = () => giveFeedback(-1);
$('table').ontoggle = renderTable;
$('multi').onchange = () => { state.multi = $('multi').checked; if (state.multi && !state.trainIds.length) state.trainIds = [state.current]; renderLevels(); levelsChanged(); };
$('lock').onchange = () => { level().lockGoal = $('lock').checked; levelsChanged(); };
$('level-name').onchange = () => { level().name = $('level-name').value.trim() || 'Untitled level'; renderLevels(); save(); };
$('new-size').append(...Object.keys(SIZES).map((s) => el('option', { selected: s === 'Medium' }, s)));
$('new-level').onclick = () => addLevel(blankLevel('Untitled level', SIZES[$('new-size').value]));
$('copy-level').onclick = () => addLevel({ ...structuredClone(level()), id: newId(), name: `${level().name} copy`.slice(0, 60) });
$('delete-level').onclick = () => {
  const i = state.levels.indexOf(level()), [gone] = state.levels.splice(i, 1);
  selectLevel(state.levels[Math.min(i, state.levels.length - 1)].id);
  toast(`Deleted ${gone.name}.`, () => { state.levels.splice(i, 0, gone); selectLevel(gone.id); });
};

$('export').onclick = async () => {
  const data = { app: STORE, levels: state.levels, rewards: state.rewards, settings: state.settings, brain: await askBrain() };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  el('a', { href: url, download: 'carrot-and-stick.json' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$('import').onclick = () => $('file').click();
$('file').onchange = async () => {
  const [file] = $('file').files;
  $('file').value = '';
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (data?.app !== STORE || !Array.isArray(data.levels) || !data.levels.length) throw new Error('This file wasn’t exported from Carrot & Stick.');
    const levels = data.levels.map(parseLevel);
    if (data.brain && !isBrain(data.brain)) throw new Error('The brain in this file is damaged or from another version.');
    // Levels are added next to yours; a level you already have is replaced only if it is identical.
    for (const l of levels) {
      const mine = state.levels.find((m) => m.id === l.id);
      if (mine && JSON.stringify(parseLevel(mine)) === JSON.stringify(l)) continue;
      if (mine) l.id = newId();
      state.levels.push(l);
    }
    state.rewards = parseRewards(data.rewards);
    state.settings = parseSettings(data.settings);
    send('settings', { settings: state.settings });
    rewardsChanged();
    selectLevel(state.levels.find((m) => m.name === levels[0].name)?.id ?? state.current);
    renderPanel();
    if (data.brain) await loadBrain(data.brain, 'Imported levels, rewards and brain.');
    else toast('Imported levels and rewards.');
  } catch (e) {
    toast(e instanceof SyntaxError ? 'That file isn’t valid JSON.' : e.message);
  }
};

const typing = (e) => e.target.closest?.('input:not([type=checkbox]):not([type=range]), select, textarea');
addEventListener('keydown', (e) => {
  if (typing(e)) return;
  if ((e.metaKey || e.ctrlKey) && e.code === 'KeyZ' && !e.shiftKey) { e.preventDefault(); undoPaint(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (ui.mode === 'drive' && KEYS[e.code]) { e.preventDefault(); held.add(e.code); if (view) view.waiting = false; }
  if (ui.mode === 'watch' && !e.repeat && e.code === 'KeyG') giveFeedback(1);
  if (ui.mode === 'watch' && !e.repeat && e.code === 'KeyB') giveFeedback(-1);
});
addEventListener('keyup', (e) => held.delete(e.code));
addEventListener('blur', () => held.clear());

// ---------- Start ----------

restore();
viewReward.configure(state.rewards);
// The worker needs a workable level to begin with, even if the saved one is half-built.
send('init', { levels: trainingProblem() ? [PRESETS[0]] : trainingLevels(), rewards: state.rewards, settings: state.settings, brain: state.autosave });
$('multi').checked = state.multi;
renderLevels();
renderPanel();
setMode('watch');
levelsChanged();
renderReport();
requestAnimationFrame(frame);
