// The simulation. One call to step() is one agent decision: 0.1 s of game time.
import { makeRng } from './nn.js';

export const ACTIONS = [
  [0, 0], [1, 0], [Math.SQRT1_2, Math.SQRT1_2], [0, 1], [-Math.SQRT1_2, Math.SQRT1_2],
  [-1, 0], [-Math.SQRT1_2, -Math.SQRT1_2], [0, -1], [Math.SQRT1_2, -Math.SQRT1_2],
];

// Everything the agent can be rewarded for. Each is measured on every step.
export const SIGNALS = [
  'goal', 'death', 'timeout', 'coin', 'checkpoint', 'pathProgress', 'straightProgress', 'step',
  'explore', 'revisit', 'idle', 'bump', 'turn', 'danger', 'mud', 'zoneA', 'zoneB', 'zoneC',
];
export const SIG = Object.fromEntries(SIGNALS.map((s, i) => [s, i]));

export const METRICS = {
  speed: (e) => Math.hypot(e.vx, e.vy),
  hazardDist: (e) => e.hazardDist,
  goalPath: (e) => e.pathDist(e.x, e.y),
  goalStraight: (e) => e.straightDist(e.x, e.y),
  time: (e) => e.t * STEP_SECONDS,
  timeOnTile: (e) => e.stepsHere * STEP_SECONDS,
  coins: (e) => e.coinsTaken,
};

export const STEP_SECONDS = 0.1;
export const AGENT_R = 0.3;
const SUBSTEPS = 2;
const MAX_SPEED = 5;
const PATROL_SPEED = 2;
const RAYS = 12;
const RAY_RANGE = 8;
const FAR = 1e4;
export const OBS_SIZE = RAYS * 2 + 39;

const RAY_DIRS = Array.from({ length: RAYS }, (_, i) => {
  const a = (i / RAYS) * 2 * Math.PI;
  return [Math.cos(a), Math.sin(a)];
});

export function compileLevel(level) {
  const { w, h } = level;
  const tiles = new Array(w * h), zone = new Uint8Array(w * h);
  const L = { id: level.id, w, h, tiles, zone, lockGoal: level.lockGoal, start: null, goals: [], pickups: [], patrols: [], hasSpikes: false, open: [] };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const ch = level.rows[y][x], i = y * w + x;
      tiles[i] = ch;
      zone[i] = '.ABC'.indexOf(level.zones[y][x]);
      if (ch === 'S') L.start = { x: x + 0.5, y: y + 0.5 };
      if (ch === 'G') L.goals.push({ x: x + 0.5, y: y + 0.5, i });
      if (ch === 'o' || ch === 'c') L.pickups.push({ x: x + 0.5, y: y + 0.5, i, coin: ch === 'o', field: null });
      if (ch === '^') L.hasSpikes = true;
      if (ch === 'h' || ch === 'v') {
        const dx = ch === 'h' ? 1 : 0, dy = 1 - dx;
        const clear = (cx, cy) => cx >= 0 && cy >= 0 && cx < w && cy < h && level.rows[cy][cx] !== '#';
        let lo = 0, hi = 0;
        while (clear(x + dx * (lo - 1), y + dy * (lo - 1))) lo--;
        while (clear(x + dx * (hi + 1), y + dy * (hi + 1))) hi++;
        L.patrols.push({ x: x + 0.5, y: y + 0.5, dx, dy, lo, hi });
      }
    }
  }
  L.coinTotal = L.pickups.filter((p) => p.coin).length;
  L.goalField = distanceField(L, L.goals.map((g) => g.i));
  for (const p of L.pickups) p.field = distanceField(L, [p.i]);
  for (let i = 0; i < w * h; i++) if (L.goalField[i] < FAR && tiles[i] !== 'G') L.open.push(i);
  return L;
}

// Returns a problem that would stop training from working, or null.
export function levelProblem(level) {
  const L = compileLevel(level);
  if (!L.start) return 'Place a start tile.';
  if (!L.goals.length) return 'Place at least one goal.';
  const s = Math.floor(L.start.y) * L.w + Math.floor(L.start.x);
  if (L.goalField[s] >= FAR) return 'The goal can’t be reached from the start.';
  if (L.lockGoal && L.pickups.some((p) => p.coin && p.field[s] >= FAR)) return 'The goal is locked, but some coins can’t be reached.';
  return null;
}

const blocked = (c) => c === '#' || c === '^';

// Shortest walking distance from every tile to the nearest target, avoiding walls and spikes.
function distanceField(L, targets) {
  const { w, h, tiles } = L, dist = new Float32Array(w * h).fill(FAR), queue = [...targets];
  for (const t of targets) dist[t] = 0;
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q], x = i % w, y = (i / w) | 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if ((!dx && !dy) || !canStep(L, x, y, dx, dy)) continue;
        const j = i + dy * w + dx, d = dist[i] + (dx && dy ? Math.SQRT2 : 1);
        if (d < dist[j] - 1e-4) { dist[j] = d; queue.push(j); }
      }
    }
  }
  return dist;

  function canStep(L, x, y, dx, dy) {
    const nx = x + dx, ny = y + dy;
    if (nx < 0 || ny < 0 || nx >= w || ny >= h || blocked(tiles[ny * w + nx])) return false;
    return !(dx && dy) || (!blocked(tiles[y * w + nx]) && !blocked(tiles[ny * w + x]));
  }
}

export class Env {
  constructor(compiled, { maxSteps = 300, randomStart = 0 } = {}, rng = makeRng()) {
    this.opts = { maxSteps, randomStart };
    this.rng = rng;
    this.signals = new Float32Array(SIGNALS.length);
    this.obs = new Float32Array(OBS_SIZE);
    this.setLevel(compiled);
  }

  setLevel(compiled) {
    this.L = compiled;
    this.taken = new Uint8Array(compiled.pickups.length);
    this.visited = new Uint8Array(compiled.w * compiled.h);
    this.patrols = compiled.patrols.map(() => ({ p: 0, dir: 1, x: 0, y: 0 }));
    this.reset();
  }

  reset() {
    const { L, rng } = this;
    this.randomised = L.open.length > 0 && rng() < this.opts.randomStart;
    if (this.randomised) {
      const i = L.open[(rng() * L.open.length) | 0];
      this.x = (i % L.w) + 0.5;
      this.y = ((i / L.w) | 0) + 0.5;
    } else {
      this.x = L.start.x;
      this.y = L.start.y;
    }
    this.vx = this.vy = 0;
    this.t = this.coinsTaken = this.stepsHere = this.lastMove = 0;
    this.outcome = null;
    this.taken.fill(0);
    this.visited.fill(0);
    this.tile = this.tileAt(this.x, this.y);
    this.visited[this.tile] = 1;
    L.patrols.forEach((def, k) => {
      const e = this.patrols[k];
      // Patrols begin at a random point on their beat, but never on top of the agent.
      for (let tries = 0; tries < 12; tries++) {
        e.p = def.lo + rng() * (def.hi - def.lo);
        e.x = def.x + def.dx * e.p;
        e.y = def.y + def.dy * e.p;
        if (Math.hypot(e.x - this.x, e.y - this.y) > 2) break;
      }
      e.dir = rng() < 0.5 ? -1 : 1;
    });
    this.hazardDist = this.measureHazard();
    this.lastPath = this.pathDist(this.x, this.y);
    this.lastStraight = this.straightDist(this.x, this.y);
    return this.observe();
  }

  get goalOpen() { return !this.L.lockGoal || this.coinsTaken >= this.L.coinTotal; }
  tileAt(x, y) { return Math.floor(y) * this.L.w + Math.floor(x); }

  // Advances one decision. Returns true when the episode has ended; see `outcome` and `signals`.
  step(action) {
    const { L, signals: s } = this, [ax, ay] = ACTIONS[action];
    s.fill(0);
    s[SIG.step] = 1;
    this.t++;
    if (action) {
      if (this.lastMove) {
        const [px, py] = ACTIONS[this.lastMove];
        if (ax * px + ay * py < 0.1) s[SIG.turn] = 1;
      }
      this.lastMove = action;
    }

    for (let sub = 0; sub < SUBSTEPS && !this.outcome; sub++) {
      const ground = L.tiles[this.tile];
      const top = ground === '~' ? MAX_SPEED * 0.4 : MAX_SPEED, grip = ground === '*' ? 0.05 : 0.4;
      this.vx += (ax * top - this.vx) * grip;
      this.vy += (ay * top - this.vy) * grip;
      const dt = STEP_SECONDS / SUBSTEPS;
      if (this.slide('x', this.vx * dt) | this.slide('y', this.vy * dt)) s[SIG.bump] = 1;
      L.patrols.forEach((def, k) => {
        const e = this.patrols[k];
        e.p += e.dir * PATROL_SPEED * dt;
        if (e.p >= def.hi) { e.p = def.hi; e.dir = -1; } else if (e.p <= def.lo) { e.p = def.lo; e.dir = 1; }
        e.x = def.x + def.dx * e.p;
        e.y = def.y + def.dy * e.p;
        if (Math.hypot(e.x - this.x, e.y - this.y) < 0.6) this.outcome = 'death';
      });
      if (this.touchesSpikes()) this.outcome = 'death';
      this.enterTile();
    }

    const path = this.pathDist(this.x, this.y), straight = this.straightDist(this.x, this.y);
    if (path < FAR && this.lastPath < FAR) s[SIG.pathProgress] = this.lastPath - path;
    s[SIG.straightProgress] = this.lastStraight - straight;
    this.collect();
    this.lastPath = this.pathDist(this.x, this.y); // re-measured: a pickup can change the target
    this.lastStraight = this.straightDist(this.x, this.y);

    this.stepsHere++;
    this.hazardDist = this.measureHazard();
    if (this.hazardDist < 1) s[SIG.danger] = 1;
    if (Math.hypot(this.vx, this.vy) < 0.5) s[SIG.idle] = 1;
    if (L.tiles[this.tile] === '~') s[SIG.mud] = 1;
    if (L.zone[this.tile]) s[SIG.zoneA + L.zone[this.tile] - 1] = 1;
    if (!this.outcome && L.tiles[this.tile] === 'G' && this.goalOpen) this.outcome = 'goal';
    if (!this.outcome && this.t >= this.opts.maxSteps) this.outcome = 'timeout';
    if (this.outcome) s[SIG[this.outcome]] = 1;
    this.observe();
    return !!this.outcome;
  }

  // Moves along one axis, stopping at walls. Returns true if a wall was hit at speed.
  slide(axis, delta) {
    const isX = axis === 'x', r = AGENT_R, size = isX ? this.L.w : this.L.h;
    let pos = this[axis] + delta;
    const other = isX ? this.y : this.x, edge = Math.floor(pos + Math.sign(delta) * r);
    let hit = delta !== 0 && (edge < 0 || edge >= size);
    for (const side of [other - r + 1e-6, other + r - 1e-6]) {
      if (hit || delta === 0) break;
      const lane = Math.floor(side);
      hit = this.L.tiles[isX ? lane * this.L.w + edge : edge * this.L.w + lane] === '#';
    }
    if (hit) pos = delta > 0 ? edge - r - 1e-6 : edge + 1 + r + 1e-6;
    this[axis] = pos;
    if (!hit) return false;
    const v = isX ? 'vx' : 'vy', fast = Math.abs(this[v]) > 1;
    this[v] = 0;
    return fast;
  }

  touchesSpikes() {
    if (!this.L.hasSpikes) return false;
    for (const dx of [-0.15, 0.15]) for (const dy of [-0.15, 0.15]) if (this.L.tiles[this.tileAt(this.x + dx, this.y + dy)] === '^') return true;
    return false;
  }

  enterTile() {
    const now = this.tileAt(this.x, this.y);
    if (now === this.tile) return;
    this.tile = now;
    this.stepsHere = 0;
    this.signals[this.visited[now] ? SIG.revisit : SIG.explore] += 1;
    this.visited[now] = 1;
  }

  collect() {
    this.L.pickups.forEach((p, k) => {
      if (this.taken[k] || Math.hypot(p.x - this.x, p.y - this.y) > 0.65) return;
      this.taken[k] = 1;
      if (p.coin) this.coinsTaken++;
      this.signals[p.coin ? SIG.coin : SIG.checkpoint] += 1;
    });
  }

  // Distance to whatever must be reached next: the goal, or a remaining coin while the goal is locked.
  pathDist(x, y) {
    if (this.goalOpen) return this.fieldDist(this.L.goalField, x, y);
    let best = FAR;
    this.L.pickups.forEach((p, k) => {
      if (p.coin && !this.taken[k]) best = Math.min(best, this.fieldDist(p.field, x, y));
    });
    return best;
  }

  fieldDist(field, x, y) {
    const { w, h, tiles } = this.L, cx = Math.floor(x), cy = Math.floor(y);
    let best = FAR;
    for (let ny = Math.max(0, cy - 1); ny <= Math.min(h - 1, cy + 1); ny++) {
      for (let nx = Math.max(0, cx - 1); nx <= Math.min(w - 1, cx + 1); nx++) {
        const f = field[ny * w + nx];
        if (f >= FAR) continue;
        if (nx !== cx && ny !== cy && (blocked(tiles[cy * w + nx]) || blocked(tiles[ny * w + cx]))) continue;
        best = Math.min(best, f + Math.hypot(nx + 0.5 - x, ny + 0.5 - y));
      }
    }
    return best;
  }

  straightDist(x, y) {
    let best = FAR;
    if (this.goalOpen) for (const g of this.L.goals) best = Math.min(best, Math.hypot(g.x - x, g.y - y));
    else this.L.pickups.forEach((p, k) => { if (p.coin && !this.taken[k]) best = Math.min(best, Math.hypot(p.x - x, p.y - y)); });
    return best;
  }

  // Distance to the nearest spike tile edge or patrol, capped at 4 tiles.
  measureHazard() {
    const { L, x, y } = this;
    let best = 4;
    if (L.hasSpikes) {
      const cx = Math.floor(x), cy = Math.floor(y);
      for (let ty = Math.max(0, cy - 3); ty <= Math.min(L.h - 1, cy + 3); ty++) {
        for (let tx = Math.max(0, cx - 3); tx <= Math.min(L.w - 1, cx + 3); tx++) {
          if (L.tiles[ty * L.w + tx] !== '^') continue;
          best = Math.min(best, Math.hypot(Math.max(tx - x, 0, x - tx - 1), Math.max(ty - y, 0, y - ty - 1)));
        }
      }
    }
    for (const e of this.patrols) best = Math.min(best, Math.max(0, Math.hypot(e.x - x, e.y - y) - 0.3));
    return best;
  }

  observe() {
    const { L, obs: o, x, y } = this;
    const scale = 1 / Math.max(L.w, L.h);
    let n = 0;
    for (const [dx, dy] of RAY_DIRS) {
      const { wall, spike } = this.castRay(dx, dy);
      o[n++] = 1 - wall / RAY_RANGE;
      o[n++] = 1 - spike / RAY_RANGE;
    }
    const u = (2 * x) / L.w - 1, v = (2 * y) / L.h - 1;
    o[n++] = u;
    o[n++] = v;
    for (const k of [Math.PI, 2 * Math.PI]) {
      o[n++] = Math.sin(k * u); o[n++] = Math.cos(k * u);
      o[n++] = Math.sin(k * v); o[n++] = Math.cos(k * v);
    }
    o[n++] = this.vx / MAX_SPEED;
    o[n++] = this.vy / MAX_SPEED;
    let goal = L.goals[0];
    for (const g of L.goals) if (Math.hypot(g.x - x, g.y - y) < Math.hypot(goal.x - x, goal.y - y)) goal = g;
    o[n++] = (goal.x - x) * scale * 2;
    o[n++] = (goal.y - y) * scale * 2;
    o[n++] = Math.hypot(goal.x - x, goal.y - y) * scale;
    o[n++] = this.goalOpen ? 1 : 0;
    for (const wantCoin of [true, false]) {
      let best = null, bestD = FAR;
      for (let k = 0; k < L.pickups.length; k++) {
        const p = L.pickups[k], d = Math.hypot(p.x - x, p.y - y);
        if (p.coin === wantCoin && !this.taken[k] && d < bestD) { best = p; bestD = d; }
      }
      o[n++] = best ? (best.x - x) * scale * 2 : 0;
      o[n++] = best ? (best.y - y) * scale * 2 : 0;
      o[n++] = best ? 1 : 0;
    }
    o[n++] = L.coinTotal ? 1 - this.coinsTaken / L.coinTotal : 0;
    const ground = L.tiles[this.tile];
    o[n++] = ground === '*' ? 1 : 0;
    o[n++] = ground === '~' ? 1 : 0;
    // The two nearest patrols within sight.
    let a = -1, b = -1, da = RAY_RANGE, db = RAY_RANGE;
    for (let k = 0; k < this.patrols.length; k++) {
      const d = Math.hypot(this.patrols[k].x - x, this.patrols[k].y - y);
      if (d < da) { b = a; db = da; a = k; da = d; } else if (d < db) { b = k; db = d; }
    }
    for (const [k, d] of [[a, da], [b, db]]) {
      const e = this.patrols[k], def = L.patrols[k];
      o[n++] = e ? (e.x - x) / RAY_RANGE : 0;
      o[n++] = e ? (e.y - y) / RAY_RANGE : 0;
      o[n++] = e ? e.dir * def.dx : 0;
      o[n++] = e ? e.dir * def.dy : 0;
      o[n++] = e ? 1 - d / RAY_RANGE : 0;
    }
    o[n++] = this.t / this.opts.maxSteps;
    const z = L.zone[this.tile];
    o[n++] = z === 1 ? 1 : 0;
    o[n++] = z === 2 ? 1 : 0;
    o[n++] = z === 3 ? 1 : 0;
    return o;
  }

  // Walks the grid along a ray: distance to the first wall, and to the first spike in front of it.
  castRay(dx, dy) {
    const { w, h, tiles } = this.L;
    let cx = Math.floor(this.x), cy = Math.floor(this.y), spike = RAY_RANGE;
    const sx = dx > 0 ? 1 : -1, sy = dy > 0 ? 1 : -1;
    const ix = Math.abs(1 / dx), iy = Math.abs(1 / dy);
    // An axis-aligned ray never crosses the other axis. (0 * Infinity would be NaN on a tile edge.)
    let tx = dx === 0 ? Infinity : (dx > 0 ? cx + 1 - this.x : this.x - cx) * ix;
    let ty = dy === 0 ? Infinity : (dy > 0 ? cy + 1 - this.y : this.y - cy) * iy;
    for (;;) {
      let t;
      if (tx < ty) { t = tx; tx += ix; cx += sx; } else { t = ty; ty += iy; cy += sy; }
      if (t >= RAY_RANGE) return { wall: RAY_RANGE, spike };
      const ch = cx < 0 || cy < 0 || cx >= w || cy >= h ? '#' : tiles[cy * w + cx];
      if (ch === '#') return { wall: t, spike };
      if (ch === '^' && spike === RAY_RANGE) spike = t;
    }
  }
}
