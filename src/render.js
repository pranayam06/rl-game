// Draws a level, and optionally the agent living in it.
import { AGENT_R } from './env.js';

const C = {
  floor: '#f6f8f9', grid: '#e4e9ed', wall: '#2f3e4d', wallTop: '#43566a', spike: '#c2255c', goal: '#23804f',
  coin: '#e3a008', coinEdge: '#9a6b00', ice: '#c4e6f4', mud: '#b99f82', ink: '#1c2733', start: '#93a1ae',
};
export const CARROT = '#d95f0e', STICK = '#4453c4';
const ZONES = { A: '#0b8a8f', B: '#8a3ffc', C: '#a86400' };

export function sizeCanvas(canvas, level, maxW, maxH) {
  const dpr = window.devicePixelRatio || 1, cell = Math.max(8, Math.floor(Math.min(maxW / level.w, maxH / level.h)));
  const w = level.w * cell, h = level.h * cell;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
  }
  return { cell, dpr };
}

export function drawLevel(g, level, cell, { taken = null, goalOpen = true, patrols = true, heat = null } = {}) {
  const { w, h, rows, zones } = level;
  g.fillStyle = C.floor;
  g.fillRect(0, 0, w * cell, h * cell);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const ch = rows[y][x];
    if (ch === '~' || ch === '*') { g.fillStyle = ch === '~' ? C.mud : C.ice; g.fillRect(x * cell, y * cell, cell, cell); }
  }
  g.strokeStyle = C.grid;
  g.lineWidth = 1;
  g.beginPath();
  for (let x = 1; x < w; x++) { g.moveTo(x * cell + 0.5, 0); g.lineTo(x * cell + 0.5, h * cell); }
  for (let y = 1; y < h; y++) { g.moveTo(0, y * cell + 0.5); g.lineTo(w * cell, y * cell + 0.5); }
  g.stroke();

  if (heat) {
    let max = 1;
    for (const v of heat.visits) max = Math.max(max, v);
    g.fillStyle = '#1f6fb2';
    heat.visits.forEach((v, i) => {
      if (v < 0.5) return;
      g.globalAlpha = 0.08 + 0.67 * Math.sqrt(v / max);
      g.fillRect((i % w) * cell, Math.floor(i / w) * cell, cell, cell);
    });
    g.globalAlpha = 1;
  }

  g.textAlign = 'center';
  g.textBaseline = 'middle';
  let pickup = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const px = x * cell, py = y * cell, ch = rows[y][x], z = zones[y][x], mx = px + cell / 2, my = py + cell / 2;
    if (z !== '.') {
      g.fillStyle = ZONES[z];
      g.globalAlpha = 0.18;
      g.fillRect(px, py, cell, cell);
      g.globalAlpha = 0.8;
      g.font = `600 ${cell * 0.32}px system-ui`;
      g.fillText(z, px + cell * 0.2, py + cell * 0.24);
      g.globalAlpha = 1;
    }
    if (ch === '#') {
      g.fillStyle = C.wall;
      g.fillRect(px, py, cell, cell);
      if (y === 0 || rows[y - 1][x] !== '#') { g.fillStyle = C.wallTop; g.fillRect(px, py, cell, cell * 0.16); }
    } else if (ch === '^') {
      g.fillStyle = C.spike;
      g.beginPath();
      for (const [ox, oy] of [[0.05, 0.48], [0.52, 0.48], [0.05, 0.95], [0.52, 0.95]]) {
        g.moveTo(px + ox * cell, py + oy * cell);
        g.lineTo(px + (ox + 0.215) * cell, py + (oy - 0.4) * cell);
        g.lineTo(px + (ox + 0.43) * cell, py + oy * cell);
      }
      g.fill();
    } else if (ch === 'o' || ch === 'c') {
      const gone = taken?.[pickup++];
      g.globalAlpha = gone ? 0.18 : 1;
      if (ch === 'o') {
        disc(g, mx, my, cell * 0.24, C.coin);
        g.strokeStyle = C.coinEdge;
        g.lineWidth = Math.max(1, cell * 0.05);
        g.stroke();
      } else {
        g.strokeStyle = C.goal;
        g.lineWidth = Math.max(1.5, cell * 0.09);
        g.beginPath();
        g.moveTo(mx, my - cell * 0.28); g.lineTo(mx + cell * 0.28, my); g.lineTo(mx, my + cell * 0.28); g.lineTo(mx - cell * 0.28, my);
        g.closePath();
        g.stroke();
      }
      g.globalAlpha = 1;
    } else if (ch === 'G') {
      g.globalAlpha = goalOpen ? 1 : 0.4;
      g.fillStyle = C.goal;
      g.fillRect(px, py, cell, cell);
      g.fillStyle = '#fff';
      g.fillRect(px + cell * 0.3, py + cell * 0.18, cell * 0.07, cell * 0.66);
      g.beginPath();
      g.moveTo(px + cell * 0.37, py + cell * 0.18); g.lineTo(px + cell * 0.76, py + cell * 0.34); g.lineTo(px + cell * 0.37, py + cell * 0.5);
      g.fill();
      g.globalAlpha = 1;
    } else if (ch === 'S') {
      g.strokeStyle = C.start;
      g.lineWidth = Math.max(1.5, cell * 0.06);
      g.setLineDash([cell * 0.16, cell * 0.12]);
      g.beginPath();
      g.arc(mx, my, cell * 0.38, 0, 7);
      g.stroke();
      g.setLineDash([]);
    } else if (patrols && (ch === 'h' || ch === 'v')) {
      drawPatrol(g, mx, my, cell);
      g.fillStyle = '#fff';
      g.font = `700 ${cell * 0.42}px system-ui`;
      g.fillText(ch === 'h' ? '↔' : '↕', mx, my);
    }
  }

  if (heat) {
    g.strokeStyle = C.spike;
    g.lineWidth = Math.max(1.5, cell * 0.07);
    g.beginPath();
    for (const d of heat.deaths) {
      const r = cell * 0.13, X = d.x * cell, Y = d.y * cell;
      g.moveTo(X - r, Y - r); g.lineTo(X + r, Y + r); g.moveTo(X + r, Y - r); g.lineTo(X - r, Y + r);
    }
    g.stroke();
  }
}

function disc(g, x, y, r, fill) {
  g.fillStyle = fill;
  g.beginPath();
  g.arc(x, y, r, 0, 7);
  g.fill();
}

export function drawPatrol(g, x, y, cell) {
  const spikes = 10, R = cell * 0.36;
  g.fillStyle = C.spike;
  g.beginPath();
  for (let i = 0; i < spikes * 2; i++) {
    const a = (i / spikes) * Math.PI, r = i % 2 ? R * 0.76 : R;
    g.lineTo(x + Math.cos(a) * r, y + Math.sin(a) * r);
  }
  g.fill();
}

// The trail is coloured by the reward earned at each step: carrot for gains, stick for losses.
export function drawTrail(g, trail, cell) {
  g.lineCap = 'round';
  for (let i = 1; i < trail.length; i++) {
    const a = trail[i - 1], b = trail[i];
    g.strokeStyle = b.r > 0.001 ? CARROT : b.r < -0.001 ? STICK : '#a9b4be';
    g.lineWidth = cell * (0.07 + 0.2 * Math.min(1, Math.abs(b.r)));
    g.globalAlpha = 0.75;
    g.beginPath();
    g.moveTo(a.x * cell, a.y * cell);
    g.lineTo(b.x * cell, b.y * cell);
    g.stroke();
  }
  g.globalAlpha = 1;
}

export function drawAgent(g, x, y, vx, vy, cell, outcome) {
  const r = AGENT_R * cell, X = x * cell, Y = y * cell;
  g.fillStyle = outcome === 'death' ? C.spike : C.ink;
  g.beginPath();
  g.roundRect(X - r, Y - r, r * 2, r * 2, r * 0.55);
  g.fill();
  const look = (v) => Math.max(-1, Math.min(1, v / 4)) * r * 0.32;
  for (const side of [-1, 1]) {
    disc(g, X + side * r * 0.4 + look(vx) * 0.6, Y - r * 0.1 + look(vy) * 0.6, r * 0.3, '#fff');
    disc(g, X + side * r * 0.4 + look(vx), Y - r * 0.1 + look(vy), r * 0.15, C.ink);
  }
}
