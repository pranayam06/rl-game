// Two stacked line charts over training steps, sharing one crosshair. Dotted lines mark reward changes.
const NS = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs, text) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
};
const steps = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1000)}k`);

const SERIES = [
  { key: 'goalRate', title: 'Tries that reach the goal', format: (v) => `${Math.round(v * 100)}%`, range: () => [0, 1] },
  { key: 'ret', title: 'Average score per try', format: (v) => v.toFixed(1), range: (vals) => {
    const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), pad = (hi - lo || 1) * 0.08;
    return [lo < 0 ? lo - pad : 0, hi > 0 ? hi + pad : 0];
  } },
];

export class ProgressChart {
  constructor(root) {
    this.root = root;
    this.tip = document.createElement('div');
    this.tip.className = 'chart-tip';
    this.tip.hidden = true;
    this.plots = SERIES.map((s) => {
      const box = document.createElement('div'), title = document.createElement('h3');
      box.className = 'plot';
      title.textContent = s.title;
      const el = svg('svg', { role: 'img', 'aria-label': s.title });
      box.append(title, el);
      root.append(box);
      el.addEventListener('pointermove', (e) => this.hover(e, el));
      el.addEventListener('pointerleave', () => { this.at = null; this.draw(); });
      return { ...s, el };
    });
    root.append(this.tip);
    new ResizeObserver(() => this.draw()).observe(root);
    this.clear();
  }

  clear() { this.points = []; this.marks = []; this.at = null; this.draw(); }

  add(point) {
    this.points.push(point);
    if (this.points.length > 600) this.points = this.points.filter((_, i, a) => i % 2 === 0 || i === a.length - 1);
    this.draw();
  }

  mark(at) {
    if (at && this.marks.at(-1) !== at) this.marks.push(at);
    this.draw();
  }

  hover(e, el) {
    if (!this.points.length) return;
    const box = el.getBoundingClientRect(), x = e.clientX - box.left;
    let best = 0;
    this.points.forEach((p, i) => { if (Math.abs(this.xOf(p.steps) - x) < Math.abs(this.xOf(this.points[best].steps) - x)) best = i; });
    this.at = this.points[best].steps;
    this.draw();
    const p = this.points[best], root = this.root.getBoundingClientRect();
    const strong = document.createElement('strong');
    strong.textContent = `${SERIES[0].format(p.goalRate)} reach the goal`;
    this.tip.replaceChildren(strong, `score ${SERIES[1].format(p.ret)}`, document.createElement('br'), `after ${steps(p.steps)} steps`);
    this.tip.hidden = false;
    this.tip.style.left = `${Math.min(e.clientX - root.left + 14, root.width - 150)}px`;
    this.tip.style.top = `${e.clientY - root.top + 14}px`;
  }

  draw() {
    if (this.at === null) this.tip.hidden = true;
    const pts = this.points, L = 40, R = 14, T = 8, B = 20;
    for (const plot of this.plots ?? []) {
      const { el, key, format } = plot, W = el.clientWidth || 300, H = el.clientHeight || 90;
      const lo = pts[0]?.steps ?? 0, hi = Math.max(pts.at(-1)?.steps ?? 1, lo + 1);
      this.xOf = (s) => L + ((s - lo) / (hi - lo)) * (W - L - R);
      const [yLo, yHi] = plot.range(pts.map((p) => p[key]));
      const y = (v) => T + (1 - (v - yLo) / (yHi - yLo || 1)) * (H - T - B);
      el.setAttribute('viewBox', `0 0 ${W} ${H}`);
      el.replaceChildren();
      const ticks = key === 'goalRate' ? [0, 0.5, 1] : [...new Set([yLo, 0, yHi])];
      let lastY = Infinity;
      for (const v of [...ticks].sort((a, b) => a - b)) {
        el.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === 0 ? 'axis' : 'grid' }));
        if (lastY - y(v) > 12) { el.append(svg('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end' }, format(v))); lastY = y(v); }
      }
      if (!pts.length) {
        el.append(svg('text', { x: L + 8, y: H / 2, class: 'empty' }, 'Appears once training starts'));
        continue;
      }
      for (const m of this.marks) if (m >= lo) el.append(svg('line', { x1: this.xOf(m), x2: this.xOf(m), y1: T, y2: H - B, class: 'mark' }));
      el.append(svg('path', { class: 'line', d: pts.map((p, i) => `${i ? 'L' : 'M'}${this.xOf(p.steps).toFixed(1)} ${y(p[key]).toFixed(1)}`).join('') }));
      const focus = pts.find((p) => p.steps === this.at);
      if (focus) el.append(svg('line', { x1: this.xOf(focus.steps), x2: this.xOf(focus.steps), y1: T, y2: H - B, class: 'cross' }));
      const dot = focus ?? pts.at(-1);
      el.append(svg('circle', { cx: this.xOf(dot.steps), cy: y(dot[key]), r: 4, class: 'dot' }));
      el.append(svg('text', { x: L, y: H - 5 }, steps(lo)), svg('text', { x: W - R, y: H - 5, 'text-anchor': 'end' }, `${steps(hi)} steps`));
    }
  }
}
