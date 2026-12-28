// Levels are plain data: `rows` holds terrain characters, `zones` holds painted zones (A, B, C).

export const TILES = {
  '.': 'Floor', '#': 'Wall', '^': 'Spikes', '~': 'Mud', '*': 'Ice', o: 'Coin', c: 'Checkpoint',
  G: 'Goal', S: 'Start', h: 'Patrol ↔', v: 'Patrol ↕',
};

export const SIZES = { Small: [12, 8], Medium: [20, 13], Large: [28, 18] };

export function blankLevel(name = 'Untitled level', [w, h] = SIZES.Medium) {
  const rows = Array.from({ length: h }, () => '.'.repeat(w));
  const level = { id: newId(), name, w, h, lockGoal: false, rows, zones: rows.slice() };
  setCell(level.rows, 1, h >> 1, 'S');
  setCell(level.rows, w - 2, h >> 1, 'G');
  return level;
}

export const newId = () => Math.random().toString(36).slice(2, 10);

export function setCell(rows, x, y, ch) {
  rows[y] = rows[y].slice(0, x) + ch + rows[y].slice(x + 1);
}

// Returns a clean level, or throws with a readable reason. Used on anything imported or restored.
export function parseLevel(raw) {
  const { w, h } = raw ?? {};
  const okSize = (n) => Number.isInteger(n) && n >= 4 && n <= 40;
  if (!okSize(w) || !okSize(h)) throw new Error('Level size must be between 4 and 40 tiles.');
  const okRows = (rows, re) =>
    Array.isArray(rows) && rows.length === h && rows.every((r) => typeof r === 'string' && r.length === w && re.test(r));
  if (!okRows(raw.rows, /^[.#^~*ocGShv]+$/)) throw new Error('Level terrain is malformed.');
  const zones = raw.zones ?? raw.rows.map(() => '.'.repeat(w));
  if (!okRows(zones, /^[.ABC]+$/)) throw new Error('Level zones are malformed.');
  return {
    id: typeof raw.id === 'string' && /^[\w-]+$/.test(raw.id) ? raw.id : newId(),
    name: String(raw.name ?? 'Imported level').slice(0, 60),
    w, h, lockGoal: !!raw.lockGoal, rows: raw.rows.slice(), zones: zones.slice(),
  };
}

const preset = (id, name, rows, extra = {}) => ({
  id, name, w: rows[0].length, h: rows.length, lockGoal: false,
  zones: rows.map((r) => '.'.repeat(r.length)), rows, ...extra,
});

export const PRESETS = [
  preset('first-steps', 'First steps', [
    '............',
    '............',
    '.....#......',
    '.S...#....G.',
    '.....#......',
    '.....#......',
    '............',
    '............',
  ]),
  preset('the-pocket', 'The pocket', [
    '....................',
    '....................',
    '......########......',
    '.............#......',
    '.............#......',
    '.............#......',
    '.S...........#...G..',
    '.............#......',
    '.............#......',
    '.............#......',
    '......########......',
    '....................',
    '....................',
  ]),
  preset('spike-alley', 'Spike alley', [
    '####################',
    '#......^^^.........#',
    '#..................#',
    '#.S................#',
    '#......^^^....^^...#',
    '########^#######...#',
    '#..................#',
    '#...^^.....^^......#',
    '#...^^.............#',
    '#..........^^......#',
    '#...########^#######',
    '#................G.#',
    '####################',
  ]),
  preset('black-ice', 'Black ice', [
    '....................',
    '.S......*******.....',
    '........*******.....',
    '....#...*******^^...',
    '....#...*******^^...',
    '....#...*******.....',
    '....#...*******.....',
    '....#..^*******.....',
    '....#..^*******..~~~',
    '....#...*******..~~~',
    '........*******..~~~',
    '........*******...G.',
    '....................',
  ]),
  preset('the-vault', 'The vault', [
    '....................',
    '..o..............o..',
    '....................',
    '......###..###......',
    '......#......#......',
    '......#......#......',
    '.S....#...G..#......',
    '......#......#......',
    '......#......#......',
    '......########......',
    '....................',
    '..o..............o..',
    '....................',
  ], { lockGoal: true }),
  preset('night-watch', 'Night watch', [
    '####################',
    '#.....#......#.....#',
    '#.....#......#.....#',
    '#.S......v......v..#',
    '#.....#......#.....#',
    '#.....#......#.....#',
    '#######......####..#',
    '#.....#......#.....#',
    '#.....#......#.....#',
    '#.G..........h.....#',
    '#.....#......#.....#',
    '#.....#......#.....#',
    '####################',
  ]),
];
