// Nonogram solver for make.fun's nonogram-solver-01 (program/v1).
//
// Reads every instance under MAKEFUN_INPUT_DIR (default /input): each holds a
// puzzle.txt with "<width> <height>", then one line of block lengths per row,
// then one per column ("0" for an empty line). Writes solution.txt per
// instance under MAKEFUN_OUTPUT_DIR (default /output): height lines of width
// cells, '#' filled and '.' empty.
//
// Method, all deterministic (budgets count line solves, never the clock):
//   1. Exact line solving: for one line, a forward/backward dynamic program
//      over block placements finds the cells every consistent placement
//      agrees on. Applied to rows and columns in turn until a fixed point.
//   2. Probing: each unknown cell is tried both ways on a copy; a value that
//      contradicts rules itself out, and cells both trials agree on are kept.
//   3. Depth-first search on top of 1 (and 2 while the unknown count is
//      small), branching on the first unknown cell of the line with the
//      fewest unknowns left. A puzzle that resists within its work budget is
//      answered with its partial grid (unknowns written empty), which is a
//      validly formatted answer that simply earns nothing for that instance.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (s: string): number[] => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// One line, solved exactly.
//
// fwd[i * (k + 1) + j] says the prefix cells [0, i) can be completed with the
// first j blocks, ending "between cells" (cell i - 1, if any, is empty or a
// consumed separator). From such a state we may skip one cell as empty (when
// it is not already FILLED) or lay block j down whole: it needs its full
// length free of EMPTY cells and, unless it ends exactly at the line's end, a
// following cell that is not FILLED to serve as its separator. bwd mirrors
// this from the right end. A cell can be filled when some block placement
// covering it is reachable from both sides, and can be empty when some
// between-cells state passes over it from both sides. If the end state is
// unreachable the line contradicts its clue.
// ---------------------------------------------------------------------------
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const W = k + 1;
  // Prefix counts so "no EMPTY in [a, b)" is O(1).
  const emptyPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) emptyPre[i + 1] = emptyPre[i]! + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a: number, b: number): boolean => emptyPre[b]! - emptyPre[a]! === 0;

  const fwd = new Uint8Array((L + 1) * W);
  fwd[0] = 1;
  for (let i = 0; i < L; i++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[i * W + j] !== 1) continue;
      if (line[i] !== FILLED) fwd[(i + 1) * W + j] = 1;
      if (j < k) {
        const e = i + clue[j]!;
        if (e <= L && noEmpty(i, e)) {
          if (e === L) fwd[L * W + j + 1] = 1;
          else if (line[e] !== FILLED) fwd[(e + 1) * W + j + 1] = 1;
        }
      }
    }
  }
  if (fwd[L * W + k] !== 1) return false;

  const bwd = new Uint8Array((L + 2) * W);
  bwd[(L + 1) * W + k] = 1; // sentinel column L + 1: "suffix from L, all blocks placed"
  // bwd[i * W + j]: suffix [i, L) can be completed with blocks j..k-1, where
  // cell i is a fresh start (the cell before it, if any, was a separator).
  bwd[L * W + k] = 1;
  for (let i = L - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[(i + 1) * W + j] === 1) ok = 1;
      if (ok === 0 && j < k) {
        const e = i + clue[j]!;
        if (e <= L && noEmpty(i, e)) {
          if (e === L) { if (j + 1 === k) ok = 1; }
          else if (line[e] !== FILLED && bwd[(e + 1) * W + j + 1] === 1) ok = 1;
        }
      }
      bwd[i * W + j] = ok;
    }
  }

  const canFill = new Uint8Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (fwd[s * W + j] !== 1 || !noEmpty(s, s + len)) continue;
      const e = s + len;
      const rightOk = e === L ? j + 1 === k : line[e] !== FILLED && bwd[(e + 1) * W + j + 1] === 1;
      if (!rightOk) continue;
      for (let c = s; c < e; c++) canFill[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    let canEmpty = 0;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k && canEmpty === 0; j++) {
        // c passed over as an ordinary empty cell between two states.
        if (fwd[c * W + j] === 1 && bwd[(c + 1) * W + j] === 1) canEmpty = 1;
      }
      // Or c is the separator cell right after block j, which the forward
      // pass jumps over: block j ends at c and the rest still completes.
      for (let j = 0; j < k && canEmpty === 0; j++) {
        const s = c - clue[j]!;
        if (s >= 0 && fwd[s * W + j] === 1 && noEmpty(s, c) && bwd[(c + 1) * W + j + 1] === 1) canEmpty = 1;
      }
    }
    const f = canFill[c] === 1;
    if (!f && canEmpty === 0) return false;
    out[c] = f && canEmpty === 1 ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Line solving to a fixed point. Work is counted in solveLine calls so every
// budget below is deterministic. Dirty lines are tracked so a trial that sets
// one cell only re-solves the lines that could have changed.
// ---------------------------------------------------------------------------
interface Solver {
  p: Puzzle;
  work: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
}

function makeSolver(p: Puzzle): Solver {
  return {
    p,
    work: 0,
    rowBuf: new Int8Array(p.width),
    rowOut: new Int8Array(p.width),
    colBuf: new Int8Array(p.height),
    colOut: new Int8Array(p.height),
  };
}

type Status = 'solved' | 'stuck' | 'contradiction';

function propagate(s: Solver, grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
  const { width: W, height: H, rows, cols } = s.p;
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (dirtyRows[y] === 0) continue;
      dirtyRows[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x]!;
        s.rowBuf[x] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      s.work++;
      if (!solveLine(s.rowBuf, rows[y]!, s.rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (s.rowOut[x] !== s.rowBuf[x]) {
          grid[y * W + x] = s.rowOut[x]!;
          dirtyCols[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (dirtyCols[x] === 0) continue;
      dirtyCols[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x]!;
        s.colBuf[y] = v;
        if (v === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      s.work++;
      if (!solveLine(s.colBuf, cols[x]!, s.colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (s.colOut[y] !== s.colBuf[y]) {
          grid[y * W + x] = s.colOut[y]!;
          dirtyRows[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(s.p, grid) ? 'solved' : 'contradiction';
}

function allDirty(p: Puzzle): { rows: Uint8Array; cols: Uint8Array } {
  return { rows: new Uint8Array(p.height).fill(1), cols: new Uint8Array(p.width).fill(1) };
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(clueOf(col), cols[x]!)) return false;
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Probing. The grid must already be at a line-solving fixed point. Every
// unknown cell is tried both ways on a copy (line solving only, seeded from
// the cell's own row and column). One way contradicting settles the cell the
// other way, with that trial's whole propagated grid adopted. When neither
// way contradicts, the cells both trials settle the same way are merged in.
// Passes repeat until a full pass moves nothing or the work budget runs out.
// ---------------------------------------------------------------------------
function probe(s: Solver, grid: Int8Array, budget: number): Status {
  const { width: W, height: H } = s.p;
  const deadline = s.work + budget;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (s.work > deadline) return 'stuck';
      const trials: { g: Int8Array; status: Status }[] = [];
      for (const value of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = value;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const status = propagate(s, g, dr, dc);
        trials.push({ g, status });
        if (s.work > deadline) return 'stuck';
      }
      const [a, b] = trials as [{ g: Int8Array; status: Status }, { g: Int8Array; status: Status }];
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'solved' && b.status !== 'solved') { grid.set(a.g); return 'solved'; }
      if (b.status === 'solved' && a.status !== 'solved') { grid.set(b.g); return 'solved'; }
      if (a.status === 'contradiction' || b.status === 'contradiction') {
        grid.set(a.status === 'contradiction' ? b.g : a.g);
        moved = true;
        continue;
      }
      let merged = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
          grid[i] = a.g[i]!;
          merged = true;
        }
      }
      if (merged) {
        const d = allDirty(s.p);
        const st = propagate(s, grid, d.rows, d.cols);
        if (st !== 'stuck') return st;
        moved = true;
      }
    }
    if (!moved) return countUnknown(grid) === 0 ? 'solved' : 'stuck';
  }
}

// ---------------------------------------------------------------------------
// Depth-first search. Each node line-solves to a fixed point; while the
// unknown count is at most probeBelow and the node is shallow, it probes too.
// The branch cell is the first unknown of the row or column with the fewest
// unknowns left, tried filled first. The search gives up when its work
// budget is spent, leaving the caller with the fixed-point grid it started
// from (the search never writes into the caller's grid until it solves).
// ---------------------------------------------------------------------------
function search(s: Solver, start: Int8Array, budget: number, probeBelow: number, emptyFirst = false): Int8Array | null {
  const { width: W, height: H } = s.p;
  const deadline = s.work + budget;
  const visit = (grid: Int8Array, depth: number): Int8Array | null => {
    if (s.work > deadline) return null;
    const d = allDirty(s.p);
    let status = propagate(s, grid, d.rows, d.cols);
    if (status === 'solved') return grid;
    if (status === 'contradiction') return null;
    if (probeBelow > 0 && depth <= 3 && countUnknown(grid) <= probeBelow) {
      status = probe(s, grid, Math.max(0, deadline - s.work));
      if (status === 'solved') return grid;
      if (status === 'contradiction' || s.work > deadline) return null;
    }
    // Branch cell: first unknown of the line with the fewest unknowns.
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    if (best < 0) return null;
    for (const value of emptyFirst ? [EMPTY, FILLED] : [FILLED, EMPTY]) {
      const g = grid.slice();
      g[best] = value;
      const found = visit(g, depth + 1);
      if (found !== null) return found;
      if (s.work > deadline) return null;
    }
    return null;
  };
  return visit(start.slice(), 0);
}

// ---------------------------------------------------------------------------
// One puzzle end to end. Budgets scale with the grid: small and medium
// puzzles get deep probing (which settles nearly everything on its own),
// large ones get a bounded search instead, since probing thousands of
// unknown cells costs more than it settles there.
// ---------------------------------------------------------------------------
function solvePuzzle(p: Puzzle): Int8Array {
  const s = makeSolver(p);
  const grid = new Int8Array(p.width * p.height);
  const d = allDirty(p);
  let status = propagate(s, grid, d.rows, d.cols);
  if (status !== 'stuck') return grid;
  const cells = p.width * p.height;
  if (cells <= 2600) {
    status = probe(s, grid, cells <= 900 ? 120000 : 300000);
    if (status !== 'stuck') return grid;
    const found = search(s, grid, 200000, 400);
    if (found !== null) return found;
  } else {
    // Two shorter searches with opposite value orders diversify better than
    // one long one: on the kit's practice and drawn sets a single order spent
    // well past this combined budget without finishing a large puzzle.
    const first = search(s, grid, 55000, 0);
    if (first !== null) return first;
    const second = search(s, grid, 55000, 0, true);
    if (second !== null) return second;
  }
  return grid;
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
}
