// Nonogram solver — line solving (exact DP over block placements) + full
// probing + depth-first search, under a deterministic work budget.
//
// One run answers a whole set of puzzles: it reads /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt ('#' filled, '.' empty). Work is counted
// in line solves, never in wall-clock time, so two runs on the same set write
// the same bytes. No network, no randomness, no environment input.
//
// Method:
//   1. solveLine: for one line, forward/backward DP over the clue's blocks
//      finds every placement consistent with the known cells, then writes
//      the cells all placements agree on (filled where every placement has
//      a block, empty where no placement has one). Contradiction when no
//      placement fits.
//   2. lineSolve: solveLine over every row and column to a fixed point.
//   3. probe: at a stuck grid, try every unknown cell both ways; a value
//      that contradicts is ruled out, and the cells both trials agree on
//      are kept. Repeats until a full pass moves nothing.
//   4. search: depth-first search, probing at every node, branching on
//      the first unknown cell of the most constrained line, filled
//      first.
// Puzzles are attempted smallest first so cheap points are banked before
// the shared work budget goes to the big ones. A puzzle the budget runs
// out on is answered with its line-solved partial grid (unknowns empty),
// which is always a validly formatted answer.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total line solves for the whole set. Calibrated on the practice set so
// the slowest local execution stays well inside the 60 s wall budget.
const TOTAL_BUDGET = 3000000;

/** Scratch buffers for solveLine, reused across every call of one search
 *  (a line solve allocates nothing of its own). */
function makeScratch(pz) {
  const maxL = Math.max(pz.w, pz.h);
  let maxK = 0;
  for (const c of [...pz.rows, ...pz.cols]) if (c.length > maxK) maxK = c.length;
  return {
    ePre: new Int32Array(maxL + 1),
    fPre: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    mark: new Int32Array(maxL + 1),
  };
}

/** One line solved exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue`
 *  the block lengths. Writes the cells every consistent placement agrees
 *  on into `out`. Returns false when no placement fits. */
function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  // The scratch is shared: clear exactly the ranges this call uses, so no
  // value from an earlier, longer line leaks in.
  S.fwd.fill(0, 0, (k + 1) * W1);
  S.bwd.fill(0, 0, (k + 1) * (L + 2));
  S.canEmpty.fill(0, 0, L);
  S.mark.fill(0, 0, L + 1);
  const ePre = S.ePre;
  const fPre = S.fPre;
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === EMPTY ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;
  const noFilled = (a, b) => fPre[b] - fPre[a] === 0;
  // fwd[j * W1 + i]: blocks 0..j-1 fit in cells [0, i).
  const fwd = S.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j * W2 + i]: blocks j..k-1 fit in cells [i, L).
  const W2 = L + 2;
  const bwd = S.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  // A cell may be empty when some split of the blocks leaves it out.
  const canEmpty = S.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell is filled in some placement when a block can cover it.
  const mark = S.mark;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** The block lengths of one line of cells. */
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a full grid satisfies every clue. */
function verify(pz, grid) {
  const { w, h, rows, cols } = pz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++) {
    if (!same(lineClue(grid.subarray(y * w, (y + 1) * w)), rows[y])) return false;
  }
  for (let x = 0; x < w; x++) {
    const col = [];
    for (let y = 0; y < h; y++) col.push(grid[y * w + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/** Line solving to a fixed point on `grid` (changed in place).
 *  `B` is {left} line solves remaining, `S` the shared scratch. Returns
 *  'solved' | 'stuck' | 'contradiction' | 'over' (budget spent). */
function lineSolve(pz, grid, B, S, dR, dC) {
  const { w, h, rows, cols } = pz;
  const rowD = dR || new Uint8Array(h).fill(1);
  const colD = dC || new Uint8Array(w).fill(1);
  const rBuf = new Int8Array(w);
  const rOut = new Int8Array(w);
  const cBuf = new Int8Array(h);
  const cOut = new Int8Array(h);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (!rowD[y]) continue;
      rowD[y] = 0;
      let unk = 0;
      for (let x = 0; x < w; x++) {
        rBuf[x] = grid[y * w + x];
        if (rBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (--B.left < 0) return 'over';
      if (!solveLine(rBuf, rows[y], rOut, S)) return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (rOut[x] !== rBuf[x]) {
          grid[y * w + x] = rOut[x];
          colD[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colD[x]) continue;
      colD[x] = 0;
      let unk = 0;
      for (let y = 0; y < h; y++) {
        cBuf[y] = grid[y * w + x];
        if (cBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (--B.left < 0) return 'over';
      if (!solveLine(cBuf, cols[x], cOut, S)) return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (cOut[y] !== cBuf[y]) {
          grid[y * w + x] = cOut[y];
          rowD[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(pz, grid) ? 'solved' : 'contradiction';
}

/** Line solving with one cell set, on a copy. */
function trial(pz, grid, cell, value, B, S) {
  const g = grid.slice();
  g[cell] = value;
  const dR = new Uint8Array(pz.h);
  const dC = new Uint8Array(pz.w);
  dR[(cell / pz.w) | 0] = 1;
  dC[cell % pz.w] = 1;
  return { grid: g, status: lineSolve(pz, g, B, S, dR, dC) };
}

/** Probing on `grid` (changed in place): line solving, then each unknown
 *  cell tried both ways; a contradicting value is ruled out, the cells
 *  both trials agree on are kept. Repeats until a full pass moves
 *  nothing. */
function probe(pz, grid, B, S) {
  let r = lineSolve(pz, grid, B, S);
  if (r !== 'stuck') return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(pz, grid, cell, FILLED, B, S);
      if (a.status === 'over') return 'over';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(pz, grid, cell, EMPTY, B, S);
      if (b.status === 'over') return 'over';
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(pz, grid, B, S);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/** The unknown cell to branch on: the first unknown cell of the line
 *  (row or column) with the fewest unknown cells. */
function branchCell(pz, grid) {
  const { w, h } = pz;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/** Choose the branch cell by lookahead: try a sample of candidate cells
 *  both ways (line solving only) and pick the one whose weaker side still
 *  settles the most cells. Candidates are the first unknown cells of the
 *  lines with the fewest unknowns. After probing, no trial contradicts
 *  or solves, so every trial is 'stuck' (or 'over'). Returns
 *  {cell, first} or {over: true} or {solvedGrid}. */
function lookaheadCell(pz, grid, B, S) {
  const { w, h } = pz;
  const lines = [];
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0) lines.push([n, first]);
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0) lines.push([n, first]);
  }
  lines.sort((a, b) => a[0] - b[0]);
  const cands = lines.slice(0, 24).map((l) => l[1]);
  const settled = (t) => {
    let n = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && t[i] !== UNKNOWN) n++;
    }
    return n;
  };
  let bestCell = -1;
  let bestScore = -1;
  let bestFirst = FILLED;
  for (const cell of cands) {
    const a = trial(pz, grid, cell, FILLED, B, S);
    if (a.status === 'over') return { over: true };
    if (a.status === 'solved') return { solvedGrid: a.grid };
    const b = trial(pz, grid, cell, EMPTY, B, S);
    if (b.status === 'over') return { over: true };
    if (b.status === 'solved') return { solvedGrid: b.grid };
    if (a.status === 'contradiction' && b.status === 'contradiction') {
      return { contradiction: true };
    }
    const score = Math.min(settled(a.grid), settled(b.grid));
    if (score > bestScore) {
      bestScore = score;
      bestCell = cell;
      bestFirst = settled(a.grid) >= settled(b.grid) ? FILLED : EMPTY;
    }
  }
  return { cell: bestCell, first: bestFirst, score: bestScore };
}

/** Depth-first search for one solution. `B` is the shared {left} budget.
 *  Every node is settled by probing (line solving + trying each unknown
 *  cell both ways); branching is on the first unknown cell of the most
 *  constrained line, filled first. Probing is what cracks the small and
 *  medium puzzles; the budget cap is what stops the big ones from
 *  eating the whole set. Returns {solved, grid, over}. */
function search(pz, B) {
  const S = makeScratch(pz);
  let solution = null;
  let over = false;
  const visit = (grid) => {
    if (over || solution) return;
    const st = probe(pz, grid, B, S);
    if (st === 'over') {
      over = true;
      return;
    }
    if (st === 'contradiction') return;
    if (st === 'solved') {
      solution = grid;
      return;
    }
    const la = lookaheadCell(pz, grid, B, S);
    if (la.over) {
      over = true;
      return;
    }
    if (la.solvedGrid) {
      solution = la.solvedGrid;
      return;
    }
    if (la.contradiction) return;
    const cell = la.score > 0 ? la.cell : branchCell(pz, grid);
    const other = la.first === FILLED ? EMPTY : FILLED;
    const order = la.score > 0 ? [la.first, other] : [FILLED, EMPTY];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      visit(g);
      if (over || solution) return;
    }
  };
  visit(new Int8Array(pz.w * pz.h));
  return { solved: solution !== null, grid: solution, over };
}

/** Parse puzzle.txt: "<width> <height>", then one clue line a row and one
 *  a column; an empty line's clue is "0". */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

/** A grid as solution.txt text. Unknown cells are written empty. */
function gridText(pz, grid) {
  const out = [];
  for (let y = 0; y < pz.h; y++) {
    let s = '';
    for (let x = 0; x < pz.w; x++) s += grid[y * pz.w + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

/** Line solving alone, for the fallback grid of a puzzle the search
 *  could not finish. */
function partialGrid(pz, B) {
  const g = new Int8Array(pz.w * pz.h);
  lineSolve(pz, g, B, makeScratch(pz));
  return g;
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    pz: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  // Smallest first: bank the cheap points before the shared budget goes
  // to the big puzzles.
  puzzles.sort((a, b) => a.pz.w * a.pz.h - b.pz.w * b.pz.h);
  const B = { left: TOTAL_BUDGET };
  for (const { id, pz } of puzzles) {
    // Small and medium puzzles get a generous cap: probing cracks them
    // fast. Big puzzles get a small one: they are propagation-resistant
    // and would otherwise eat the whole wall budget unsolved.
    const cells = pz.w * pz.h;
    const cap = Math.min(B.left, cells <= 2500 ? 2000000 : 60000);
    const sub = { left: cap };
    const r = search(pz, sub);
    B.left -= cap - sub.left;
    let grid;
    if (r.solved) {
      grid = r.grid;
    } else {
      grid = partialGrid(pz, { left: 50000 });
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(pz, grid));
  }
}

main();
