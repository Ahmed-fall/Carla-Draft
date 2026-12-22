/**
 * A quadtree over image patches under a token budget: the mechanism DriveSPLIT puts in front of the vision encoder.
 *
 * The image is a grid of 56 px regions. Each costs 1 token whole, 4 when split into 28 px patches, and each 28 px patch
 * costs 4 when split again into 14 px. Every split therefore adds 3 tokens, and we spend the budget on the
 * highest-scoring splits first. Two 448 px tiles make 16 x 8 regions, so a full split is 2,048 patches.
 */
export type Quadtree = {
  cols: number;
  rows: number;
  /** 1 when the 56 px region is split. */
  roots: Uint8Array;
  /** 1 when the 28 px patch is split into 14 px, on a (2*cols) x (2*rows) grid. */
  mids: Uint8Array;
  tokens: number;
};

export const maxTokens = (cols: number, rows: number) => cols * rows * 16;

/** Score of a cell whose top-left is (x, y) with side `size`, all in units of 56 px regions. */
export type Score = (x: number, y: number, size: number) => number;

/** A little loyalty to the previous choice, so cells near the cut don't flicker between frames. */
const STICKY = 0.12;

export function buildQuadtree(cols: number, rows: number, rho: number, score: Score, prev?: Quadtree): Quadtree {
  const nRoot = cols * rows;
  const w = cols * 2;
  const roots = new Uint8Array(nRoot);
  const mids = new Uint8Array(nRoot * 4);
  const budget = Math.round(maxTokens(cols, rows) * Math.min(1, Math.max(0, rho)));
  const same = prev && prev.cols === cols && prev.rows === rows ? prev : undefined;
  let tokens = nRoot;

  // Binary max-heap of cells. id < nRoot is a 56 px region, the rest are 28 px patches.
  const ids: number[] = [];
  const keys: number[] = [];
  const push = (id: number, key: number) => {
    let i = ids.length;
    ids.push(id);
    keys.push(key);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (keys[p] >= keys[i]) break;
      [ids[p], ids[i]] = [ids[i], ids[p]];
      [keys[p], keys[i]] = [keys[i], keys[p]];
      i = p;
    }
  };
  const pop = () => {
    const top = ids[0];
    const id = ids.pop()!;
    const key = keys.pop()!;
    if (ids.length) {
      ids[0] = id;
      keys[0] = key;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < ids.length && keys[l] > keys[m]) m = l;
        if (r < ids.length && keys[r] > keys[m]) m = r;
        if (m === i) break;
        [ids[m], ids[i]] = [ids[i], ids[m]];
        [keys[m], keys[i]] = [keys[i], keys[m]];
        i = m;
      }
    }
    return top;
  };

  for (let i = 0; i < nRoot; i++) push(i, score(i % cols, Math.floor(i / cols), 1) + (same?.roots[i] ? STICKY : 0));
  while (ids.length && tokens + 3 <= budget) {
    const id = pop();
    tokens += 3;
    if (id >= nRoot) {
      mids[id - nRoot] = 1;
      continue;
    }
    roots[id] = 1;
    const cx = (id % cols) * 2;
    const cy = Math.floor(id / cols) * 2;
    for (let q = 0; q < 4; q++) {
      const mx = cx + (q & 1);
      const my = cy + (q >> 1);
      const m = my * w + mx;
      push(nRoot + m, score(mx / 2, my / 2, 0.5) * 0.8 + (same?.mids[m] ? STICKY : 0));
    }
  }
  return { cols, rows, roots, mids, tokens };
}
