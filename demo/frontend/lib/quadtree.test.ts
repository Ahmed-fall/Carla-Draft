import assert from "node:assert/strict";
import { test } from "node:test";
import { buildQuadtree, maxTokens } from "./quadtree.ts";

const flat = () => 0;

test("a full budget splits everything: 2,048 patches for two tiles", () => {
  const q = buildQuadtree(16, 8, 1, flat);
  assert.equal(q.tokens, 2048);
  assert.equal(maxTokens(16, 8), 2048);
  assert.ok(q.mids.every(Boolean));
});

test("the realised budget is within one split of the target", () => {
  for (const rho of [0.85, 0.7, 0.5, 0.35]) {
    const q = buildQuadtree(16, 8, rho, (x, y) => Math.sin(x * 3 + y));
    const target = Math.round(2048 * rho);
    assert.ok(q.tokens <= target && target - q.tokens < 3, `${rho}: ${q.tokens} vs ${target}`);
  }
});

test("tokens equal the cells drawn, and no 28 px patch splits inside a whole region", () => {
  const q = buildQuadtree(16, 8, 0.35, (x) => x);
  let n = 0;
  for (let i = 0; i < 128; i++) {
    const cx = (i % 16) * 2;
    const cy = Math.floor(i / 16) * 2;
    const kids = [0, 1, 2, 3].map((k) => q.mids[(cy + (k >> 1)) * 32 + cx + (k & 1)]);
    if (!q.roots[i]) assert.ok(kids.every((k) => k === 0));
    n += q.roots[i] ? kids.reduce((a, k) => a + (k ? 4 : 1), 0) : 1;
  }
  assert.equal(n, q.tokens);
});

test("detail goes where the score is", () => {
  const q = buildQuadtree(16, 8, 0.2, (x) => (x > 12 ? 1 : 0));
  assert.equal(q.roots[15], 1);
  assert.equal(q.roots[0], 0);
});
