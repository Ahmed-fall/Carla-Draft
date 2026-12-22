import assert from "node:assert/strict";
import { test } from "node:test";
import { along, blockBox, diffWords, fit, impliedSpeed, promptAfter, promptText, tokensOf } from "./frame-view.ts";
import type { Pt } from "./geometry.ts";

test("mask index 64 is the top-left block of the right tile", () => {
  assert.deepEqual(blockBox(64), { tile: 1, row: 0, col: 0, x: 512, y: 0 });
  assert.deepEqual(blockBox(0), { tile: 0, row: 0, col: 0, x: 0, y: 0 });
  const last = blockBox(127);
  assert.equal(last.x + 64, 1024);
  assert.ok(Math.abs(last.y + 359 / 8 - 359) < 1e-9);
});

test("merged blocks give the token counts the backend reports", () => {
  for (const [merged, tokens] of [[0, 512], [51, 359], [85, 257], [111, 179]])
    assert.equal(tokensOf(Array.from({ length: 128 }, (_, i) => i < merged)), tokens);
});

test("fit keeps both axes at one scale and every point inside", () => {
  const pts: Pt[] = [[10, -18], [42, 3]];
  const e = fit([pts], 0.8);
  assert.ok(Math.abs((e.y1 - e.y0) / (e.x1 - e.x0) - 0.8) < 1e-9);
  for (const [x, y] of pts) assert.ok(x > e.x0 && x < e.x1 && y > e.y0 && y < e.y1);
});

test("speed plan: implied speed and position in time", () => {
  const wps: Pt[] = [[2, 0], [4, 0], [5, 0]];
  assert.deepEqual(impliedSpeed(wps), [8, 8, 4]);
  assert.deepEqual(along(wps, 0.375).p, [3, 0]);
  assert.deepEqual(along(wps, 99).p, [5, 0]);
});

test("word diff keeps shared words and marks the rest", () => {
  assert.deepEqual(diffWords("Slow down now", "Do not slow down now").map((p) => p.kind), ["gone", "new", "same"]);
  assert.deepEqual(diffWords("a b", "a b"), [{ text: "a b", kind: "same" }]);
});

test("prompts match SimLingo's wording, and swaps are read back from the backend's description", () => {
  const f = { speed: 9.03, command: 1, next_command: 4, target_points: [[22.8, -7.2], [44.9, -24]] as Pt[] };
  assert.equal(
    promptText(f, "command"),
    "Current speed: 9.0 m/s. Command: go left at the next intersection in 23 meter then follow the road. What should the ego do next?",
  );
  const [before, after] = promptAfter("ES_SWAP_SPEED", "speed in the prompt 9.0 -> 15.0 m/s (donor frame)", f)!;
  assert.match(before, /Current speed: 9\.0 m\/s/);
  assert.match(after, /Current speed: 15\.0 m\/s/);
  assert.match(promptAfter("CMD_SWAP", "navigation command 1 -> 2", f)![1], /go right/);
  assert.equal(promptAfter("NEGATE", "x", f), null);
});
