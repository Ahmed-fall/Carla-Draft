import assert from "node:assert/strict";
import { test } from "node:test";
import { curvatureOf, displacement, project, roadPoint, SIMLINGO_CAMERA, type Pt } from "./geometry.ts";

test("the camera matches SimLingo's: f = 358.5 px, horizon at the image centre", () => {
  assert.ok(Math.abs(SIMLINGO_CAMERA.f - 358.5) < 0.1);
  const far = project(SIMLINGO_CAMERA, 1e6, 0)!;
  assert.ok(Math.abs(far[0] - 512) < 1e-6 && Math.abs(far[1] - 256) < 0.01);
});

test("y right projects to the right, and points behind the camera are dropped", () => {
  assert.ok(project(SIMLINGO_CAMERA, 10, 2)![0] > 512);
  assert.equal(project(SIMLINGO_CAMERA, -5, 0), null);
});

test("curvature survives a round trip through road points", () => {
  for (const k of [-0.06, 0.004, 0.03]) {
    const route = Array.from({ length: 40 }, (_, i): Pt => roadPoint(k, i + 1));
    assert.ok(Math.abs(curvatureOf(route) - k) < 1e-9);
  }
});

test("displacement is ADE and FDE", () => {
  assert.deepEqual(displacement([[0, 0], [0, 0]], [[0, 1], [0, 3]]), { ade: 2, fde: 3 });
});
