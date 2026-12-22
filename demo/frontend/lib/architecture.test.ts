import assert from "node:assert/strict";
import { test } from "node:test";
import { NARROW, ORDER, PARTS, WIDE } from "./architecture.ts";

for (const [name, l] of [["wide", WIDE], ["narrow", NARROW]] as const) {
  test(`${name} drawing: parts stay inside and never overlap`, () => {
    ORDER.forEach((a, i) => {
      const [x, y, w, h] = l.spots[a].box;
      assert.ok(x >= 0 && y >= 0 && x + w <= l.w && y + h <= l.h, a);
      for (const b of ORDER.slice(i + 1)) {
        const [u, v, p, q] = l.spots[b].box;
        assert.ok(x + w <= u || u + p <= x || y + h <= v || v + q <= y, `${a} covers ${b}`);
      }
    });
  });

  test(`${name} drawing: every wire starts and ends on the edge of the parts it names`, () => {
    const onEdge = ([px, py]: number[], [x, y, w, h]: readonly number[]) => {
      const inX = px >= x && px <= x + w;
      const inY = py >= y && py <= y + h;
      return (inX && (py === y || py === y + h)) || (inY && (px === x || px === x + w));
    };
    for (const wire of l.wires) {
      let [x, y] = [0, 0];
      let start: number[] | undefined;
      for (const [, c, args] of wire.d.matchAll(/([MHVQ])([\d. ]+)/g)) {
        const n = args.trim().split(" ").map(Number);
        if (c === "H") x = n[0];
        else if (c === "V") y = n[0];
        else [x, y] = n.slice(-2);
        start ??= [x, y];
      }
      assert.ok(onEdge(start!, l.spots[wire.from].box), `${wire.from} to ${wire.to}: start`);
      assert.ok(onEdge([x, y], l.spots[wire.to].box), `${wire.from} to ${wire.to}: end`);
    }
  });
}

test("both drawings show the same connections, and links between parts exist", () => {
  const pairs = (l: typeof WIDE) => l.wires.map((w) => `${w.from}>${w.to}`);
  assert.deepEqual(pairs(WIDE), pairs(NARROW));
  for (const p of ORDER) for (const q of PARTS[p].with) assert.ok(PARTS[q] && q !== p);
});
