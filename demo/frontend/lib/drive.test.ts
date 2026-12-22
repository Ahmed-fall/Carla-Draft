import assert from "node:assert/strict";
import { test } from "node:test";
import { driveOn, fromCar, onRoad, poseAt, worldAt } from "./drive.ts";
import { roadPoint, type Pt } from "./geometry.ts";
import { worldForFrame } from "./scene.ts";

const near = (a: number, b: number, e = 1e-6) => assert.ok(Math.abs(a - b) < e, `${a} is not ${b}`);
const straight = Array.from({ length: 10 }, (_, i): Pt => [(i + 1) * 2, 0]);
const bend = Array.from({ length: 10 }, (_, i): Pt => roadPoint(0.03, (i + 1) * 2));

test("the drive passes through every waypoint and ends on the last one", () => {
  bend.forEach((w, i) => {
    const { p } = poseAt(bend, (i + 1) * 0.25);
    near(p[0], w[0]);
    near(p[1], w[1]);
  });
  assert.deepEqual(poseAt(bend, 99).p, poseAt(bend, 2.5).p);
  near(poseAt(straight, 1.1).speed, 8);
});

test("the heading starts straight ahead and never jumps", () => {
  near(poseAt(bend, 0).heading, 0);
  for (let t = 0; t < 2.5; t += 1 / 60) assert.ok(Math.abs(poseAt(bend, t + 1 / 60).heading - poseAt(bend, t).heading) < 0.02);
});

test("a stopped car stays put and keeps its heading", () => {
  const { p, heading, speed } = poseAt(Array.from({ length: 10 }, (): Pt => [0, 0]), 1);
  assert.deepEqual([...p, heading, speed].map((v) => v + 0), [0, 0, 0, 0]);
});

test("a pose on the road reads back the distance, offset and angle that made it", () => {
  for (const k of [0, 0.03, -0.05]) {
    const r = onRoad(k, { p: roadPoint(k, 12, 0.7), heading: k * 12 + 0.1 });
    near(r.s, 12);
    near(r.lat, 0.7);
    near(r.yaw, 0.1);
  }
});

test("the car steers along the path at the speed of the waypoints, past the path's end if it must", () => {
  const left = Array.from({ length: 20 }, (_, i): Pt => [(i + 1) * 0.8, -(i + 1) * 0.6]);
  const { stops, path } = driveOn(left, Array.from({ length: 10 }, (_, i): Pt => [(i + 1) * 2.5, 0]));
  near(stops[3][0], 8);
  near(stops[3][1], -6);
  near(stops[9][0], 20);
  near(path[path.length - 1][1], -15);
  assert.deepEqual(driveOn(left, [[0, 0], [0, 0]]).stops, [[0, 0], [0, 0]]);
});

test("points on the plan pass under the car", () => {
  const pose = poseAt(bend, 1);
  const [here] = fromCar([pose.p], pose);
  near(here[0], 0);
  near(here[1], 0);
  assert.ok(fromCar([bend[9]], pose)[0][0] > 0);
});

test("an accident frame shows the crash beside the lane, not in it", () => {
  const world = worldForFrame({ id: "a", label: "slow", scenario: "Accident", k: 0, speed: 9 });
  const cars = world.actors.filter((a) => a.kind === "wreck");
  assert.deepEqual(cars.map((a) => a.role).sort(), ["crashed", "police", "struck"]);
  // Half the length and width of a car, turned: how far it reaches towards the lane. The passing car is 1 m wide each side.
  for (const a of cars) assert.ok(a.lat - 2.15 * Math.abs(Math.sin(a.yaw)) - 0.95 * Math.cos(a.yaw) > 1.75, a.role);
});

test("nobody is driven into: the crossing lies beyond the drive and traffic ahead pulls away", () => {
  for (const speed of [0, 4, 9, 13]) {
    for (const [label, scenario] of [["slow", "PedestrianCrossing"], ["slow", "YieldToEmergencyVehicle"], ["keep", "PedestrianCrossing"], ["keep", "ParkedObstacle"]]) {
      // A slow plan covers about two thirds of the distance the first speed would.
      const wps = Array.from({ length: 10 }, (_, i): Pt => [(i + 1) * 0.25 * speed * (label === "slow" ? 0.7 : 1), 0]);
      const world = worldForFrame({ id: "a", label, scenario, k: 0, speed });
      const end = worldAt(world, poseAt(wps, 2.5), 2.5, speed);
      for (const a of end.actors) if (Math.abs(world.actors[end.actors.indexOf(a)].lat) < 2) assert.ok(a.s > 3, `${a.kind} at ${a.s}`);
    }
  }
});
