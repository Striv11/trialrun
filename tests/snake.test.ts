import { describe, expect, test } from "vitest";
import { BODY, FOOD, HEAD, Snake } from "../src/core/snake";

test("initial observation has head, body and food", () => {
  const s = new Snake(6, 1);
  const o = Array.from(s.reset());
  expect(o.filter((c) => c === HEAD)).toHaveLength(1);
  expect(o.filter((c) => c === BODY)).toHaveLength(1);
  expect(o.filter((c) => c === FOOD)).toHaveLength(1);
});

test("running into a wall ends the episode with -1", () => {
  const s = new Snake(6, 1);
  let r = s.step(0);
  for (let i = 0; i < 6 && !r.done; i++) r = s.step(0);
  expect(r.done).toBe(true);
  expect(r.reward).toBe(-1);
});

test("turning changes direction and is deterministic per seed", () => {
  const run = (seed: number) => {
    const s = new Snake(8, seed);
    const out: number[] = [];
    for (const a of [0, 1, 2, 2, 0]) out.push(...s.step(a).obs);
    return out;
  };
  expect(run(4)).toEqual(run(4));
  const s = new Snake(8, 1);
  const before = Array.from(s.observe()).indexOf(HEAD);
  s.step(1); // turn left from facing right -> up
  expect(Array.from(s.observe()).indexOf(HEAD)).toBe(before - 8);
});

test("eating food grows the snake and scores", () => {
  // Steer greedily toward food by brute force over a few seeds until it eats.
  const s = new Snake(5, 3);
  let ate = false;
  for (let i = 0; i < 200 && !ate; i++) {
    const o = s.observe();
    const h = Array.from(o).indexOf(HEAD);
    const f = Array.from(o).indexOf(FOOD);
    const [hx, hy, fx, fy] = [h % 5, Math.floor(h / 5), f % 5, Math.floor(f / 5)];
    // Try each action on a fresh clone-free heuristic: pick the action that is not fatal.
    const r = s.step(fx > hx || fy !== hy ? (i % 3 === 0 ? 2 : 0) : 0);
    if (r.done) s.reset();
    ate = s.score > 0;
  }
  expect(s.score).toBeGreaterThan(0);
});

test("rejects tiny boards and bad actions", () => {
  expect(() => new Snake(2)).toThrow();
  expect(() => new Snake(6).step(3)).toThrow();
});

describe("Snake.features", () => {
  test("reports heading, wall danger and food direction", () => {
    const g = new Snake(6, 1);
    const f = g.features();
    expect(f.length).toBe(11);
    expect(f[4]).toBe(1); // heading right at reset
    expect(f.slice(3, 7).reduce((a, b) => a + b, 0)).toBe(1);
    for (let i = 0; i < 3; i++) g.step(0); // run into the right wall
    expect(g.features()[0]).toBe(1);
  });
});
