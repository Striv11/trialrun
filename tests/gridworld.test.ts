import { expect, test } from "vitest";
import { CLASSIC, Gridworld } from "../src/core/gridworld";

test("moves, walls and edges", () => {
  const g = new Gridworld(CLASSIC);
  const s = g.reset();
  expect(s).toBe(8); // bottom-left
  expect(g.step(3).state).toBe(8); // edge: stay
  expect(g.step(0).state).toBe(4);
  expect(g.step(1).state).toBe(4); // wall at (1,1)
});

test("goal and pit terminate with +1 / -1", () => {
  const g = new Gridworld(["SG"]);
  g.reset();
  expect(g.step(1)).toEqual({ state: 1, reward: 1, done: true });
  const p = new Gridworld(["SXG"]);
  p.reset();
  expect(p.step(1)).toEqual({ state: 1, reward: -1, done: true });
});

test("rejects malformed maps", () => {
  expect(() => new Gridworld(["S.", "."])).toThrow();
  expect(() => new Gridworld(["..G"])).toThrow(/S/);
  expect(() => new Gridworld(["S.."])).toThrow(/G/);
});
