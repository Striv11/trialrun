import { expect, test } from "vitest";
import { CLASSIC, Gridworld } from "../src/core/gridworld";
import { QAgent } from "../src/core/qlearning";
import { Rng } from "../src/core/rng";
import { valueIteration } from "../src/core/valueiteration";

test("value iteration finds the shortest path value", () => {
  const g = new Gridworld(["S.G"], -0.1);
  const v = valueIteration(g, 1);
  expect(v[1]).toBeCloseTo(1, 9); // one step from goal
  expect(v[0]).toBeCloseTo(0.9, 9);
});

test("Q-learning converges near the optimal values and reaches the goal", () => {
  const g = new Gridworld(CLASSIC);
  const gamma = 0.95;
  const agent = new QAgent(g, { alpha: 0.2, gamma, epsilon: 0.2 }, new Rng(7));
  for (let i = 0; i < 3000; i++) agent.runEpisode();
  const opt = valueIteration(g, gamma);
  for (const s of [8, 4, 0, 1, 2]) {
    expect(Math.abs(agent.value(s) - opt[s]!)).toBeLessThan(0.1);
  }
  agent.cfg.epsilon = 0;
  expect(agent.runEpisode()).toBeGreaterThan(0.7);
});

test("training is deterministic for a seed", () => {
  const run = () => {
    const a = new QAgent(
      new Gridworld(CLASSIC),
      { alpha: 0.3, gamma: 0.9, epsilon: 0.1 },
      new Rng(3),
    );
    for (let i = 0; i < 50; i++) a.runEpisode();
    return Array.from(a.q);
  };
  expect(run()).toEqual(run());
});
