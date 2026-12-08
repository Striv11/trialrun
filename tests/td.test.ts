import { expect, test } from "vitest";
import { CLIFF, CLIFF_REWARD, Gridworld, WINDY, WINDY_WIND } from "../src/core/gridworld";
import { Rng } from "../src/core/rng";
import { TdAgent, type TdAlgorithm } from "../src/core/td";

const CFG = { alpha: 0.5, gamma: 1, epsilon: 0.1 };

/** Row of the cliff map the greedy path walks along (3 = next to the cliff). */
function greedyPath(agent: TdAgent, g: Gridworld): number[] {
  let s = g.reset();
  const rows: number[] = [];
  for (let t = 0; t < 40; t++) {
    const r = g.step(agent.greedy(s));
    rows.push(Math.floor(r.state / g.width));
    s = r.state;
    if (r.done) break;
  }
  return rows;
}

function trainCliff(alg: TdAlgorithm, seed: number): TdAgent {
  const g = new Gridworld(CLIFF, -1);
  const agent = new TdAgent(g, alg, CFG, new Rng(seed));
  for (let i = 0; i < 3000; i++) agent.runEpisode(500);
  return agent;
}

test("cliff cells reset to start with a big penalty and are not terminal", () => {
  const g = new Gridworld(CLIFF, -1);
  g.reset();
  const r = g.step(1); // from S move right onto C
  expect(r).toEqual({ state: 36, reward: CLIFF_REWARD, done: false });
});

test("SARSA takes the safer path than Q-learning on cliff walking", () => {
  const g = new Gridworld(CLIFF, -1);
  const sarsa = trainCliff("sarsa", 11);
  const q = trainCliff("q", 11);
  const minRow = (rows: number[]) => Math.min(...rows);
  // Q-learning hugs the cliff (row 2 is adjacent to cliff row 3 cells);
  // SARSA keeps away from it, travelling in a higher row.
  expect(minRow(greedyPath(sarsa, g))).toBeLessThan(2);
  expect(greedyPath(q, g).filter((r) => r === 2).length).toBeGreaterThan(
    greedyPath(sarsa, g).filter((r) => r === 2).length,
  );
});

test("Expected SARSA also learns a safe path and reaches the goal", () => {
  const g = new Gridworld(CLIFF, -1);
  const agent = trainCliff("expected-sarsa", 5);
  const rows = greedyPath(agent, g);
  expect(rows.length).toBeLessThan(40);
  expect(Math.min(...rows)).toBeLessThan(3);
});

test("wind pushes the agent upward", () => {
  const g = new Gridworld(WINDY, -1, WINDY_WIND);
  expect(g.transition(3 * 10 + 6, 1).state).toBe(1 * 10 + 7); // right from column 6 (wind 2)
  expect(g.transition(0, 0).state).toBe(0); // clamped at the top edge
  expect(() => new Gridworld(WINDY, -1, [1, 2])).toThrow();
});

test("SARSA solves windy gridworld", () => {
  const g = new Gridworld(WINDY, -1, WINDY_WIND);
  const agent = new TdAgent(
    g,
    "sarsa",
    { alpha: 0.5, gamma: 1, epsilon: 0.1 },
    new Rng(2),
  );
  for (let i = 0; i < 2000; i++) agent.runEpisode(1000);
  agent.cfg.epsilon = 0;
  expect(agent.runEpisode(1000)).toBeGreaterThan(-25); // optimum is -15
});
