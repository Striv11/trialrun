import { describe, expect, it } from "vitest";
import { DQN_DEFAULTS, Dqn, type VecEnv } from "../src/core/dqn";
import { CLASSIC, Gridworld } from "../src/core/gridworld";
import { Rng } from "../src/core/rng";
import { Snake } from "../src/core/snake";
import { valueIteration } from "../src/core/valueiteration";

function oneHot(env: Gridworld): VecEnv {
  const enc = (s: number) => {
    const v = new Float32Array(env.numStates);
    v[s] = 1;
    return v;
  };
  return {
    numActions: env.numActions,
    reset: () => enc(env.reset()),
    step: (a) => {
      const r = env.step(a);
      return { obs: enc(r.state), reward: r.reward, done: r.done };
    },
  };
}

describe("DQN", () => {
  it("solves the classic gridworld in one-hot form (values near optimum, greedy path reaches goal)", () => {
    const env = new Gridworld(CLASSIC);
    const dqn = new Dqn(
      oneHot(env),
      env.numStates,
      { ...DQN_DEFAULTS, epsilon: 0.3 },
      new Rng(5),
    );
    for (let e = 0; e < 400; e++) dqn.runEpisode(60);
    const opt = valueIteration(env, DQN_DEFAULTS.gamma);
    const start = env.reset();
    const enc = (s: number) => {
      const v = new Float32Array(env.numStates);
      v[s] = 1;
      return v;
    };
    const v = Math.max(...dqn.qValues(enc(start)));
    expect(Math.abs(v - opt[start]!)).toBeLessThan(0.25);
    // greedy rollout reaches the goal
    let s = start;
    let last = { reward: 0, done: false };
    for (let i = 0; i < 20 && !last.done; i++) {
      const r = env.step(dqn.greedy(enc(s)));
      s = r.state;
      last = r;
    }
    expect(last.done).toBe(true);
    expect(last.reward).toBe(1);
  });

  it("is deterministic per seed", () => {
    const run = () => {
      const env = new Gridworld(CLASSIC);
      const d = new Dqn(oneHot(env), env.numStates, DQN_DEFAULTS, new Rng(9));
      return Array.from({ length: 30 }, () => d.runEpisode(40));
    };
    expect(run()).toEqual(run());
  });

  it("learns Snake above a random baseline", () => {
    const mk = (seed: number): VecEnv => {
      const g = new Snake(6, seed, 60);
      return {
        numActions: g.numActions,
        reset: () => (g.reset(), g.features()),
        step: (a) => {
          const r = g.step(a);
          return { obs: g.features(), reward: r.reward, done: r.done };
        },
      };
    };
    const evalReturn = (pick: (o: Float32Array) => number, seed: number) => {
      const g = new Snake(6, seed, 60);
      let tot = 0;
      for (let e = 0; e < 100; e++) {
        g.reset();
        for (let i = 0; i < 300; i++) {
          const r = g.step(pick(g.features()));
          tot += r.reward;
          if (r.done) break;
        }
      }
      return tot / 100;
    };
    const rr = new Rng(99);
    const random = evalReturn(() => rr.int(3), 123);
    const dqn = new Dqn(
      mk(1),
      11,
      {
        ...DQN_DEFAULTS,
        hidden: [32],
        epsilon: 0.1,
        gamma: 0.9,
        buffer: 20000,
        lr: 0.002,
      },
      new Rng(2),
    );
    for (let e = 0; e < 600; e++) dqn.runEpisode(300);
    const learned = evalReturn((o) => dqn.greedy(o), 123);
    console.log("snake random", random.toFixed(2), "dqn", learned.toFixed(2));
    expect(learned).toBeGreaterThan(random + 0.5);
  });
});
