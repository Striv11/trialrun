import { describe, expect, it } from "vitest";
import type { VecEnv } from "../src/core/dqn";
import { CLASSIC, Gridworld } from "../src/core/gridworld";
import { PPO_DEFAULTS, Ppo, gae, softmax } from "../src/core/ppo";
import { Rng } from "../src/core/rng";
import { Snake } from "../src/core/snake";

describe("gae", () => {
  it("matches hand-computed values (lambda=0.5, gamma=0.9)", () => {
    // rewards [1,0,2], values [0.5,1,0], lastValue 4, no dones
    // d2 = 2 + 0.9*4 - 0 = 5.6 ; A2 = 5.6
    // d1 = 0 + 0.9*0 - 1 = -1 ; A1 = -1 + 0.45*5.6 = 1.52
    // d0 = 1 + 0.9*1 - 0.5 = 1.4 ; A0 = 1.4 + 0.45*1.52 = 2.084
    const { advantages, returns } = gae(
      [1, 0, 2],
      [0.5, 1, 0],
      [false, false, false],
      4,
      0.9,
      0.5,
    );
    expect(advantages[2]).toBeCloseTo(5.6, 10);
    expect(advantages[1]).toBeCloseTo(1.52, 10);
    expect(advantages[0]).toBeCloseTo(2.084, 10);
    expect(returns[0]).toBeCloseTo(2.584, 10);
  });

  it("does not bootstrap or propagate across episode boundaries", () => {
    // step 1 is terminal: d1 = 1 - 2 = -1 ; step 0 must not see A1 or V(s2)
    const { advantages } = gae([0, 1], [3, 2], [false, true], 100, 0.9, 1);
    expect(advantages[1]).toBeCloseTo(-1, 10);
    expect(advantages[0]).toBeCloseTo(0 + 0.9 * 2 - 3 + 0.9 * -1, 10);
    const cut = gae([5, 1], [3, 2], [true, true], 100, 0.9, 1);
    expect(cut.advantages[0]).toBeCloseTo(2, 10);
  });

  it("with lambda=1 and zero values equals discounted return", () => {
    const { advantages } = gae([1, 1, 1], [0, 0, 0], [false, false, true], 0, 0.5, 1);
    expect(advantages[0]).toBeCloseTo(1.75, 10);
  });
});

describe("softmax", () => {
  it("normalizes and is stable for large logits", () => {
    const p = softmax([1000, 1000, 0]);
    expect(p[0]).toBeCloseTo(0.5, 10);
    expect(p[0]! + p[1]! + p[2]!).toBeCloseTo(1, 10);
  });
});

function snakeEnv(seed: number): VecEnv {
  const g = new Snake(6, seed, 60);
  return {
    numActions: g.numActions,
    reset: () => (g.reset(), g.features()),
    step: (a) => {
      const r = g.step(a);
      return { obs: g.features(), reward: r.reward, done: r.done };
    },
  };
}

describe("PPO", () => {
  it("is deterministic per seed", () => {
    const run = () => {
      const env = new Gridworld(CLASSIC);
      const enc = (s: number) => {
        const v = new Float32Array(env.numStates);
        v[s] = 1;
        return v;
      };
      const ve: VecEnv = {
        numActions: env.numActions,
        reset: () => enc(env.reset()),
        step: (a) => {
          const r = env.step(a);
          return { obs: enc(r.state), reward: r.reward, done: r.done };
        },
      };
      const p = new Ppo(ve, env.numStates, PPO_DEFAULTS, new Rng(4));
      for (let i = 0; i < 5; i++) p.update();
      return p.episodeReturns.slice();
    };
    expect(run()).toEqual(run());
  });

  it("learns to reach the goal on the classic gridworld", () => {
    const env = new Gridworld(CLASSIC);
    const enc = (s: number) => {
      const v = new Float32Array(env.numStates);
      v[s] = 1;
      return v;
    };
    const ve: VecEnv = {
      numActions: env.numActions,
      reset: () => enc(env.reset()),
      step: (a) => {
        const r = env.step(a);
        return { obs: enc(r.state), reward: r.reward, done: r.done };
      },
    };
    const ppo = new Ppo(
      ve,
      env.numStates,
      { ...PPO_DEFAULTS, maxEpisodeSteps: 60 },
      new Rng(3),
    );
    for (let i = 0; i < 60; i++) ppo.update();
    let s = env.reset();
    let last = { reward: 0, done: false };
    for (let i = 0; i < 20 && !last.done; i++) {
      const r = env.step(ppo.greedy(enc(s)));
      s = r.state;
      last = r;
    }
    expect(last.done).toBe(true);
    expect(last.reward).toBe(1);
  });

  it("learns Snake above a random baseline", () => {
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
    const ppo = new Ppo(
      snakeEnv(1),
      11,
      { ...PPO_DEFAULTS, gamma: 0.9, maxEpisodeSteps: 300 },
      new Rng(2),
    );
    for (let i = 0; i < 150; i++) ppo.update();
    const learned = evalReturn((o) => ppo.greedy(o), 123);
    console.log("snake random", random.toFixed(2), "ppo", learned.toFixed(2));
    expect(learned).toBeGreaterThan(random + 0.5);
  });
});
