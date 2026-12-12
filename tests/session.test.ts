import { expect, test } from "vitest";
import { CLASSIC } from "../src/core/gridworld";
import { Session, type SessionConfig } from "../src/core/session";

const cfg: SessionConfig = {
  map: CLASSIC,
  algorithm: "q",
  cfg: { alpha: 0.5, gamma: 0.95, epsilon: 0.1 },
  seed: 3,
};

test("snapshot before training is empty", () => {
  const snap = new Session(cfg).snapshot();
  expect(snap.episodes).toBe(0);
  expect(snap.policy.every((p) => p === -1)).toBe(true);
  expect(Number.isNaN(snap.recentReturn)).toBe(true);
});

test("training produces a policy that heads for the goal and a rising curve", () => {
  const s = new Session(cfg);
  s.train(1500);
  const snap = s.snapshot();
  expect(snap.episodes).toBe(1500);
  expect(snap.curve.length).toBeLessThanOrEqual(100);
  expect(snap.curve.at(-1)!).toBeGreaterThan(snap.curve[0]!);
  // Cell next to the goal (x=2,y=0) must point right; the wall and goal have no arrow.
  expect(snap.policy[2]).toBe(1);
  expect(snap.policy[3]).toBe(-1);
  expect(snap.policy[5]).toBe(-1);
});

test("sessions are deterministic per seed", () => {
  const a = new Session(cfg);
  const b = new Session(cfg);
  a.train(200);
  b.train(200);
  expect(a.snapshot()).toEqual(b.snapshot());
});

test("setEpsilon changes exploration without resetting learning", () => {
  const s = new Session(cfg);
  s.train(100);
  s.setEpsilon(0);
  s.train(10);
  expect(s.episodes).toBe(110);
});

test("steps counts every environment step", () => {
  const s = new Session(cfg);
  expect(s.steps).toBe(0);
  s.train(10);
  expect(s.steps).toBeGreaterThanOrEqual(10);
  const before = s.steps;
  s.train(5);
  expect(s.steps).toBeGreaterThan(before);
});

test("training throughput meets the 100k steps/s budget", () => {
  const s = new Session({ ...cfg, seed: 1 });
  s.train(200); // warm up the JIT
  const steps0 = s.steps;
  const t0 = performance.now();
  s.train(3000);
  const rate = (s.steps - steps0) / ((performance.now() - t0) / 1000);
  console.log(`throughput: ${Math.round(rate)} steps/s`);
  expect(rate).toBeGreaterThan(100_000);
});

for (const algorithm of ["dqn", "ppo"] as const) {
  test(`${algorithm}: untrained snapshot is empty, training yields a goal-seeking policy`, () => {
    const s = new Session({ ...cfg, algorithm, seed: 5 });
    const empty = s.snapshot();
    expect(empty.policy.every((p) => p === -1)).toBe(true);
    s.train(algorithm === "ppo" ? 300 : 250);
    const snap = s.snapshot();
    expect(snap.episodes).toBeGreaterThanOrEqual(250);
    expect(s.steps).toBeGreaterThan(0);
    // Cell next to the goal points right; value there beats the far corner (start, x=0,y=2).
    expect(snap.policy[2]).toBe(1);
    expect(snap.values[2]!).toBeGreaterThan(snap.values[8]!);
    expect(snap.policy[3]).toBe(-1);
  });
}

test("neural sessions are deterministic per seed", () => {
  const run = () => {
    const s = new Session({ ...cfg, algorithm: "dqn", seed: 11 });
    s.train(60);
    return s.snapshot().values;
  };
  expect(run()).toEqual(run());
});
