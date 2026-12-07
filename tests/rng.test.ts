import { expect, test } from "vitest";
import { Rng } from "../src/core/rng";

test("same seed gives same sequence", () => {
  const a = new Rng(42);
  const b = new Rng(42);
  expect([a.next(), a.next(), a.next()]).toEqual([b.next(), b.next(), b.next()]);
});

test("values stay in [0,1) and ints in range", () => {
  const r = new Rng(1);
  for (let i = 0; i < 1000; i++) {
    const x = r.next();
    expect(x).toBeGreaterThanOrEqual(0);
    expect(x).toBeLessThan(1);
    expect(r.int(5)).toBeLessThan(5);
  }
});
