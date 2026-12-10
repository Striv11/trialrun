import { describe, expect, it } from "vitest";
import { Mlp } from "../src/core/mlp";
import { Rng } from "../src/core/rng";
import { ReplayBuffer } from "../src/core/replay";

describe("Mlp", () => {
  it("backprop matches finite differences for every parameter", () => {
    const net = new Mlp([3, 5, 4, 2], new Rng(7));
    const x = [0.3, -0.8, 0.5];
    const target = [0.4, -0.2];
    const loss = () => {
      const o = net.forward(x);
      return 0.5 * ((o[0]! - target[0]!) ** 2 + (o[1]! - target[1]!) ** 2);
    };
    const o = net.forward(x);
    net.zeroGrad();
    net.backward([o[0]! - target[0]!, o[1]! - target[1]!]);
    const eps = 1e-6;
    let checked = 0;
    for (const [params, grads] of [
      [net.w, net.gw],
      [net.b, net.gb],
    ] as const) {
      for (let l = 0; l < params.length; l++) {
        for (let i = 0; i < params[l]!.length; i++) {
          const orig = params[l]![i]!;
          params[l]![i] = orig + eps;
          const up = loss();
          params[l]![i] = orig - eps;
          const down = loss();
          params[l]![i] = orig;
          const numeric = (up - down) / (2 * eps);
          expect(Math.abs(numeric - grads[l]![i]!)).toBeLessThan(1e-5);
          checked++;
        }
      }
    }
    expect(checked).toBe(3 * 5 + 5 * 4 + 4 * 2 + 5 + 4 + 2);
  });

  it("learns XOR", () => {
    const rng = new Rng(3);
    const net = new Mlp([2, 8, 1], rng);
    const data = [
      [0, 0, 0],
      [0, 1, 1],
      [1, 0, 1],
      [1, 1, 0],
    ];
    for (let e = 0; e < 1500; e++) {
      for (const [a, b, y] of data) {
        const o = net.forward([a!, b!]);
        net.backward([o[0]! - y!]);
      }
      net.update(0.02, 4);
    }
    for (const [a, b, y] of data)
      expect(Math.abs(net.forward([a!, b!])[0]! - y!)).toBeLessThan(0.15);
  });

  it("copyFrom syncs parameters", () => {
    const a = new Mlp([2, 3, 1], new Rng(1));
    const b = new Mlp([2, 3, 1], new Rng(2));
    b.copyFrom(a);
    expect(b.forward([1, 2])[0]).toBe(a.forward([1, 2])[0]);
  });
});

describe("ReplayBuffer", () => {
  const t = (r: number) => ({
    s: new Float32Array(1),
    a: 0,
    r,
    s2: new Float32Array(1),
    done: false,
  });
  it("overwrites oldest when full", () => {
    const buf = new ReplayBuffer(3);
    for (let i = 0; i < 5; i++) buf.push(t(i));
    expect(buf.size).toBe(3);
    const seen = new Set(buf.sample(100, new Rng(1)).map((x) => x.r));
    expect([...seen].sort()).toEqual([2, 3, 4]);
  });
});
