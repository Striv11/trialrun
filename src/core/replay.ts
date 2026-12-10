import { Rng } from "./rng";

export interface Transition {
  s: Float32Array;
  a: number;
  r: number;
  s2: Float32Array;
  done: boolean;
}

/** Fixed-capacity ring buffer with uniform sampling. */
export class ReplayBuffer {
  private items: Transition[] = [];
  private next = 0;
  constructor(readonly capacity: number) {
    if (capacity < 1) throw new Error("capacity must be positive");
  }
  get size(): number {
    return this.items.length;
  }
  push(t: Transition): void {
    if (this.items.length < this.capacity) this.items.push(t);
    else this.items[this.next] = t;
    this.next = (this.next + 1) % this.capacity;
  }
  sample(n: number, rng: Rng): Transition[] {
    const out: Transition[] = [];
    for (let i = 0; i < n; i++) out.push(this.items[rng.int(this.items.length)]!);
    return out;
  }
}
