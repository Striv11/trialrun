import type { Agent } from "./agent";
import type { Env } from "./env";
import { Rng } from "./rng";

export interface QConfig {
  alpha: number;
  gamma: number;
  epsilon: number;
}

/** Tabular Q-learning with epsilon-greedy exploration. */
export class QAgent implements Agent {
  readonly q: Float64Array;
  constructor(
    private env: Env,
    readonly cfg: QConfig,
    private rng: Rng,
  ) {
    this.q = new Float64Array(env.numStates * env.numActions);
  }

  value(s: number): number {
    return Math.max(...this.qRow(s));
  }

  qRow(s: number): number[] {
    const n = this.env.numActions;
    return Array.from(this.q.subarray(s * n, s * n + n));
  }

  /** Greedy action; ties are broken at random so untrained agents wander. */
  greedy(s: number): number {
    const row = this.qRow(s);
    const best = Math.max(...row);
    const ties = row.flatMap((v, i) => (v === best ? [i] : []));
    return ties[this.rng.int(ties.length)]!;
  }

  act(s: number): number {
    return this.rng.next() < this.cfg.epsilon
      ? this.rng.int(this.env.numActions)
      : this.greedy(s);
  }

  /** Runs one episode, learning online. Returns the undiscounted return. */
  runEpisode(maxSteps = 200): number {
    let s = this.env.reset();
    let total = 0;
    for (let t = 0; t < maxSteps; t++) {
      const a = this.act(s);
      const r = this.env.step(a);
      const target = r.reward + (r.done ? 0 : this.cfg.gamma * this.value(r.state));
      const i = s * this.env.numActions + a;
      this.q[i] = this.q[i]! + this.cfg.alpha * (target - this.q[i]!);
      total += r.reward;
      s = r.state;
      if (r.done) break;
    }
    return total;
  }
}
