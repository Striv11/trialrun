import type { Agent } from "./agent";
import type { Env } from "./env";
import { Rng } from "./rng";
import type { QConfig } from "./qlearning";

export type TdAlgorithm = "q" | "sarsa" | "expected-sarsa";

/**
 * Tabular temporal-difference agent. The algorithms differ only in the bootstrap target:
 * Q-learning (off-policy) uses max Q(s'), SARSA uses Q(s', a') for the action actually taken next,
 * Expected SARSA uses the expectation of Q(s', .) under the epsilon-greedy policy.
 */
export class TdAgent implements Agent {
  readonly q: Float64Array;
  constructor(
    private env: Env,
    readonly algorithm: TdAlgorithm,
    readonly cfg: QConfig,
    private rng: Rng,
  ) {
    this.q = new Float64Array(env.numStates * env.numActions);
  }

  private row(s: number): number[] {
    const n = this.env.numActions;
    return Array.from(this.q.subarray(s * n, s * n + n));
  }

  value(s: number): number {
    return Math.max(...this.row(s));
  }

  greedy(s: number): number {
    const row = this.row(s);
    const best = Math.max(...row);
    const ties = row.flatMap((v, i) => (v === best ? [i] : []));
    return ties[this.rng.int(ties.length)]!;
  }

  act(s: number): number {
    return this.rng.next() < this.cfg.epsilon
      ? this.rng.int(this.env.numActions)
      : this.greedy(s);
  }

  /** Expected Q(s', .) under the epsilon-greedy policy (ties share the greedy mass). */
  private expectedValue(s: number): number {
    const row = this.row(s);
    const best = Math.max(...row);
    const nBest = row.filter((v) => v === best).length;
    const eps = this.cfg.epsilon;
    const n = row.length;
    return row.reduce(
      (sum, v) => sum + v * (eps / n + (v === best ? (1 - eps) / nBest : 0)),
      0,
    );
  }

  runEpisode(maxSteps = 200): number {
    const n = this.env.numActions;
    let s = this.env.reset();
    let a = this.act(s);
    let total = 0;
    for (let t = 0; t < maxSteps; t++) {
      const r = this.env.step(a);
      const next = r.done ? -1 : this.act(r.state);
      let boot = 0;
      if (!r.done) {
        boot =
          this.algorithm === "q"
            ? this.value(r.state)
            : this.algorithm === "sarsa"
              ? this.q[r.state * n + next]!
              : this.expectedValue(r.state);
      }
      const i = s * n + a;
      this.q[i] =
        this.q[i]! + this.cfg.alpha * (r.reward + this.cfg.gamma * boot - this.q[i]!);
      total += r.reward;
      if (r.done) break;
      s = r.state;
      a = next;
    }
    return total;
  }
}
