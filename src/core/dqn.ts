import { Mlp } from "./mlp";
import { ReplayBuffer } from "./replay";
import { Rng } from "./rng";

/** Environment with a vector observation (e.g. one-hot gridworld, Snake grid features). */
export interface VecEnv {
  readonly numActions: number;
  reset(): Float32Array;
  step(a: number): { obs: Float32Array; reward: number; done: boolean };
}

export interface DqnConfig {
  gamma: number;
  lr: number;
  epsilon: number;
  hidden: number[];
  batch: number;
  buffer: number;
  warmup: number;
  /** Env steps between target-network syncs. */
  targetSync: number;
}

export const DQN_DEFAULTS: DqnConfig = {
  gamma: 0.95,
  lr: 0.005,
  epsilon: 0.1,
  hidden: [32],
  batch: 32,
  buffer: 5000,
  warmup: 200,
  targetSync: 200,
};

/** DQN: MLP Q-function, uniform replay, periodic target-network sync, Huber loss. */
export class Dqn {
  readonly net: Mlp;
  private target: Mlp;
  private buf: ReplayBuffer;
  steps = 0;

  constructor(
    private env: VecEnv,
    obsSize: number,
    readonly cfg: DqnConfig,
    private rng: Rng,
  ) {
    const sizes = [obsSize, ...cfg.hidden, env.numActions];
    this.net = new Mlp(sizes, rng);
    this.target = new Mlp(sizes, rng);
    this.target.copyFrom(this.net);
    this.buf = new ReplayBuffer(cfg.buffer);
  }

  qValues(obs: Float32Array): Float64Array {
    return Float64Array.from(this.net.forward(obs));
  }

  greedy(obs: Float32Array): number {
    const q = this.net.forward(obs);
    let best = 0;
    for (let a = 1; a < q.length; a++) if (q[a]! > q[best]!) best = a;
    return best;
  }

  act(obs: Float32Array): number {
    return this.rng.next() < this.cfg.epsilon
      ? this.rng.int(this.env.numActions)
      : this.greedy(obs);
  }

  private learn(): void {
    const { batch, gamma, lr } = this.cfg;
    for (const t of this.buf.sample(batch, this.rng)) {
      let y = t.r;
      if (!t.done) {
        const q2 = this.target.forward(t.s2);
        y += gamma * Math.max(...q2);
      }
      const q = this.net.forward(t.s);
      const d = new Float64Array(q.length);
      d[t.a] = Math.max(-1, Math.min(1, q[t.a]! - y)); // Huber gradient
      this.net.backward(d);
    }
    this.net.update(lr, batch);
  }

  /** Runs one episode with learning; returns the undiscounted return. */
  runEpisode(maxSteps = 200): number {
    let obs = this.env.reset();
    let total = 0;
    for (let i = 0; i < maxSteps; i++) {
      const a = this.act(obs);
      const r = this.env.step(a);
      this.buf.push({ s: obs, a, r: r.reward, s2: r.obs, done: r.done });
      total += r.reward;
      obs = r.obs;
      this.steps++;
      if (this.buf.size >= this.cfg.warmup) this.learn();
      if (this.steps % this.cfg.targetSync === 0) this.target.copyFrom(this.net);
      if (r.done) break;
    }
    return total;
  }
}
