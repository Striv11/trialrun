import type { VecEnv } from "./dqn";
import { Mlp } from "./mlp";
import { Rng } from "./rng";

/**
 * Generalized Advantage Estimation over one rollout.
 * `dones[t]` marks that step t ended an episode (no bootstrapping across it); `lastValue` is
 * V(s_T) for the state after the final step. Returns advantages and value targets (adv + value).
 */
export function gae(
  rewards: ArrayLike<number>,
  values: ArrayLike<number>,
  dones: ArrayLike<boolean>,
  lastValue: number,
  gamma: number,
  lambda: number,
): { advantages: Float64Array; returns: Float64Array } {
  const n = rewards.length;
  const advantages = new Float64Array(n);
  const returns = new Float64Array(n);
  let next = 0;
  for (let t = n - 1; t >= 0; t--) {
    const nonTerminal = dones[t] ? 0 : 1;
    const vNext = t === n - 1 ? lastValue : values[t + 1]!;
    const delta = rewards[t]! + gamma * vNext * nonTerminal - values[t]!;
    next = delta + gamma * lambda * nonTerminal * next;
    advantages[t] = next;
    returns[t] = next + values[t]!;
  }
  return { advantages, returns };
}

export function softmax(logits: ArrayLike<number>, out?: Float64Array): Float64Array {
  const n = logits.length;
  const p = out ?? new Float64Array(n);
  let max = -Infinity;
  for (let i = 0; i < n; i++) max = Math.max(max, logits[i]!);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    p[i] = Math.exp(logits[i]! - max);
    sum += p[i]!;
  }
  for (let i = 0; i < n; i++) p[i] = p[i]! / sum;
  return p;
}

export interface PpoConfig {
  gamma: number;
  lambda: number;
  clip: number;
  lr: number;
  hidden: number[];
  /** Env steps collected per update. */
  rollout: number;
  epochs: number;
  minibatch: number;
  entropyCoef: number;
  valueCoef: number;
  /** Per-episode step cap (truncation is treated as a terminal). */
  maxEpisodeSteps: number;
}

export const PPO_DEFAULTS: PpoConfig = {
  gamma: 0.95,
  lambda: 0.95,
  clip: 0.2,
  lr: 0.003,
  hidden: [32],
  rollout: 256,
  epochs: 4,
  minibatch: 64,
  entropyCoef: 0.01,
  valueCoef: 0.5,
  maxEpisodeSteps: 200,
};

/** PPO-clip with a softmax policy network and a separate value network, both plain MLPs. */
export class Ppo {
  readonly policy: Mlp;
  readonly value: Mlp;
  steps = 0;
  /** Undiscounted returns of finished episodes, in order. */
  readonly episodeReturns: number[] = [];
  private obs: Float32Array;
  private epReturn = 0;
  private epSteps = 0;

  constructor(
    private env: VecEnv,
    obsSize: number,
    readonly cfg: PpoConfig,
    private rng: Rng,
  ) {
    this.policy = new Mlp([obsSize, ...cfg.hidden, env.numActions], rng);
    this.value = new Mlp([obsSize, ...cfg.hidden, 1], rng);
    this.obs = env.reset();
  }

  probs(obs: Float32Array): Float64Array {
    return softmax(this.policy.forward(obs));
  }

  v(obs: Float32Array): number {
    return this.value.forward(obs)[0]!;
  }

  greedy(obs: Float32Array): number {
    const l = this.policy.forward(obs);
    let best = 0;
    for (let a = 1; a < l.length; a++) if (l[a]! > l[best]!) best = a;
    return best;
  }

  private sample(p: Float64Array): number {
    let u = this.rng.next();
    for (let a = 0; a < p.length; a++) {
      u -= p[a]!;
      if (u < 0) return a;
    }
    return p.length - 1;
  }

  /** Collects one rollout, then runs the clipped-objective update epochs. */
  update(): void {
    const { rollout, gamma, lambda, clip, lr, epochs, minibatch } = this.cfg;
    const S: Float32Array[] = [];
    const A: number[] = [];
    const LP: number[] = [];
    const R: number[] = [];
    const V: number[] = [];
    const D: boolean[] = [];
    for (let t = 0; t < rollout; t++) {
      const p = this.probs(this.obs);
      const a = this.sample(p);
      const val = this.v(this.obs);
      const r = this.env.step(a);
      this.steps++;
      this.epReturn += r.reward;
      this.epSteps++;
      const done = r.done || this.epSteps >= this.cfg.maxEpisodeSteps;
      S.push(this.obs);
      A.push(a);
      LP.push(Math.log(Math.max(p[a]!, 1e-12)));
      R.push(r.reward);
      V.push(val);
      D.push(done);
      if (done) {
        this.episodeReturns.push(this.epReturn);
        this.epReturn = 0;
        this.epSteps = 0;
        this.obs = this.env.reset();
      } else this.obs = r.obs;
    }
    const { advantages, returns } = gae(R, V, D, this.v(this.obs), gamma, lambda);
    // normalize advantages
    let mean = 0;
    for (const x of advantages) mean += x;
    mean /= rollout;
    let varr = 0;
    for (const x of advantages) varr += (x - mean) ** 2;
    const sd = Math.sqrt(varr / rollout) + 1e-8;
    for (let i = 0; i < rollout; i++) advantages[i] = (advantages[i]! - mean) / sd;

    const idx = Array.from({ length: rollout }, (_, i) => i);
    for (let e = 0; e < epochs; e++) {
      for (let i = rollout - 1; i > 0; i--) {
        const j = this.rng.int(i + 1);
        [idx[i], idx[j]] = [idx[j]!, idx[i]!];
      }
      for (let s = 0; s < rollout; s += minibatch) {
        const batch = idx.slice(s, s + minibatch);
        for (const k of batch)
          this.accumulate(S[k]!, A[k]!, LP[k]!, advantages[k]!, returns[k]!, clip);
        this.policy.update(lr, batch.length);
        this.value.update(lr, batch.length);
      }
    }
  }

  private accumulate(
    s: Float32Array,
    a: number,
    oldLp: number,
    adv: number,
    ret: number,
    clip: number,
  ): void {
    const p = softmax(this.policy.forward(s));
    const n = p.length;
    const ratio = Math.exp(Math.log(Math.max(p[a]!, 1e-12)) - oldLp);
    // The min(r*A, clip(r)*A) objective has zero gradient when the clipped branch is selected.
    const clipped = (adv > 0 && ratio > 1 + clip) || (adv < 0 && ratio < 1 - clip);
    let h = 0;
    for (let i = 0; i < n; i++) h -= p[i]! * Math.log(Math.max(p[i]!, 1e-12));
    const d = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const g = clipped ? 0 : -adv * ratio * ((i === a ? 1 : 0) - p[i]!);
      // loss includes -entropyCoef * H; dH/dlogit_i = -p_i (log p_i + H)
      const ent = this.cfg.entropyCoef * p[i]! * (Math.log(Math.max(p[i]!, 1e-12)) + h);
      d[i] = g + ent;
    }
    this.policy.backward(d);
    const v = this.value.forward(s)[0]!;
    this.value.backward([this.cfg.valueCoef * (v - ret)]);
  }
}
