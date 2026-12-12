import { Gridworld } from "./gridworld";
import { Rng } from "./rng";
import { TdAgent, type TdAlgorithm } from "./td";
import { DQN_DEFAULTS, Dqn, type VecEnv } from "./dqn";
import { PPO_DEFAULTS, Ppo } from "./ppo";
import type { QConfig } from "./qlearning";

export type Algorithm = TdAlgorithm | "dqn" | "ppo";

/** One-hot view of a discrete env so the neural agents can train on gridworlds. */
export function oneHotEnv(env: Gridworld): VecEnv {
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

export interface SessionConfig {
  map: string[];
  wind?: number[];
  stepCost?: number;
  algorithm: Algorithm;
  cfg: QConfig;
  seed: number;
  maxSteps?: number;
}

export interface Snapshot {
  width: number;
  height: number;
  /** State value (max Q) per cell. */
  values: number[];
  /** Greedy action per cell, or -1 for terminal/wall/unvisited cells. */
  policy: number[];
  episodes: number;
  /** Mean return per bucket of recent episodes, oldest first. */
  curve: number[];
  /** Mean return over the most recent episodes (NaN before any training). */
  recentReturn: number;
}

/** A training run: environment + agent + return history. Runs on the main thread or in a worker. */
export class Session {
  readonly env: Gridworld;
  private agent: TdAgent | null = null;
  private dqn: Dqn | null = null;
  private ppo: Ppo | null = null;
  private localReturns: number[] = [];
  private maxSteps: number;

  constructor(readonly config: SessionConfig) {
    this.env = new Gridworld(config.map, config.stepCost ?? -0.04, config.wind ?? []);
    const rng = new Rng(config.seed);
    const { gamma, epsilon } = config.cfg;
    if (config.algorithm === "dqn") {
      this.dqn = new Dqn(
        oneHotEnv(this.env),
        this.env.numStates,
        { ...DQN_DEFAULTS, gamma, epsilon },
        rng,
      );
    } else if (config.algorithm === "ppo") {
      this.ppo = new Ppo(
        oneHotEnv(this.env),
        this.env.numStates,
        { ...PPO_DEFAULTS, gamma, maxEpisodeSteps: config.maxSteps ?? 500 },
        rng,
      );
    } else {
      this.agent = new TdAgent(this.env, config.algorithm, { ...config.cfg }, rng);
    }
    this.maxSteps = config.maxSteps ?? 500;
  }

  private get returns(): number[] {
    return this.ppo ? this.ppo.episodeReturns : this.localReturns;
  }

  get steps(): number {
    return (this.agent ?? this.dqn ?? this.ppo)!.steps;
  }

  get episodes(): number {
    return this.returns.length;
  }

  /** PPO has no epsilon (it samples from its policy), so this is a no-op there. */
  setEpsilon(epsilon: number): void {
    if (this.agent) this.agent.cfg.epsilon = epsilon;
    if (this.dqn) this.dqn.cfg.epsilon = epsilon;
  }

  /** Trains for `episodes` episodes. PPO works in rollouts, so it runs until that many have finished. */
  train(episodes: number): void {
    if (this.ppo) {
      const target = this.ppo.episodeReturns.length + episodes;
      while (this.ppo.episodeReturns.length < target) this.ppo.update();
      return;
    }
    for (let i = 0; i < episodes; i++) {
      const a = this.agent ?? this.dqn!;
      this.localReturns.push(a.runEpisode(this.maxSteps));
    }
  }

  /** Value and greedy action for state `s`; best is -1 when a tabular row is untouched. */
  private estimate(s: number): { value: number; best: number } {
    const n = this.env.numActions;
    if (this.agent) {
      const row = Array.from(this.agent.q.subarray(s * n, s * n + n));
      const value = Math.max(...row);
      return { value, best: row.every((v) => v === 0) ? -1 : row.indexOf(value) };
    }
    const obs = new Float32Array(this.env.numStates);
    obs[s] = 1;
    if (this.dqn) {
      return { value: Math.max(...this.dqn.qValues(obs)), best: this.dqn.greedy(obs) };
    }
    return { value: this.ppo!.v(obs), best: this.ppo!.greedy(obs) };
  }

  snapshot(buckets = 100): Snapshot {
    const values: number[] = [];
    const policy: number[] = [];
    const trained = this.returns.length > 0 || this.agent !== null;
    for (let s = 0; s < this.env.numStates; s++) {
      const est = this.estimate(s);
      values.push(trained ? est.value : 0);
      const kind = this.env.cell(s);
      const blocked = kind === "#" || kind === "G" || kind === "X";
      policy.push(blocked || !trained ? -1 : est.best);
    }
    const per = Math.max(1, Math.ceil(this.returns.length / buckets));
    const curve: number[] = [];
    for (let i = 0; i < this.returns.length; i += per) {
      const chunk = this.returns.slice(i, i + per);
      curve.push(chunk.reduce((a, b) => a + b, 0) / chunk.length);
    }
    const recent = this.returns.slice(-50);
    return {
      width: this.env.width,
      height: this.env.height,
      values,
      policy,
      episodes: this.returns.length,
      curve,
      recentReturn: recent.length
        ? recent.reduce((a, b) => a + b, 0) / recent.length
        : NaN,
    };
  }
}
