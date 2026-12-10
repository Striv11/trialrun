import { Gridworld } from "./gridworld";
import { Rng } from "./rng";
import { TdAgent, type TdAlgorithm } from "./td";
import type { QConfig } from "./qlearning";

export interface SessionConfig {
  map: string[];
  wind?: number[];
  stepCost?: number;
  algorithm: TdAlgorithm;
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
  private agent: TdAgent;
  private returns: number[] = [];
  private maxSteps: number;

  constructor(readonly config: SessionConfig) {
    this.env = new Gridworld(config.map, config.stepCost ?? -0.04, config.wind ?? []);
    this.agent = new TdAgent(
      this.env,
      config.algorithm,
      { ...config.cfg },
      new Rng(config.seed),
    );
    this.maxSteps = config.maxSteps ?? 500;
  }

  get steps(): number {
    return this.agent.steps;
  }

  get episodes(): number {
    return this.returns.length;
  }

  setEpsilon(epsilon: number): void {
    this.agent.cfg.epsilon = epsilon;
  }

  train(episodes: number): void {
    for (let i = 0; i < episodes; i++) {
      this.returns.push(this.agent.runEpisode(this.maxSteps));
    }
  }

  snapshot(buckets = 100): Snapshot {
    const n = this.env.numActions;
    const values: number[] = [];
    const policy: number[] = [];
    for (let s = 0; s < this.env.numStates; s++) {
      const row = Array.from(this.agent.q.subarray(s * n, s * n + n));
      const best = Math.max(...row);
      values.push(best);
      const kind = this.env.cell(s);
      const untouched = row.every((v) => v === 0);
      policy.push(
        kind === "#" || kind === "G" || kind === "X" || untouched
          ? -1
          : row.indexOf(best),
      );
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
