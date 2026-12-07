export interface Step {
  state: number;
  reward: number;
  done: boolean;
}

/** Discrete environment: states and actions are integer ids. */
export interface Env {
  readonly numStates: number;
  readonly numActions: number;
  reset(): number;
  step(action: number): Step;
}
