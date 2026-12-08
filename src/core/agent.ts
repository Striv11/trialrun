/** Common surface for agents so the trainer and UI can drive any algorithm. */
export interface Agent {
  /** Exploratory action for state `s`. */
  act(s: number): number;
  /** Greedy action for state `s`. */
  greedy(s: number): number;
  /** State value estimate (max over actions for tabular agents). */
  value(s: number): number;
  /** Runs one training episode and returns its undiscounted return. */
  runEpisode(maxSteps?: number): number;
}
