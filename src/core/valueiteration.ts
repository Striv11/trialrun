import type { Gridworld } from "./gridworld";

/** Exact optimal state values via value iteration; the ground truth agents are tested against. */
export function valueIteration(env: Gridworld, gamma: number, tol = 1e-10): Float64Array {
  const v = new Float64Array(env.numStates);
  for (let iter = 0; iter < 10_000; iter++) {
    let delta = 0;
    for (let s = 0; s < env.numStates; s++) {
      const k = env.cell(s);
      if (k === "#" || k === "G" || k === "X") continue;
      let best = -Infinity;
      for (let a = 0; a < env.numActions; a++) {
        const t = env.transition(s, a);
        best = Math.max(best, t.reward + (t.done ? 0 : gamma * v[t.state]!));
      }
      delta = Math.max(delta, Math.abs(best - v[s]!));
      v[s] = best;
    }
    if (delta < tol) break;
  }
  return v;
}
