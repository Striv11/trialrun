# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-07 (day 1)

- Chose an RL playground from the backlog's Cognition & AI section. Named it trialrun.
- Scaffolded Vite + TypeScript + Vitest + ESLint + Prettier; `check.sh` runs all gates plus the build; CI and Pages workflows added.
- Implemented seeded RNG, `Gridworld` (pure `transition`), tabular Q-learning, and value iteration as ground truth. Tests show Q-learning lands within 0.1 of the optimum and is deterministic per seed.
- Next: SARSA, Snake env, extra maps (day 2).

## 2026-12-08 (day 2)

- Added a shared `Agent` interface and `TdAgent` covering Q-learning, SARSA and Expected SARSA (differ only in the bootstrap target).
- Gridworld: cliff cells (`C`) and per-column wind; added `CLIFF` and `WINDY` maps.
- Added a seeded `Snake` env (grid observation, 3 relative actions, +1 food / -1 death / small step cost, idle timeout).
- Tests: SARSA keeps further from the cliff than Q-learning, Expected SARSA reaches the goal, SARSA solves windy gridworld near optimum, Snake mechanics and determinism.
- Learned: with an unlearned start state the cliff penalty needs a large episode cap (500) or returns are dominated by timeouts.
- Next: day 3 live UI (canvas heatmap, controls, Web Worker trainer, map editor). Snake is not yet wired to a tabular agent; value iteration ignores cliff/wind semantics only in that cliff is non-terminal (it works through `transition`).

## 2026-12-09 (day 3)

- Added `Session` (env + TD agent + return history, snapshot of values/policy/binned curve), a pure map editor (`paintCell`, `resizeMap`, `validateMap` with reachability check), and a worker protocol.
- UI: canvas value heatmap with greedy-policy arrows, reward curve, run/pause/step/speed/epsilon, agent and map presets, click-and-drag map painting that restarts training, empty-state hint, error line for unsolvable maps. Training runs in a Web Worker in 16ms ticks so pause and edits stay responsive.
- Tests: 8 new (map editing invariants, reachability, session determinism, policy points at goal, curve rises).
- Learned: keeping S/G unique and non-overwritable in the editor removes a whole class of invalid-map states; validating reachability before starting avoids runs that can never learn.
- Not done: the 100k steps/s / 60fps budget is unmeasured (vitest config swallowed my ad-hoc benchmark output) and the UI was not exercised in a real browser, so day 3 stays unticked.
- Next: measure throughput (count env steps, not episodes), add a budget test, browser-check the UI, then day 4 MLP + DQN.
