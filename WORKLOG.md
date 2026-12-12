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

## 2026-12-10 (day 4 calendar, day 3 carry-over)

- Closed the throughput half of day 3: `TdAgent` now counts env steps, the worker reports steps/s (UI shows it), and a test enforces >100k steps/s.
- Removed per-step array allocation in `TdAgent` (`row()` with `Array.from`/`flatMap`); same RNG draw sequence so seeded results are unchanged. Measured ~1.5M steps/s, about 15x the budget.
- Learned: the earlier "lost" benchmark output was vitest swallowing stdout; the test with `console.log` plus an assertion is more reliable than an ad-hoc script.
- Not done: 60fps / real-browser check of the UI still needs a browser; day 3 stays unticked until Playwright (day 7) or a manual check.
- Next: day 4, MLP with manual backprop and finite-difference gradient checks, replay buffer, DQN.

## 2026-12-11 (day 4)

- Added `Mlp` (ReLU hidden layers, linear output, manual backprop, Adam with gradient clipping), `ReplayBuffer` (ring, uniform sampling) and `Dqn` (target network, Huber gradient, seeded) over a small `VecEnv` interface.
- `Snake.features()`: 11 egocentric features (danger ahead/left/right, heading, food direction) so a tiny MLP can learn Snake without a conv net.
- Tests: finite-difference gradient check over every parameter, XOR, replay overwrite, DQN reaching near the value-iteration optimum on the one-hot classic gridworld with a greedy rollout that hits the goal, determinism per seed, and Snake DQN (return ~12 vs ~-0.8 random on a 6x6 board).
- Learned: raw grid-code observations make Snake hard; engineered relative features make it learn in ~4s of CPU.
- Not done: DQN is not yet wired into the worker/UI (the UI is still tabular only); day 3's browser/60fps check remains open.
- Next: day 5 PPO (GAE with hand-computed tests), and expose NN agents in the UI.

## 2026-12-12 (day 5)

- Added `Ppo` (`src/core/ppo.ts`): `gae` as a pure function, softmax policy MLP plus a separate value MLP, rollout collection, advantage normalization, clipped surrogate with entropy bonus and manual gradients through the existing `Mlp`.
- Tests: GAE against hand-computed values, episode-boundary handling, lambda=1 equals discounted return, softmax stability, determinism per seed, goal reached on classic gridworld, Snake return ~13 vs ~-0.8 random.
- Learned: the clipped branch contributes exactly zero gradient, so the logit gradient is just `-A*r*(onehot-p)` when unclipped; separate nets avoid needing a shared-trunk backward.
- Not done: policy/value heatmaps for NN agents in the UI (worker is tabular only), so day 5 is partial; day 3 browser check still open.
- Next: wire Dqn/Ppo into the worker and render value/policy heatmaps on the gridworld.

## 2026-12-13 (day 5 close-out)

- `Session` now supports `dqn` and `ppo` alongside the TD agents, using a one-hot view of the gridworld (`oneHotEnv`). Snapshots probe the network per state for value (max Q or V) and greedy action, so the existing heatmap and arrows work unchanged; the agent dropdown offers DQN and PPO.
- PPO trains in rollouts, so `train(n)` runs updates until n more episodes finish; epsilon changes apply to DQN and are a no-op for PPO.
- Tests: both NN sessions point the goal-adjacent cell at the goal, value it above the start, show an empty snapshot before training; DQN sessions are deterministic per seed.
- Learned: keeping the snapshot shape agent-agnostic made the UI change a two-line edit.
- Not done: still no browser check of the UI (60fps, new dropdown entries); throughput of NN agents in the worker is unmeasured. Day 3 stays open.
- Next: day 6 polish: themes, keyboard shortcuts, share-by-URL, benchmark budget test.
