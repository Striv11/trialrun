# Plan

Seven-day arc. Every milestone has acceptance criteria that can be checked by a test or a command.

| Day | Milestone                     | Acceptance criteria                                                                                                                                                                                                                          | Status |
| --- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 1   | Scaffold + tabular core       | `bash check.sh` passes; seeded RNG; `Gridworld` env with walls/goal/pit; Q-learning agent converges to within 0.1 of value-iteration optimum on the classic map; runs are deterministic per seed                                             | [x]    |
| 2   | Environments and more agents  | SARSA and Expected-SARSA; a Snake env (grid obs, 3 actions); cliff-walking and windy gridworld maps; a shared `Agent` interface; tests show SARSA takes the safer path on cliff-walking                                                      | [x]    |
| 3   | Live UI v1                    | Canvas gridworld with value heatmap and policy arrows, run/pause/step/speed controls, reward curve, map editor (click to place walls/goal/pit); runs at 60fps with 100k steps/s of training in a Web Worker; empty state explains what to do | [ ]    |
| 4   | Neural nets from scratch: DQN | Tiny autograd-free MLP with manual backprop (gradient-checked vs finite differences in tests), replay buffer, target network; DQN solves the gridworld in one-hot form and learns Snake above random baseline                                | [x]    |
| 5   | PPO                           | GAE, clipped objective, softmax policy + value head; unit tests for GAE against hand-computed values; PPO beats random on Snake; policy/value heatmaps for the NN agents in the UI                                                           | [x]    |
| 6   | Product polish                | Landing section, light/dark themes, keyboard shortcuts (space, arrows, `?` help), loading/error states, mobile layout, share-by-URL (map + seed + hyperparameters), performance benchmark with budget enforced in a test                     | [ ]    |
| 7   | E2E + release                 | Playwright tests for core flows (train, edit map, switch agent, share link); screenshots in README; Pages deployment verified; v0.1.0 tag notes                                                                                              | [ ]    |

### Day 3 status

Done: canvas heatmap + policy arrows, run/pause/step/speed/epsilon controls, reward curve, map editor (wall/floor/start/goal/pit/cliff, restarts training, rejects unreachable goals), Web Worker trainer, empty-state hint. Throughput budget now measured and enforced: the worker reports env steps/s, `TdAgent` is allocation-free in the hot path, and a test requires >100k steps/s (measured ~1.5M). Still open before ticking day 3: verify 60fps and the UI in a real browser (no browser in the daily sandbox; Playwright on day 7).

## Stretch

- Side-by-side agent comparison with identical seeds.
- Export/import trained weights as JSON.

### Day 5 status

Done: `gae` (hand-computed tests), softmax policy + value MLPs, clipped objective with entropy bonus, PPO beats random on Snake and reaches the goal on the classic gridworld. Policy/value heatmaps for NN agents landed on 2026-12-13: `Session` runs DQN and PPO on a one-hot gridworld and the UI agent selector offers them.
