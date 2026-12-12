# trialrun

> Watch reinforcement-learning agents learn in your browser: Q-learning, DQN and PPO, written from scratch with no ML libraries.

![CI](https://github.com/Striv11/trialrun/actions/workflows/ci.yml/badge.svg)

Live demo: https://striv11.github.io/trialrun/ (planned; deploys via GitHub Pages once the UI lands on day 3)

## Problem

RL is hard to build intuition for from equations alone. Existing playgrounds are either closed demos or heavy Python stacks. Students and curious developers want to _see_ an agent's value estimates and policy change as it trains, tweak hyperparameters, and edit the world.

## Motivation

Every algorithm is implemented from scratch in TypeScript (tabular Q-learning, SARSA, a hand-written MLP with manual backprop, DQN, PPO), tested against exact dynamic-programming solutions and finite-difference gradient checks. Training runs on-device in a Web Worker: no API keys, nothing leaves your machine.

## Architecture

```
 Env (Gridworld, Snake)  <--step/reset--  Agent (Q, SARSA, DQN, PPO)
        |                                     |
        +---------- trainer loop (Worker) ----+
                          |  snapshots: values, policy, returns
                          v
                 UI (canvas heatmap + curves)
```

Invariants: every run is seeded (`Rng`, mulberry32) so results reproduce; environments expose a pure `transition` so value iteration gives ground truth for tests.

## Setup

Requires Node 22+.

```
npm ci
bash check.sh      # format, lint, types, tests, build
npm run dev        # live UI: heatmap, policy arrows, reward curve, map editor
```

## Demo

Planned. Today the core runs under test: `npx vitest run` trains Q-learning on a 4x3 gridworld and checks it converges to the value-iteration optimum.

## Design decisions & trade-offs

- Discrete state ids keep the env interface tiny and let tabular and NN agents share it.
- Gridworld grew a cliff cell (`C`, reset-to-start penalty) and optional per-column wind so the classic SARSA-vs-Q-learning cliff and windy examples are plain maps. Snake exposes a grid observation (and compact egocentric `features()`) rather than a state id, since tabular ids do not scale to it; the DQN consumes the features. The MLP is ~100 lines of plain Float64Array code: ReLU hidden layers, manual backprop, Adam.
- Deterministic RNG over `Math.random` for reproducible tests and shareable runs.

## Roadmap

- [x] Gridworld, Q-learning, value iteration (day 1)
- [x] SARSA, Expected SARSA, Snake, cliff and windy maps (day 2)
- [~] Live UI with map editor (day 3): UI and worker landed, throughput budget enforced (~1.5M steps/s), browser check pending
- [x] MLP with manual backprop (finite-difference checked), replay buffer, DQN on gridworld and Snake (day 4)
- [x] PPO (day 5): GAE, clipped objective, Snake and gridworld tests; DQN/PPO value and policy heatmaps in the UI
- [ ] Polish, themes, share links (day 6)
- [ ] Playwright E2E, screenshots, release (day 7)

## License

MIT. See [LICENSE](LICENSE).
