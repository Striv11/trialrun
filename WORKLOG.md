# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-07 (day 1)

- Chose an RL playground from the backlog's Cognition & AI section. Named it trialrun.
- Scaffolded Vite + TypeScript + Vitest + ESLint + Prettier; `check.sh` runs all gates plus the build; CI and Pages workflows added.
- Implemented seeded RNG, `Gridworld` (pure `transition`), tabular Q-learning, and value iteration as ground truth. Tests show Q-learning lands within 0.1 of the optimum and is deterministic per seed.
- Next: SARSA, Snake env, extra maps (day 2).
