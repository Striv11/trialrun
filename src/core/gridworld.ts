import type { Env, Step } from "./env";

export const CLIFF_REWARD = -100;
export const ACTIONS = ["up", "right", "down", "left"] as const;
const DELTAS: [number, number][] = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

/**
 * Grid map legend: `#` wall, `S` start, `G` goal (+1), `X` pit (-1), `.` floor.
 * `C` is a cliff: stepping on it costs `CLIFF_REWARD` and sends you back to the start (not terminal).
 * Every move costs `stepCost`. Moving into a wall or the edge leaves you in place.
 * Optional `wind[x]` pushes the agent up by that many cells after each move made from column x.
 */
export class Gridworld implements Env {
  readonly width: number;
  readonly height: number;
  readonly numStates: number;
  readonly numActions = 4;
  private cells: string[][];
  private pos: number;
  private start: number;

  constructor(
    map: string[],
    private stepCost = -0.04,
    private wind: number[] = [],
  ) {
    if (wind.length && map[0] && wind.length !== map[0].length) {
      throw new Error("wind needs one entry per column");
    }
    this.height = map.length;
    this.width = map[0]?.length ?? 0;
    if (!this.height || map.some((r) => r.length !== this.width)) {
      throw new Error("map must be a non-empty rectangle");
    }
    this.cells = map.map((r) => [...r]);
    this.numStates = this.width * this.height;
    const s = this.find("S");
    if (s < 0) throw new Error("map needs an S cell");
    if (this.find("G") < 0) throw new Error("map needs a G cell");
    this.start = this.pos = s;
  }

  private find(c: string): number {
    const flat = this.cells.flat();
    return flat.indexOf(c);
  }

  cell(state: number): string {
    return this.cells[Math.floor(state / this.width)]![state % this.width]!;
  }

  reset(): number {
    this.pos = this.start;
    return this.pos;
  }

  /** Pure transition function, used by both `step` and dynamic programming. */
  transition(state: number, action: number): Step {
    const kind = this.cell(state);
    if (kind === "G" || kind === "X") return { state, reward: 0, done: true };
    const [dx, dy] = DELTAS[action]!;
    const col = state % this.width;
    const x = col + dx;
    const y = Math.max(0, Math.floor(state / this.width) + dy - (this.wind[col] ?? 0));
    let next = state;
    if (
      x >= 0 &&
      y >= 0 &&
      x < this.width &&
      y < this.height &&
      this.cells[y]![x] !== "#"
    ) {
      next = y * this.width + x;
    }
    const k = this.cell(next);
    if (k === "C") return { state: this.start, reward: CLIFF_REWARD, done: false };
    if (k === "G") return { state: next, reward: 1, done: true };
    if (k === "X") return { state: next, reward: -1, done: true };
    return { state: next, reward: this.stepCost, done: false };
  }

  step(action: number): Step {
    const r = this.transition(this.pos, action);
    this.pos = r.state;
    return r;
  }
}

export const CLASSIC = ["...G", ".#.X", "S..."];

/** Sutton & Barto cliff walking: the shortest path hugs the cliff, the safe path detours. */
export const CLIFF = ["............", "............", "............", "SCCCCCCCCCCG"];

/** Windy gridworld (Sutton & Barto example 6.5), 10x7 with upward wind. */
export const WINDY = [
  "..........",
  "..........",
  "..........",
  "S......G..",
  "..........",
  "..........",
  "..........",
];
export const WINDY_WIND = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0];
