import type { Env, Step } from "./env";

export const ACTIONS = ["up", "right", "down", "left"] as const;
const DELTAS: [number, number][] = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

/**
 * Grid map legend: `#` wall, `S` start, `G` goal (+1), `X` pit (-1), `.` floor.
 * Every move costs `stepCost`. Moving into a wall or the edge leaves you in place.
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
  ) {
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
    const x = (state % this.width) + dx;
    const y = Math.floor(state / this.width) + dy;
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
