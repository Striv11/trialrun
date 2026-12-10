import { Rng } from "./rng";

/** Cell codes in the grid observation. */
export const EMPTY = 0;
export const BODY = 1;
export const HEAD = 2;
export const FOOD = 3;

/** Relative actions: 0 = straight, 1 = turn left, 2 = turn right. */
export const SNAKE_ACTIONS = 3;
const DIRS: [number, number][] = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

export interface SnakeStep {
  reward: number;
  done: boolean;
}

/** Snake on a `size` x `size` board. Reward: +1 food, -1 death, -0.01 per step. Seeded food placement. */
export class Snake {
  readonly numActions = SNAKE_ACTIONS;
  private body: [number, number][] = [];
  private dir = 1;
  private food: [number, number] = [0, 0];
  private rng: Rng;
  private steps = 0;
  score = 0;

  constructor(
    readonly size = 8,
    seed = 1,
    private maxIdle = size * size * 2,
  ) {
    if (size < 4) throw new Error("board must be at least 4x4");
    this.rng = new Rng(seed);
    this.reset();
  }

  reset(): Float32Array {
    const mid = Math.floor(this.size / 2);
    this.body = [
      [mid, mid],
      [mid - 1, mid],
    ];
    this.dir = 1;
    this.score = 0;
    this.steps = 0;
    this.placeFood();
    return this.observe();
  }

  private placeFood(): void {
    const free: [number, number][] = [];
    for (let y = 0; y < this.size; y++)
      for (let x = 0; x < this.size; x++)
        if (!this.body.some(([bx, by]) => bx === x && by === y)) free.push([x, y]);
    this.food = free[this.rng.int(free.length)]!;
  }

  /** Row-major grid of cell codes, length size*size. */
  observe(): Float32Array {
    const g = new Float32Array(this.size * this.size);
    const at = ([x, y]: [number, number]) => y * this.size + x;
    g[at(this.food)] = FOOD;
    for (const b of this.body) g[at(b)] = BODY;
    g[at(this.body[0]!)] = HEAD;
    return g;
  }

  private blocked(dir: number): boolean {
    const [dx, dy] = DIRS[dir]!;
    const [hx, hy] = this.body[0]!;
    const x = hx + dx;
    const y = hy + dy;
    return (
      x < 0 ||
      y < 0 ||
      x >= this.size ||
      y >= this.size ||
      this.body.slice(0, -1).some(([bx, by]) => bx === x && by === y)
    );
  }

  /**
   * Compact egocentric features for function approximators (11 values): danger straight/left/right,
   * absolute heading one-hot (4), and whether food is up/right/down/left of the head.
   */
  features(): Float32Array {
    const f = new Float32Array(11);
    f[0] = this.blocked(this.dir) ? 1 : 0;
    f[1] = this.blocked((this.dir + 3) % 4) ? 1 : 0;
    f[2] = this.blocked((this.dir + 1) % 4) ? 1 : 0;
    f[3 + this.dir] = 1;
    const [hx, hy] = this.body[0]!;
    f[7] = this.food[1] < hy ? 1 : 0;
    f[8] = this.food[0] > hx ? 1 : 0;
    f[9] = this.food[1] > hy ? 1 : 0;
    f[10] = this.food[0] < hx ? 1 : 0;
    return f;
  }

  step(action: number): SnakeStep & { obs: Float32Array } {
    if (action < 0 || action >= SNAKE_ACTIONS) throw new Error("bad action");
    this.dir = (this.dir + (action === 1 ? 3 : action === 2 ? 1 : 0)) % 4;
    const [dx, dy] = DIRS[this.dir]!;
    const [hx, hy] = this.body[0]!;
    const head: [number, number] = [hx + dx, hy + dy];
    this.steps++;
    const eats = head[0] === this.food[0] && head[1] === this.food[1];
    // The tail moves away this step unless we eat, so it is a legal destination then.
    const solid = eats ? this.body : this.body.slice(0, -1);
    const dead =
      head[0] < 0 ||
      head[1] < 0 ||
      head[0] >= this.size ||
      head[1] >= this.size ||
      solid.some(([x, y]) => x === head[0] && y === head[1]);
    if (dead) return { reward: -1, done: true, obs: this.observe() };
    this.body.unshift(head);
    let reward = -0.01;
    let done = false;
    if (eats) {
      this.score++;
      reward = 1;
      this.steps = 0;
      if (this.body.length === this.size * this.size) done = true;
      else this.placeFood();
    } else {
      this.body.pop();
      if (this.steps >= this.maxIdle) done = true; // wandering forever counts as a timeout
    }
    return { reward, done, obs: this.observe() };
  }
}
