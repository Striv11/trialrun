import { Rng } from "./rng";

/**
 * Fully connected network with ReLU hidden layers and a linear output, with hand-written
 * backprop and an Adam optimizer. Gradients accumulate across `backward` calls until `update`.
 */
export class Mlp {
  readonly sizes: number[];
  /** Weights per layer, row-major [out][in]. */
  readonly w: Float64Array[] = [];
  readonly b: Float64Array[] = [];
  readonly gw: Float64Array[] = [];
  readonly gb: Float64Array[] = [];
  private mw: Float64Array[] = [];
  private vw: Float64Array[] = [];
  private mb: Float64Array[] = [];
  private vb: Float64Array[] = [];
  private t = 0;
  /** Activations per layer from the last `forward` (acts[0] is the input). */
  private acts: Float64Array[];

  constructor(sizes: number[], rng: Rng) {
    if (sizes.length < 2 || sizes.some((n) => n < 1))
      throw new Error("need >= 2 positive layer sizes");
    this.sizes = sizes;
    this.acts = sizes.map((n) => new Float64Array(n));
    for (let l = 0; l < sizes.length - 1; l++) {
      const nin = sizes[l]!;
      const nout = sizes[l + 1]!;
      const scale = Math.sqrt(2 / nin); // He init
      const w = new Float64Array(nin * nout);
      for (let i = 0; i < w.length; i++) w[i] = gaussian(rng) * scale;
      this.w.push(w);
      this.b.push(new Float64Array(nout));
      for (const arr of [this.gw, this.mw, this.vw])
        arr.push(new Float64Array(nin * nout));
      for (const arr of [this.gb, this.mb, this.vb]) arr.push(new Float64Array(nout));
    }
  }

  /** Forward pass; returns the output layer (a view that is overwritten by the next call). */
  forward(x: ArrayLike<number>): Float64Array {
    const a0 = this.acts[0]!;
    for (let i = 0; i < a0.length; i++) a0[i] = x[i]!;
    const last = this.w.length - 1;
    for (let l = 0; l <= last; l++) {
      const nin = this.sizes[l]!;
      const nout = this.sizes[l + 1]!;
      const inp = this.acts[l]!;
      const out = this.acts[l + 1]!;
      const w = this.w[l]!;
      const b = this.b[l]!;
      for (let o = 0; o < nout; o++) {
        let s = b[o]!;
        const row = o * nin;
        for (let i = 0; i < nin; i++) s += w[row + i]! * inp[i]!;
        out[o] = l === last || s > 0 ? s : 0;
      }
    }
    return this.acts[last + 1]!;
  }

  /** Backprop `dOut` (loss gradient w.r.t. the output) for the most recent `forward`; accumulates gradients. */
  backward(dOut: ArrayLike<number>): void {
    let delta = Float64Array.from(
      { length: this.sizes[this.sizes.length - 1]! },
      (_, i) => dOut[i]!,
    );
    for (let l = this.w.length - 1; l >= 0; l--) {
      const nin = this.sizes[l]!;
      const nout = this.sizes[l + 1]!;
      const inp = this.acts[l]!;
      const w = this.w[l]!;
      const gw = this.gw[l]!;
      const gb = this.gb[l]!;
      const prev = new Float64Array(nin);
      for (let o = 0; o < nout; o++) {
        const d = delta[o]!;
        gb[o] = gb[o]! + d;
        const row = o * nin;
        for (let i = 0; i < nin; i++) {
          gw[row + i] = gw[row + i]! + d * inp[i]!;
          prev[i] = prev[i]! + d * w[row + i]!;
        }
      }
      if (l > 0) {
        const a = this.acts[l]!;
        for (let i = 0; i < nin; i++) if (a[i]! <= 0) prev[i] = 0; // ReLU derivative
      }
      delta = prev;
    }
  }

  zeroGrad(): void {
    for (const g of [...this.gw, ...this.gb]) g.fill(0);
  }

  /** One Adam step using accumulated gradients scaled by `1/batch`, then clears them. */
  update(lr: number, batch = 1, clip = 10): void {
    this.t++;
    const b1 = 0.9;
    const b2 = 0.999;
    const c1 = 1 - Math.pow(b1, this.t);
    const c2 = 1 - Math.pow(b2, this.t);
    const apply = (
      p: Float64Array,
      g: Float64Array,
      m: Float64Array,
      v: Float64Array,
    ) => {
      for (let i = 0; i < p.length; i++) {
        const gi = Math.max(-clip, Math.min(clip, g[i]! / batch));
        m[i] = b1 * m[i]! + (1 - b1) * gi;
        v[i] = b2 * v[i]! + (1 - b2) * gi * gi;
        p[i] = p[i]! - (lr * (m[i]! / c1)) / (Math.sqrt(v[i]! / c2) + 1e-8);
      }
    };
    for (let l = 0; l < this.w.length; l++) {
      apply(this.w[l]!, this.gw[l]!, this.mw[l]!, this.vw[l]!);
      apply(this.b[l]!, this.gb[l]!, this.mb[l]!, this.vb[l]!);
    }
    this.zeroGrad();
  }

  /** Copy parameters from another network of identical shape (target-network sync). */
  copyFrom(o: Mlp): void {
    for (let l = 0; l < this.w.length; l++) {
      this.w[l]!.set(o.w[l]!);
      this.b[l]!.set(o.b[l]!);
    }
  }
}

function gaussian(rng: Rng): number {
  const u = Math.max(rng.next(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng.next());
}
