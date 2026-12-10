import type { SessionConfig, Snapshot } from "./core/session";

/** Messages main thread -> worker. */
export type ToWorker =
  | { type: "init"; config: SessionConfig }
  | {
      type: "run";
      /** Episodes per 16ms tick; 0 means as many as fit (turbo). */ episodesPerTick: number;
    }
  | { type: "pause" }
  | { type: "step" }
  | { type: "epsilon"; value: number };

/** Messages worker -> main thread. */
export type FromWorker =
  | {
      type: "snapshot";
      snapshot: Snapshot;
      episodesPerSecond: number;
      stepsPerSecond: number;
    }
  | { type: "error"; message: string };
