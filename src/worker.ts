/// <reference lib="webworker" />
import { Session } from "./core/session";
import type { FromWorker, ToWorker } from "./protocol";

let session: Session | null = null;
let running = false;
let batch = 5;
let loopId = 0;

const post = (m: FromWorker) => postMessage(m);

function publish(episodesPerSecond = 0, stepsPerSecond = 0) {
  if (session)
    post({
      type: "snapshot",
      snapshot: session.snapshot(),
      episodesPerSecond,
      stepsPerSecond,
    });
}

/**
 * One tick per ~16ms. `batch` episodes per tick, or as many as fit in the slice when `batch` is 0 (turbo).
 * Short slices keep pause/edit messages responsive.
 */
function loop(id: number) {
  if (!running || !session || id !== loopId) return;
  const t0 = performance.now();
  let done = 0;
  const steps0 = session.steps;
  do {
    const n = batch || 50;
    session.train(n);
    done += n;
  } while (!batch && performance.now() - t0 < 12);
  const dt = Math.max(1e-3, (performance.now() - t0) / 1000);
  publish(done / dt, (session.steps - steps0) / dt);
  setTimeout(() => loop(id), 16);
}

self.onmessage = (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  try {
    switch (msg.type) {
      case "init":
        running = false;
        loopId++;
        session = new Session(msg.config);
        publish();
        break;
      case "run":
        batch = msg.episodesPerTick;
        if (!running) {
          running = true;
          loop(++loopId);
        }
        break;
      case "pause":
        running = false;
        loopId++;
        break;
      case "step":
        session?.train(1);
        publish();
        break;
      case "epsilon":
        session?.setEpsilon(msg.value);
        break;
    }
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};
