import { CLASSIC, CLIFF, WINDY, WINDY_WIND } from "./core/gridworld";
import { paintCell, validateMap, type Tool } from "./core/mapedit";
import type { SessionConfig, Snapshot } from "./core/session";
import type { TdAlgorithm } from "./core/td";
import type { FromWorker, ToWorker } from "./protocol";
import { drawCurve, drawGrid } from "./ui/render";

const PRESETS: Record<string, { map: string[]; wind?: number[]; stepCost: number }> = {
  classic: { map: CLASSIC, stepCost: -0.04 },
  cliff: { map: CLIFF, stepCost: -1 },
  windy: { map: WINDY, wind: WINDY_WIND, stepCost: -1 },
};
const TOOLS: Tool[] = ["wall", "floor", "start", "goal", "pit", "cliff"];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const gridCanvas = $<HTMLCanvasElement>("grid");
const curveCanvas = $<HTMLCanvasElement>("curve");
const runBtn = $<HTMLButtonElement>("run");
const errorBox = $("error");

let preset = "classic";
let map = PRESETS[preset]!.map;
let tool: Tool = "wall";
let running = false;
let snapshot: Snapshot | null = null;
let eps = 0.1;
let rate = 0;

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const send = (m: ToWorker) => worker.postMessage(m);

function config(): SessionConfig {
  const p = PRESETS[preset]!;
  return {
    map,
    wind: preset === "windy" && map === p.map ? p.wind : undefined,
    stepCost: p.stepCost,
    algorithm: $<HTMLSelectElement>("algo").value as TdAlgorithm,
    cfg: { alpha: 0.5, gamma: preset === "classic" ? 0.95 : 1, epsilon: eps },
    seed: 1,
  };
}

function speed(): number {
  return Number($<HTMLSelectElement>("speed").value);
}

function setRunning(r: boolean) {
  running = r;
  runBtn.textContent = r ? "Pause" : "Run";
  send(r ? { type: "run", episodesPerTick: speed() } : { type: "pause" });
}

/** Restarts training from scratch on the current map, refusing unsolvable maps. */
function restart() {
  const problem = validateMap(map);
  errorBox.textContent = problem ?? "";
  snapshot = null;
  if (problem) {
    setRunning(false);
    return;
  }
  send({ type: "init", config: config() });
  if (running) send({ type: "run", episodesPerTick: speed() });
}

let dirty = true;
function redraw() {
  if (dirty) {
    dirty = false;
    drawGrid(gridCanvas.getContext("2d")!, map, snapshot, gridCanvas.width);
    drawCurve(
      curveCanvas.getContext("2d")!,
      snapshot?.curve ?? [],
      curveCanvas.width,
      curveCanvas.height,
    );
    const n = snapshot?.episodes ?? 0;
    const recent = snapshot && !Number.isNaN(snapshot.recentReturn);
    $("stats").textContent =
      `Episodes: ${n}` +
      (recent ? ` · recent return: ${snapshot!.recentReturn.toFixed(2)}` : "") +
      (running ? ` · ${Math.round(rate).toLocaleString()} steps/s` : "");
    $("empty").hidden = n > 0 || running;
  }
  requestAnimationFrame(redraw);
}

worker.onmessage = (e: MessageEvent<FromWorker>) => {
  const m = e.data;
  if (m.type === "snapshot") {
    snapshot = m.snapshot;
    rate = m.stepsPerSecond;
  } else {
    errorBox.textContent = m.message;
    setRunning(false);
  }
  dirty = true;
};

const toolsRow = $("tools");
for (const t of TOOLS) {
  const b = document.createElement("button");
  b.className = "tool secondary";
  b.textContent = t;
  b.setAttribute("aria-pressed", String(t === tool));
  b.onclick = () => {
    tool = t;
    for (const o of toolsRow.children) o.setAttribute("aria-pressed", String(o === b));
  };
  toolsRow.append(b);
}

function paintAt(ev: PointerEvent) {
  const rect = gridCanvas.getBoundingClientRect();
  const cell = rect.width / Math.max(map[0]!.length, map.length);
  const x = Math.floor((ev.clientX - rect.left) / cell);
  const y = Math.floor((ev.clientY - rect.top) / cell);
  const next = paintCell(map, x, y, tool);
  if (next !== map) {
    map = next;
    restart();
    dirty = true;
  }
}
let painting = false;
gridCanvas.addEventListener("pointerdown", (ev) => {
  painting = true;
  paintAt(ev);
});
gridCanvas.addEventListener("pointermove", (ev) => painting && paintAt(ev));
addEventListener("pointerup", () => (painting = false));

runBtn.onclick = () => setRunning(!running);
$("step").onclick = () => {
  setRunning(false);
  send({ type: "step" });
};
$("reset").onclick = restart;
$("algo").onchange = restart;
$("speed").onchange = () => running && setRunning(true);
$<HTMLInputElement>("eps").oninput = (ev) => {
  eps = Number((ev.target as HTMLInputElement).value);
  send({ type: "epsilon", value: eps });
};
$<HTMLSelectElement>("preset").onchange = (ev) => {
  preset = (ev.target as HTMLSelectElement).value;
  map = PRESETS[preset]!.map;
  restart();
};

restart();
redraw();
