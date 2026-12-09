export type Tool = "wall" | "floor" | "goal" | "pit" | "cliff" | "start";

const GLYPH: Record<Tool, string> = {
  wall: "#",
  floor: ".",
  goal: "G",
  pit: "X",
  cliff: "C",
  start: "S",
};

/**
 * Returns a new map with the cell at (x, y) painted. `start` and `goal` are unique:
 * painting one moves it (the old cell becomes floor). The start/goal cell cannot be
 * overwritten by another tool, so a map always stays playable; move it instead.
 */
export function paintCell(map: string[], x: number, y: number, tool: Tool): string[] {
  const row = map[y];
  if (row === undefined || x < 0 || x >= row.length) return map;
  const current = row[x];
  if ((current === "S" || current === "G") && tool !== "start" && tool !== "goal") {
    return map;
  }
  const glyph = GLYPH[tool];
  if (current === glyph) return map;
  const unique = tool === "start" || tool === "goal";
  // Painting start over goal (or vice versa) would delete a required cell.
  if (unique && (current === "S" || current === "G")) return map;
  return map.map((r, yy) => {
    const cells = [...r].map((c, xx) => {
      if (xx === x && yy === y) return glyph;
      return unique && c === glyph ? "." : c;
    });
    return cells.join("");
  });
}

/** Resizes a map, keeping existing cells and padding with floor; S and G are preserved if they fit. */
export function resizeMap(map: string[], width: number, height: number): string[] {
  const out = Array.from({ length: height }, (_, y) =>
    Array.from({ length: width }, (_, x) => map[y]?.[x] ?? "."),
  );
  const has = (g: string) => out.some((r) => r.includes(g));
  if (!has("S")) out[0]![0] = "S";
  if (!has("G"))
    out[height - 1]![width - 1] = out[height - 1]![width - 1] === "S" ? "." : "G";
  return out.map((r) => r.join(""));
}

/** Returns an error message if the goal cannot be reached from the start through non-wall cells. */
export function validateMap(map: string[]): string | null {
  const h = map.length;
  const w = map[0]?.length ?? 0;
  const flat = map.join("");
  const start = flat.indexOf("S");
  if (start < 0) return "Map needs a start (S).";
  if (flat.indexOf("G") < 0) return "Map needs a goal (G).";
  const seen = new Set([start]);
  const queue = [start];
  while (queue.length) {
    const s = queue.pop()!;
    if (flat[s] === "G") return null;
    if (flat[s] === "X") continue;
    const x = s % w;
    const y = Math.floor(s / w);
    for (const [dx, dy] of [
      [0, 1],
      [1, 0],
      [0, -1],
      [-1, 0],
    ] as const) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
      const n = ny * w + nx;
      if (flat[n] === "#" || seen.has(n)) continue;
      seen.add(n);
      queue.push(n);
    }
  }
  return "The goal is unreachable from the start.";
}
