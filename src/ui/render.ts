import type { Snapshot } from "../core/session";

const ARROWS = ["↑", "→", "↓", "←"];
const COLORS: Record<string, string> = {
  "#": "#2b2f3a",
  S: "#3b82f6",
  G: "#16a34a",
  X: "#dc2626",
  C: "#f97316",
};

/** Maps a value to a colour: red (negative) through dark to green (positive). */
export function valueColor(v: number, lo: number, hi: number): string {
  const t = hi === lo ? 0.5 : (v - lo) / (hi - lo);
  const hue = Math.round(120 * Math.min(1, Math.max(0, t)));
  return `hsl(${hue} 55% 32%)`;
}

export function drawGrid(
  ctx: CanvasRenderingContext2D,
  map: string[],
  snap: Snapshot | null,
  size: number,
): void {
  const h = map.length;
  const w = map[0]!.length;
  const cell = size / Math.max(w, h);
  ctx.clearRect(0, 0, size, size);
  const visited = snap ? snap.values.filter((_, i) => snap.policy[i]! >= 0) : [];
  const lo = visited.length ? Math.min(...visited) : 0;
  const hi = visited.length ? Math.max(...visited) : 0;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `${cell * 0.5}px system-ui, sans-serif`;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const kind = map[y]![x]!;
      const s = y * w + x;
      const policy = snap?.policy[s] ?? -1;
      ctx.fillStyle =
        COLORS[kind] ??
        (snap && policy >= 0 ? valueColor(snap.values[s]!, lo, hi) : "#1c1f27");
      ctx.fillRect(x * cell, y * cell, cell - 1, cell - 1);
      ctx.fillStyle = "#e5e7eb";
      const cx = x * cell + cell / 2;
      const cy = y * cell + cell / 2;
      if (kind === "." && policy >= 0) ctx.fillText(ARROWS[policy]!, cx, cy);
      else if (kind === "S" || kind === "G" || kind === "X" || kind === "C")
        ctx.fillText(kind, cx, cy);
    }
  }
}

export function drawCurve(
  ctx: CanvasRenderingContext2D,
  curve: number[],
  width: number,
  height: number,
): void {
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "#374151";
  ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
  if (curve.length < 2) return;
  const lo = Math.min(...curve);
  const hi = Math.max(...curve);
  const span = hi - lo || 1;
  ctx.strokeStyle = "#60a5fa";
  ctx.lineWidth = 2;
  ctx.beginPath();
  curve.forEach((v, i) => {
    const x = (i / (curve.length - 1)) * (width - 8) + 4;
    const y = height - 4 - ((v - lo) / span) * (height - 8);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}
