import { expect, test } from "vitest";
import { CLASSIC } from "../src/core/gridworld";
import { paintCell, resizeMap, validateMap } from "../src/core/mapedit";

test("painting is pure and out-of-range is a no-op", () => {
  const out = paintCell(CLASSIC, 0, 0, "wall");
  expect(out[0]).toBe("#..G");
  expect(CLASSIC[0]).toBe("...G");
  expect(paintCell(CLASSIC, 9, 9, "wall")).toBe(CLASSIC);
});

test("start and goal are unique and cannot be overwritten by other tools", () => {
  expect(paintCell(CLASSIC, 0, 2, "wall")).toBe(CLASSIC);
  expect(paintCell(CLASSIC, 3, 0, "pit")).toBe(CLASSIC);
  const moved = paintCell(CLASSIC, 1, 0, "goal");
  expect(moved.join("")).toBe(".G.." + ".#.X" + "S...");
  expect(paintCell(CLASSIC, 3, 0, "start")).toBe(CLASSIC);
});

test("validateMap detects unreachable goals", () => {
  expect(validateMap(CLASSIC)).toBeNull();
  expect(validateMap(["S#G"])).toMatch(/unreachable/);
  expect(validateMap(["SXG"])).toMatch(/unreachable/);
  expect(validateMap(["S.."])).toMatch(/goal/);
});

test("resizeMap keeps content and required cells", () => {
  const big = resizeMap(CLASSIC, 5, 4);
  expect(big).toHaveLength(4);
  expect(big.every((r) => r.length === 5)).toBe(true);
  expect(big[2]![0]).toBe("S");
  const small = resizeMap(CLASSIC, 2, 2);
  const flat = small.join("");
  expect(flat).toContain("S");
  expect(flat).toContain("G");
});
