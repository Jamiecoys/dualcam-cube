// Reads a JSON list of algs on stdin; writes, for each, the 3x3x3 pattern data after it (from solved) to stdout.
import { cube3x3x3 } from "cubing/puzzles";

const input = await new Promise((resolve) => {
  let s = "";
  process.stdin.on("data", (d) => (s += d));
  process.stdin.on("end", () => resolve(s));
});
const kpuzzle = await cube3x3x3.kpuzzle();
const out = JSON.parse(input).map((alg) => kpuzzle.defaultPattern().applyAlg(alg).patternData);
process.stdout.write(JSON.stringify(out));
