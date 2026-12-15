// Effective-receptive-field checks: exact path counts for all-ones
// stacks (hand-derived), and the seeded empirical measurement on a
// random ReLU CNN (deterministic given the seed; assertions are on
// qualitative facts - center concentration - not on exact floats,
// except reproducibility).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  massWithinRadius,
  measureRandomErf,
  onesEffectiveKernel,
  summarizeMap,
  symmetrizeMap,
} from "../dist/index.js";

test("ones stack, depth 1: the kernel itself", () => {
  assert.deepEqual(onesEffectiveKernel(1), [
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
  ]);
});

test("ones stack, depth 3: trinomial path counts", () => {
  // 1D coefficients of (1 + x + x^2)^3 are [1, 3, 6, 7, 6, 3, 1]
  // (sum 27 = 3^3); the 2D kernel is their outer product, so the
  // center is 7*7 = 49, corners are 1, and the total is 27^2 = 729.
  const map = onesEffectiveKernel(3);
  assert.equal(map.length, 7);
  assert.equal(map[3][3], 49);
  assert.equal(map[0][0], 1);
  assert.equal(map[3][0], 7);
  assert.equal(map[0][3], 7);
  const s = summarizeMap(map);
  assert.equal(s.totalMass, 729);
  assert.equal(s.peakAtCenter, true);
  assert.ok(Math.abs(s.centerMassFraction - 49 / 729) < 1e-12);
});

test("ones stack, depth 6: center dominates the corner by 19881:1", () => {
  // 1D center coefficient of (1 + x + x^2)^6 is 141, so the 2D center
  // is 141^2 = 19881; total paths 9^6 = 531441.
  const map = onesEffectiveKernel(6);
  assert.equal(map.length, 13); // theoretical RF 13
  const s = summarizeMap(map);
  assert.equal(s.centerValue, 19881);
  assert.equal(s.totalMass, 531441);
  assert.equal(map[0][0], 1);
  // Sigma by hand: each layer adds offset variance 2/3 per axis
  // (uniform on {-1,0,1}), so per-axis variance is 6 * 2/3 = 4 and
  // the 2D second-moment sigma is sqrt(4) = 2.
  assert.ok(Math.abs(s.sigma - 2) < 1e-9);
  // Most mass sits well inside the theoretical RF (half-width 6):
  // radius 3 is half the half-width and already holds over 60%.
  assert.ok(massWithinRadius(map, 3) > 0.6);
  assert.ok(massWithinRadius(map, 2) > massWithinRadius(map, 1));
});

test("ERF sigma grows like sqrt(depth), RF grows linearly", () => {
  // sigma(depth) = sqrt(2*depth/3) for ones stacks.
  for (const depth of [2, 4, 8]) {
    const s = summarizeMap(onesEffectiveKernel(depth));
    assert.ok(Math.abs(s.sigma - Math.sqrt((2 * depth) / 3)) < 1e-9);
  }
});

test("symmetrizeMap averages over dihedral symmetries", () => {
  const map = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
  ];
  const s = symmetrizeMap(map);
  // Corners average (1+3+7+9)/4 = 5; edge centers (2+4+6+8)/4 = 5;
  // center is untouched.
  assert.equal(s[0][0], 5);
  assert.equal(s[0][1], 5);
  assert.equal(s[1][1], 5);
  // Total mass is preserved.
  assert.equal(summarizeMap(s).totalMass, summarizeMap(map).totalMass);
});

test("empirical ERF: gradient mass concentrates near the center", () => {
  // The CLI default configuration; deterministic given the seed.
  const result = measureRandomErf({
    depth: 6,
    channels: 8,
    trials: 128,
    seed: 42,
    inputSize: 21,
  });
  assert.equal(result.theoreticalReceptiveField, 13);
  const s = result.summary;
  assert.equal(s.peakAtCenter, true);
  // Sigma is far below the theoretical half-width of 6 px.
  assert.ok(s.sigma > 1 && s.sigma < 4, `sigma=${s.sigma}`);
  // Half the theoretical half-width (r <= 3 of 6) already holds more
  // mass than the whole outer annulus 4 < r <= 6.
  const central = massWithinRadius(result.map, 3);
  const outer = massWithinRadius(result.map, 6) - massWithinRadius(result.map, 4);
  assert.ok(central > outer, `central=${central} outer=${outer}`);
  // Per-pixel density near the center dwarfs the edge: the center
  // pixel alone holds more mass than the average pixel at r ~ 6
  // (the r <= 1 disc vs the 5 < r <= 6 ring, normalized by area).
  const discDensity = massWithinRadius(result.map, 1) / (Math.PI * 1 * 1);
  const ringMass = massWithinRadius(result.map, 6) - massWithinRadius(result.map, 5);
  const ringDensity = ringMass / (Math.PI * (36 - 25));
  assert.ok(discDensity > 3 * ringDensity, `${discDensity} vs ${ringDensity}`);
  // Radial profile is monotone and reaches ~all mass by r = 6
  // (gradient support is exactly the 13x13 theoretical RF).
  for (let i = 1; i < s.radial.length; i++) {
    assert.ok(s.radial[i].fraction >= s.radial[i - 1].fraction);
  }
  assert.ok(Math.abs(massWithinRadius(result.map, 9) - 1) < 1e-9);
});

test("empirical ERF is deterministic for a fixed seed", () => {
  const opts = { depth: 4, channels: 4, trials: 8, seed: 7, inputSize: 15 };
  const a = measureRandomErf(opts);
  const b = measureRandomErf(opts);
  assert.deepEqual(a.map, b.map);
  const c = measureRandomErf({ ...opts, seed: 8 });
  assert.notDeepEqual(a.map, c.map);
});

test("invalid ERF inputs are rejected", () => {
  assert.throws(() => onesEffectiveKernel(0), /depth/);
  assert.throws(() => summarizeMap([[1, 2], [3, 4]]), /odd/);
  assert.throws(() => measureRandomErf({ inputSize: 20 }), /odd/);
});
