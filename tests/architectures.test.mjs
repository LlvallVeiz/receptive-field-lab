// Architecture-level checks. Final RF/jump values are derived by hand in
// the comments (and cross-checked against the well-known published
// figures: VGG16 RF 212, ResNet-18 RF 435, both at jump 32).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  alexNet,
  analyze,
  compareStrategies,
  resNet18,
  vgg16,
} from "../dist/index.js";

test("VGG16: RF 212, jump 32, 224 -> 7", () => {
  const arch = vgg16();
  const a = analyze(arch.layers, arch.inputSize);
  // Per block (r after pool, j): block1: convs 3,5 pool 6 j2;
  // block2: 10,14 pool 16 j4; block3: 24,32,40 pool 44 j8;
  // block4: 60,76,92 pool 100 j16; block5: 132,164,196 pool 212 j32.
  const poolRFs = a.layers
    .filter((l) => l.type === "pool")
    .map((l) => l.receptiveField);
  assert.deepEqual(poolRFs, [6, 16, 44, 100, 212]);
  assert.equal(a.finalReceptiveField, 212);
  assert.equal(a.finalJump, 32);
  assert.equal(a.finalOutputSize, 7);
});

test("AlexNet: RF 195, jump 32, 227 -> 6", () => {
  const arch = alexNet();
  const a = analyze(arch.layers, arch.inputSize);
  // conv11 s4: r11 j4; pool3 s2: 11+2*4=19 j8; conv5: 19+4*8=51;
  // pool3 s2: 51+2*8=67 j16; conv3 x3: 99, 131, 163;
  // pool3 s2: 163+2*16=195 j32.
  assert.deepEqual(
    a.layers.map((l) => l.receptiveField),
    [11, 19, 51, 67, 99, 131, 163, 195],
  );
  assert.equal(a.finalJump, 32);
  assert.deepEqual(
    a.layers.map((l) => l.outputSize),
    [56, 27, 27, 13, 13, 13, 13, 6],
  );
});

test("ResNet-18 main path: RF 435, jump 32, 224 -> 7", () => {
  const arch = resNet18();
  const a = analyze(arch.layers, arch.inputSize);
  // Stem: conv7 s2 r7 j2; pool3 s2 r=7+2*2=11 j4.
  // Stage1 (4x conv3 at j4, +8 each): 19, 27, 35, 43.
  // Stage2 (s2 then j8, +8/+16): 51, 67, 83, 99.
  // Stage3 (s2 then j16, +16/+32): 115, 147, 179, 211.
  // Stage4 (s2 then j32, +32/+64): 243, 307, 371, 435.
  assert.deepEqual(
    a.layers.map((l) => l.receptiveField),
    [7, 11, 19, 27, 35, 43, 51, 67, 83, 99, 115, 147, 179, 211, 243, 307, 371, 435],
  );
  assert.equal(a.finalJump, 32);
  assert.equal(a.finalOutputSize, 7);
  // The theoretical RF (435) is larger than the 224px input.
  assert.ok(a.finalReceptiveField > arch.inputSize);
});

test("all three architectures end at jump 32 (five halvings)", () => {
  for (const arch of [vgg16(), alexNet(), resNet18()]) {
    assert.equal(analyze(arch.layers).finalJump, 32, arch.id);
  }
});

test("compare: dilated vs strided vs pooling all reach RF 31", () => {
  const results = compareStrategies(256);
  const byId = Object.fromEntries(results.map((r) => [r.strategy.id, r.analysis]));
  for (const r of results) {
    assert.equal(r.analysis.finalReceptiveField, 31, r.strategy.id);
  }
  // Same context, very different resolution/jump:
  // dilated keeps 256x256 at jump 1; strided ends 16x16 at jump 16;
  // pooling ends 32x32 at jump 8.
  assert.equal(byId.dilated.finalJump, 1);
  assert.equal(byId.dilated.finalOutputSize, 256);
  assert.equal(byId.strided.finalJump, 16);
  assert.equal(byId.strided.finalOutputSize, 16);
  assert.equal(byId.pooling.finalJump, 8);
  assert.equal(byId.pooling.finalOutputSize, 32);
  // RF trajectories, by hand:
  // dilated k_eff 3,5,9,17 -> 3,7,15,31
  // strided conv3 s2 x4   -> 3,7,15,31 (jump 2,4,8,16)
  // pooling               -> 5,7,11,15,23,31
  assert.deepEqual(
    byId.dilated.layers.map((l) => l.receptiveField),
    [3, 7, 15, 31],
  );
  assert.deepEqual(
    byId.strided.layers.map((l) => l.receptiveField),
    [3, 7, 15, 31],
  );
  assert.deepEqual(
    byId.pooling.layers.map((l) => l.receptiveField),
    [5, 7, 11, 15, 23, 31],
  );
});
