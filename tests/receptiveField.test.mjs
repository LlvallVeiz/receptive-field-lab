// Hand-computed checks for the theoretical receptive-field recurrences:
//   k_eff = k + (k-1)(d-1),  r += (k_eff-1) * j_in,  j *= s,
//   start += ((k_eff-1)/2 - p) * j_in        (Dumoulin & Visin, 2016)
// Every expected value below is derived in the comment next to it.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  analyze,
  effectiveKernel,
  outputSize,
  parseSpec,
} from "../dist/index.js";

const conv = (kernel, stride = 1, padding = 0, dilation = 1) => ({
  type: "conv",
  kernel,
  stride,
  padding,
  dilation,
});
const pool = (kernel, stride, padding = 0) => ({
  type: "pool",
  kernel,
  stride,
  padding,
});

test("stacked 3x3 stride-1 convs: RF grows 3, 5, 7", () => {
  // Each 3x3 layer adds (3-1)*1 = 2 to r at jump 1.
  const a = analyze([conv(3, 1, 1), conv(3, 1, 1), conv(3, 1, 1)]);
  assert.deepEqual(a.layers.map((l) => l.receptiveField), [3, 5, 7]);
  assert.deepEqual(a.layers.map((l) => l.jump), [1, 1, 1]);
  // Padding 1 exactly centers each kernel: start never moves.
  assert.deepEqual(a.layers.map((l) => l.start), [0, 0, 0]);
  assert.equal(a.finalReceptiveField, 7);
});

test("two 3x3 convs equal one 5x5 in RF (the VGG argument)", () => {
  assert.equal(analyze([conv(3, 1, 1), conv(3, 1, 1)]).finalReceptiveField, 5);
  assert.equal(analyze([conv(5, 1, 2)]).finalReceptiveField, 5);
  // Three 3x3 convs equal one 7x7.
  assert.equal(
    analyze([conv(3, 1, 1), conv(3, 1, 1), conv(3, 1, 1)]).finalReceptiveField,
    analyze([conv(7, 1, 3)]).finalReceptiveField,
  );
});

test("stride multiplies the jump, so later kernels cover more", () => {
  // conv3 s2: r=3, j=2. conv3 s2: r=3+2*2=7, j=4. conv3 s2: r=7+2*4=15, j=8.
  const a = analyze([conv(3, 2, 1), conv(3, 2, 1), conv(3, 2, 1)]);
  assert.deepEqual(a.layers.map((l) => l.receptiveField), [3, 7, 15]);
  assert.deepEqual(a.layers.map((l) => l.jump), [2, 4, 8]);
});

test("a stride-1 layer after striding still uses the incoming jump", () => {
  // conv3 s2: r=3, j=2. conv3 s1: r=3+2*2=7, j stays 2.
  const a = analyze([conv(3, 2, 1), conv(3, 1, 1)]);
  assert.equal(a.finalReceptiveField, 7);
  assert.equal(a.finalJump, 2);
});

test("pooling is a spatial layer like any other", () => {
  // conv3 p1: r=3, j=1. pool2 s2: r=3+(2-1)*1=4, j=2, start=(2-1)/2=0.5.
  // conv3 p1: r=4+2*2=8, j=2.
  const a = analyze([conv(3, 1, 1), pool(2, 2), conv(3, 1, 1)]);
  assert.deepEqual(a.layers.map((l) => l.receptiveField), [3, 4, 8]);
  assert.deepEqual(a.layers.map((l) => l.jump), [1, 2, 2]);
  assert.equal(a.layers[1].start, 0.5);
  // RF span of the pool unit: center 0.5, half-width (4-1)/2 = 1.5.
  assert.equal(a.layers[1].rfStart, -1);
  assert.equal(a.layers[1].rfEnd, 2);
});

test("dilation inflates the kernel footprint: k=3, d=2 acts like k_eff=5", () => {
  assert.equal(effectiveKernel(3, 1), 3);
  assert.equal(effectiveKernel(3, 2), 5); // 3 + 2*1
  assert.equal(effectiveKernel(3, 4), 9); // 3 + 2*3
  assert.equal(effectiveKernel(5, 2), 9); // 5 + 4*1
  const dilated = analyze([conv(3, 1, 2, 2)]);
  const dense = analyze([conv(5, 1, 2)]);
  assert.equal(dilated.finalReceptiveField, 5);
  assert.equal(dilated.finalReceptiveField, dense.finalReceptiveField);
  assert.equal(dilated.finalJump, 1);
});

test("exponential dilation: d = 1, 2, 4, 8 reaches RF 31 at jump 1", () => {
  // k_eff = 3, 5, 9, 17 -> r = 3, 3+4=7, 7+8=15, 15+16=31.
  const a = analyze([1, 2, 4, 8].map((d) => conv(3, 1, d, d)));
  assert.deepEqual(a.layers.map((l) => l.receptiveField), [3, 7, 15, 31]);
  assert.equal(a.finalJump, 1);
});

test("padding shifts the start offset but never the RF or jump", () => {
  // conv3 p0: center of output 0's RF is input pixel 1, span [0, 2].
  const noPad = analyze([conv(3, 1, 0)]);
  assert.equal(noPad.layers[0].start, 1);
  assert.equal(noPad.layers[0].rfStart, 0);
  assert.equal(noPad.layers[0].rfEnd, 2);
  // conv3 p1: RF is centered on pixel 0, span [-1, 1] (one padded pixel).
  const padded = analyze([conv(3, 1, 1)]);
  assert.equal(padded.layers[0].start, 0);
  assert.equal(padded.layers[0].rfStart, -1);
  assert.equal(padded.layers[0].rfEnd, 1);
  // Same RF and jump either way.
  assert.equal(noPad.finalReceptiveField, padded.finalReceptiveField);
  assert.equal(noPad.finalJump, padded.finalJump);
  // Two unpadded 3x3 convs: start moves by 1 each layer, span [0, 4].
  const two = analyze([conv(3, 1, 0), conv(3, 1, 0)]);
  assert.equal(two.finalStart, 2);
  assert.equal(two.layers[1].rfStart, 0);
  assert.equal(two.layers[1].rfEnd, 4);
  // Over-padding pushes the center negative: conv3 p2 -> start = 1-2 = -1.
  assert.equal(analyze([conv(3, 1, 2)]).finalStart, -1);
});

test("start offset scales with the incoming jump", () => {
  // conv3 s2 p0: start=1, j=2. conv3 s1 p0: start = 1 + 1*2 = 3, r=7,
  // span [0, 6] - output 0 sees input pixels 0..6.
  const a = analyze([conv(3, 2, 0), conv(3, 1, 0)]);
  assert.equal(a.finalStart, 3);
  assert.equal(a.layers[1].rfStart, 0);
  assert.equal(a.layers[1].rfEnd, 6);
});

test("output size formula: floor((n + 2p - k_eff) / s) + 1", () => {
  assert.equal(outputSize(224, 3, 1, 1), 224); // same padding
  assert.equal(outputSize(224, 2, 2, 0), 112); // VGG pool
  assert.equal(outputSize(227, 11, 4, 2), 56); // AlexNet conv1: (227+4-11)/4+1
  assert.equal(outputSize(56, 3, 2, 0), 27); // AlexNet pool1: (56-3)/2+1 = 27.5 -> 27
  assert.equal(outputSize(224, 7, 2, 3), 112); // ResNet stem
  assert.equal(outputSize(256, 3, 1, 8, 8), 256); // dilated, p = d
  assert.throws(() => outputSize(4, 5, 1, 0), /does not fit/);
});

test("analyze tracks output sizes through a stack", () => {
  const a = analyze([conv(11, 4, 2), pool(3, 2), conv(5, 1, 2)], 227);
  assert.deepEqual(a.layers.map((l) => l.outputSize), [56, 27, 27]);
  assert.equal(a.finalOutputSize, 27);
  // RF by hand: 11; pool: 11+2*4=19 (j=8); conv5: 19+4*8=51.
  assert.deepEqual(a.layers.map((l) => l.receptiveField), [11, 19, 51]);
});

test("empty stack is the identity: RF 1, jump 1, start 0", () => {
  const a = analyze([]);
  assert.equal(a.finalReceptiveField, 1);
  assert.equal(a.finalJump, 1);
  assert.equal(a.finalStart, 0);
});

test("parseSpec parses compact layer tokens", () => {
  const layers = parseSpec("conv11s4p2, pool3s2, conv3p1d2");
  assert.deepEqual(
    layers.map(({ type, kernel, stride, padding, dilation }) => [
      type, kernel, stride ?? 1, padding ?? 0, dilation ?? 1,
    ]),
    [
      ["conv", 11, 4, 2, 1],
      ["pool", 3, 2, 0, 1],
      ["conv", 3, 1, 1, 2],
    ],
  );
  assert.throws(() => parseSpec("dense128"), /cannot parse/);
  assert.throws(() => parseSpec(""), /empty/);
});

test("invalid layer parameters are rejected", () => {
  assert.throws(() => analyze([conv(0)]), /positive integer/);
  assert.throws(() => analyze([conv(3, 0)]), /positive integer/);
  assert.throws(() => analyze([conv(3, 1, -1)]), /non-negative integer/);
  assert.throws(() => analyze([conv(3, 1, 0, 0)]), /positive integer/);
  assert.throws(() => analyze([{ type: "dense", kernel: 3 }]), /"conv" or "pool"/);
});
