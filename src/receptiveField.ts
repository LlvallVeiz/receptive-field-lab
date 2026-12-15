/**
 * Theoretical receptive-field arithmetic.
 *
 * For each spatial layer, with r = receptive-field size, j = jump
 * (effective stride) and start = input coordinate of the receptive-field
 * center of output unit 0, the recurrences (Dumoulin & Visin, 2016) are:
 *
 *   k_eff     = k + (k - 1) * (d - 1)          (dilated kernel footprint)
 *   r_out     = r_in + (k_eff - 1) * j_in
 *   j_out     = j_in * s
 *   start_out = start_in + ((k_eff - 1) / 2 - p) * j_in
 *
 * starting from r = 1, j = 1, start = 0 at the input. Padding moves the
 * center (start) but never changes r or j; stride multiplies j, which is
 * what makes every later layer's kernel cover more input pixels.
 */

import { Analysis, LayerResult, LayerSpec } from "./types";

function requirePositiveInt(value: number, label: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive integer, got ${value}`);
  }
}

function requireNonNegativeInt(value: number, label: string): void {
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative integer, got ${value}`);
  }
}

/** Footprint of a dilated kernel: k_eff = k + (k - 1) * (d - 1). */
export function effectiveKernel(kernel: number, dilation = 1): number {
  requirePositiveInt(kernel, "kernel");
  requirePositiveInt(dilation, "dilation");
  return kernel + (kernel - 1) * (dilation - 1);
}

/** Spatial output size: floor((n + 2p - k_eff) / s) + 1. */
export function outputSize(
  inputSize: number,
  kernel: number,
  stride = 1,
  padding = 0,
  dilation = 1,
): number {
  requirePositiveInt(inputSize, "inputSize");
  requirePositiveInt(stride, "stride");
  requireNonNegativeInt(padding, "padding");
  const kEff = effectiveKernel(kernel, dilation);
  const out = Math.floor((inputSize + 2 * padding - kEff) / stride) + 1;
  if (out < 1) {
    throw new Error(
      `kernel footprint ${kEff} does not fit input size ${inputSize} ` +
        `with padding ${padding}`,
    );
  }
  return out;
}

/**
 * Analyze a stack of conv/pool layers. When `inputSize` is given, each
 * layer also reports its spatial output size for a square input.
 */
export function analyze(layers: LayerSpec[], inputSize?: number): Analysis {
  if (inputSize !== undefined) requirePositiveInt(inputSize, "inputSize");

  let r = 1;
  let j = 1;
  let start = 0;
  let size = inputSize;

  const results: LayerResult[] = layers.map((layer, index) => {
    const stride = layer.stride ?? 1;
    const padding = layer.padding ?? 0;
    const dilation = layer.dilation ?? 1;
    requirePositiveInt(layer.kernel, `layers[${index}].kernel`);
    requirePositiveInt(stride, `layers[${index}].stride`);
    requireNonNegativeInt(padding, `layers[${index}].padding`);
    requirePositiveInt(dilation, `layers[${index}].dilation`);
    if (layer.type !== "conv" && layer.type !== "pool") {
      throw new Error(`layers[${index}].type must be "conv" or "pool"`);
    }

    const kEff = effectiveKernel(layer.kernel, dilation);
    // Order matters: r and start use the *incoming* jump, then j updates.
    r = r + (kEff - 1) * j;
    start = start + ((kEff - 1) / 2 - padding) * j;
    j = j * stride;
    if (size !== undefined) {
      size = outputSize(size, layer.kernel, stride, padding, dilation);
    }

    const result: LayerResult = {
      index,
      name: layer.name ?? `${layer.type}${index + 1}`,
      type: layer.type,
      kernel: layer.kernel,
      stride,
      padding,
      dilation,
      effectiveKernel: kEff,
      receptiveField: r,
      jump: j,
      start,
      rfStart: start - (r - 1) / 2,
      rfEnd: start + (r - 1) / 2,
    };
    if (size !== undefined) result.outputSize = size;
    return result;
  });

  const analysis: Analysis = {
    layers: results,
    finalReceptiveField: r,
    finalJump: j,
    finalStart: start,
  };
  if (size !== undefined) analysis.finalOutputSize = size;
  return analysis;
}

/**
 * Parse a compact layer spec such as
 *   "conv11s4,pool3s2,conv5p2,conv3p1d2"
 * Tokens: conv<k> or pool<k>, then any of s<stride>, p<padding>,
 * d<dilation> in any order. Defaults: s=1, p=0, d=1.
 */
export function parseSpec(spec: string): LayerSpec[] {
  const trimmed = spec.trim();
  if (trimmed === "") throw new Error("empty layer spec");
  return trimmed.split(",").map((raw, i) => {
    const token = raw.trim();
    const match = /^(conv|pool)(\d+)((?:[spd]\d+)*)$/.exec(token);
    if (!match) {
      throw new Error(
        `cannot parse layer token "${token}" ` +
          `(expected e.g. conv3, conv3s2p1, pool2s2, conv3p2d2)`,
      );
    }
    const layer: LayerSpec = {
      name: token,
      type: match[1] as "conv" | "pool",
      kernel: Number(match[2]),
    };
    const suffix = match[3] ?? "";
    for (const part of suffix.matchAll(/([spd])(\d+)/g)) {
      const value = Number(part[2]);
      if (part[1] === "s") layer.stride = value;
      else if (part[1] === "p") layer.padding = value;
      else layer.dilation = value;
    }
    void i;
    return layer;
  });
}

/** One-line-per-layer table, used by the CLI and the examples. */
export function formatAnalysis(analysis: Analysis): string {
  const hasSize = analysis.layers.some((l) => l.outputSize !== undefined);
  const header = hasSize
    ? "layer                 k  s  p  d  k_eff    RF  jump  start  RF span        out"
    : "layer                 k  s  p  d  k_eff    RF  jump  start  RF span";
  const lines = [header];
  for (const l of analysis.layers) {
    const span = `[${fmt(l.rfStart)}, ${fmt(l.rfEnd)}]`;
    let line =
      `${l.name.padEnd(20)} ${String(l.kernel).padStart(2)} ` +
      `${String(l.stride).padStart(2)} ${String(l.padding).padStart(2)} ` +
      `${String(l.dilation).padStart(2)} ${String(l.effectiveKernel).padStart(6)} ` +
      `${String(l.receptiveField).padStart(5)} ${String(l.jump).padStart(5)} ` +
      `${fmt(l.start).padStart(6)}  ${span.padEnd(14)}`;
    if (hasSize) line += ` ${String(l.outputSize ?? "-").padStart(4)}`;
    lines.push(line.trimEnd());
  }
  return lines.join("\n");
}

function fmt(x: number): string {
  return Number.isInteger(x) ? String(x) : x.toFixed(1);
}
