/**
 * Shared types for the receptive-field calculator.
 *
 * A network is described as a flat list of spatial layers. Channel counts,
 * activations, normalization and fully-connected heads do not change the
 * spatial receptive field, so they are deliberately not modeled here
 * (see docs/RESEARCH.md for why, and for the residual-branch caveat).
 */

export type LayerType = "conv" | "pool";

export interface LayerSpec {
  /** Human-readable label, e.g. "conv3_1" or "pool2". Optional. */
  name?: string;
  type: LayerType;
  /** Kernel size k (square kernels only; the math is per-axis). */
  kernel: number;
  /** Stride s. Default 1. */
  stride?: number;
  /** Zero padding p applied on each side. Default 0. */
  padding?: number;
  /** Dilation d (atrous rate). Default 1. Pooling layers use d = 1. */
  dilation?: number;
}

export interface LayerResult {
  index: number;
  name: string;
  type: LayerType;
  kernel: number;
  stride: number;
  padding: number;
  dilation: number;
  /** Effective kernel footprint: k_eff = k + (k - 1) * (d - 1). */
  effectiveKernel: number;
  /**
   * Theoretical receptive-field size r: the side length (in input pixels)
   * of the square input region that can influence one output unit.
   */
  receptiveField: number;
  /**
   * Jump j (a.k.a. effective stride): distance in input pixels between the
   * receptive-field centers of two adjacent output units.
   */
  jump: number;
  /**
   * Start offset: input-pixel coordinate of the receptive-field *center*
   * of output unit 0, following
   *   start_out = start_in + ((k_eff - 1) / 2 - p) * j_in
   * with start = 0 for the input layer itself.
   */
  start: number;
  /** Left/top edge of output unit 0's receptive field, in input pixels. */
  rfStart: number;
  /** Right/bottom edge (inclusive) of output unit 0's receptive field. */
  rfEnd: number;
  /** Spatial output size, present only when an input size was supplied. */
  outputSize?: number;
}

export interface Analysis {
  layers: LayerResult[];
  /** Receptive field of the last layer (1 for an empty stack). */
  finalReceptiveField: number;
  /** Jump of the last layer (1 for an empty stack). */
  finalJump: number;
  /** Start offset of the last layer (0 for an empty stack). */
  finalStart: number;
  /** Final spatial size, present only when an input size was supplied. */
  finalOutputSize?: number;
}
