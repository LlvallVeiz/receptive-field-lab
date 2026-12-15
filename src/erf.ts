/**
 * The *effective* receptive field (ERF), measured instead of computed.
 *
 * Theory (receptiveField.ts) says which input pixels *can* influence an
 * output unit. Luo et al. (2016) showed the influence is far from uniform:
 * the gradient of a center output unit with respect to the input is
 * concentrated near the center and falls off roughly like a Gaussian, so
 * the region that actually matters is much smaller than the theoretical
 * receptive field.
 *
 * Two measurements are provided:
 *
 *   1. `onesEffectiveKernel` - exact. A stack of linear 3x3 convolutions
 *      with all-ones weights has an effective kernel equal to the
 *      convolution of the layer kernels; its entries count the number of
 *      paths from each input pixel to the center output. Path counts are
 *      binomial-like, hence center-heavy by construction.
 *
 *   2. `measureRandomErf` - empirical. A small multi-channel CNN with
 *      seeded random weights and ReLU activations is built from scratch
 *      (forward and backward passes written by hand, no library), the
 *      gradient of the summed center output unit with respect to the
 *      input is computed, and |gradient| is averaged over many random
 *      networks/inputs, following Luo et al.'s protocol.
 */

/** Deterministic PRNG (mulberry32) so every run reproduces exactly. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard-normal sampler (Box-Muller) driven by a uniform PRNG. */
export function gaussianSampler(rng: () => number): () => number {
  let spare: number | undefined;
  return () => {
    if (spare !== undefined) {
      const value = spare;
      spare = undefined;
      return value;
    }
    let u = 0;
    while (u === 0) u = rng();
    const v = rng();
    const radius = Math.sqrt(-2 * Math.log(u));
    spare = radius * Math.sin(2 * Math.PI * v);
    return radius * Math.cos(2 * Math.PI * v);
  };
}

/**
 * Exact effective kernel of `depth` stacked linear convolutions with
 * all-ones `kernel`x`kernel` weights. Entry (i, j) is the number of paths
 * from that input offset to the center output unit. The 2D kernel is the
 * outer product of the 1D kernel with itself because the stack is
 * separable.
 */
export function onesEffectiveKernel(depth: number, kernel = 3): number[][] {
  if (!Number.isInteger(depth) || depth < 1) {
    throw new Error(`depth must be a positive integer, got ${depth}`);
  }
  if (!Number.isInteger(kernel) || kernel < 1) {
    throw new Error(`kernel must be a positive integer, got ${kernel}`);
  }
  let oneD = [1];
  for (let layer = 0; layer < depth; layer++) {
    const next = new Array<number>(oneD.length + kernel - 1).fill(0);
    for (let i = 0; i < oneD.length; i++) {
      for (let k = 0; k < kernel; k++) next[i + k] = next[i + k]! + oneD[i]!;
    }
    oneD = next;
  }
  return oneD.map((rowWeight) => oneD.map((colWeight) => rowWeight * colWeight));
}

export interface ErfSummary {
  size: number;
  totalMass: number;
  centerValue: number;
  peakValue: number;
  peakAtCenter: boolean;
  /** Fraction of total |gradient| mass in the single center pixel. */
  centerMassFraction: number;
  /**
   * Gaussian sigma fitted by second moments: for an isotropic 2D Gaussian,
   * E[r^2] = 2 sigma^2, so sigma = sqrt( sum(m * r^2) / (2 * sum(m)) ).
   */
  sigma: number;
  /** Cumulative mass fraction within Euclidean radius r, for r = 0.. */
  radial: { radius: number; fraction: number }[];
}

/** Summarize a square, odd-sized, center-aligned influence map. */
export function summarizeMap(map: number[][]): ErfSummary {
  const size = map.length;
  if (size === 0 || size % 2 === 0 || map.some((row) => row.length !== size)) {
    throw new Error("map must be square with odd side length");
  }
  const center = (size - 1) / 2;
  let total = 0;
  let weightedR2 = 0;
  let peak = -Infinity;
  let peakAtCenter = false;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const value = Math.abs(map[y]![x]!);
      const dx = x - center;
      const dy = y - center;
      total += value;
      weightedR2 += value * (dx * dx + dy * dy);
      if (value > peak) {
        peak = value;
        peakAtCenter = dx === 0 && dy === 0;
      }
    }
  }
  if (total === 0) throw new Error("map has zero total mass");
  const radial: { radius: number; fraction: number }[] = [];
  for (let radius = 0; radius <= center; radius++) {
    radial.push({ radius, fraction: massWithinRadius(map, radius) });
  }
  return {
    size,
    totalMass: total,
    centerValue: Math.abs(map[center]![center]!),
    peakValue: peak,
    peakAtCenter,
    centerMassFraction: Math.abs(map[center]![center]!) / total,
    sigma: Math.sqrt(weightedR2 / (2 * total)),
    radial,
  };
}

/** Fraction of |map| mass within Euclidean `radius` of the center. */
export function massWithinRadius(map: number[][], radius: number): number {
  const size = map.length;
  const center = (size - 1) / 2;
  let inside = 0;
  let total = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const value = Math.abs(map[y]![x]!);
      total += value;
      const dx = x - center;
      const dy = y - center;
      if (Math.sqrt(dx * dx + dy * dy) <= radius) inside += value;
    }
  }
  return total === 0 ? 0 : inside / total;
}

/**
 * Average a square map over the 8 dihedral symmetries (rotations and
 * reflections). The distribution of a random CNN's gradient map is
 * invariant under these symmetries, so this changes nothing in
 * expectation; it only reduces the variance of the finite-sample
 * estimate, which is otherwise large because |gradient| is heavy-tailed.
 */
export function symmetrizeMap(map: number[][]): number[][] {
  const size = map.length;
  const out: number[][] = Array.from({ length: size }, () =>
    new Array<number>(size).fill(0),
  );
  const transforms: ((y: number, x: number) => [number, number])[] = [
    (y, x) => [y, x],
    (y, x) => [y, size - 1 - x],
    (y, x) => [size - 1 - y, x],
    (y, x) => [size - 1 - y, size - 1 - x],
    (y, x) => [x, y],
    (y, x) => [x, size - 1 - y],
    (y, x) => [size - 1 - x, y],
    (y, x) => [size - 1 - x, size - 1 - y],
  ];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let sum = 0;
      for (const t of transforms) {
        const [ty, tx] = t(y, x);
        sum += map[ty]![tx]!;
      }
      out[y]![x] = sum / transforms.length;
    }
  }
  return out;
}

export interface RandomErfOptions {
  /** Number of 3x3 stride-1 padding-1 conv layers. Default 6 (RF 13). */
  depth?: number;
  /** Channels per layer. Default 8. */
  channels?: number;
  /** Random networks/inputs to average over. Default 128. */
  trials?: number;
  /** PRNG seed; the whole measurement is deterministic. Default 42. */
  seed?: number;
  /** Input side length (odd, comfortably larger than the RF). Default 21. */
  inputSize?: number;
}

export interface RandomErfResult {
  /** Averaged |d(center output) / d(input)| map, inputSize x inputSize. */
  map: number[][];
  summary: ErfSummary;
  depth: number;
  channels: number;
  trials: number;
  seed: number;
  inputSize: number;
  /** Theoretical receptive field of the stack: 1 + 2 * depth. */
  theoreticalReceptiveField: number;
}

/**
 * Empirical ERF of a random ReLU CNN. Each trial draws fresh He-scaled
 * weights and a fresh standard-normal input, runs the hand-written
 * forward/backward pass, and accumulates |gradient| of the summed center
 * output unit with respect to the single-channel input.
 */
export function measureRandomErf(options: RandomErfOptions = {}): RandomErfResult {
  const depth = options.depth ?? 6;
  const channels = options.channels ?? 8;
  const trials = options.trials ?? 128;
  const seed = options.seed ?? 42;
  const inputSize = options.inputSize ?? 21;
  if (!Number.isInteger(depth) || depth < 1) throw new Error("depth must be >= 1");
  if (!Number.isInteger(channels) || channels < 1) throw new Error("channels must be >= 1");
  if (!Number.isInteger(trials) || trials < 1) throw new Error("trials must be >= 1");
  if (inputSize % 2 === 0 || inputSize < 3) throw new Error("inputSize must be odd and >= 3");

  const rng = mulberry32(seed);
  const randn = gaussianSampler(rng);
  const accumulated = new Float64Array(inputSize * inputSize);

  for (let trial = 0; trial < trials; trial++) {
    const gradient = gradientOfCenterUnit(depth, channels, inputSize, randn);
    for (let i = 0; i < accumulated.length; i++) {
      accumulated[i] = accumulated[i]! + Math.abs(gradient[i]!);
    }
  }

  const rawMap: number[][] = [];
  for (let y = 0; y < inputSize; y++) {
    const row: number[] = [];
    for (let x = 0; x < inputSize; x++) {
      row.push(accumulated[y * inputSize + x]! / trials);
    }
    rawMap.push(row);
  }
  // Variance reduction only; see symmetrizeMap.
  const map = symmetrizeMap(rawMap);

  return {
    map,
    summary: summarizeMap(map),
    depth,
    channels,
    trials,
    seed,
    inputSize,
    theoreticalReceptiveField: 1 + 2 * depth,
  };
}

/**
 * One forward/backward pass. Layout is [channel][y][x] in flat arrays.
 * ReLU after every layer except the last; the scalar output whose
 * gradient is taken is the sum over channels of the center unit.
 */
function gradientOfCenterUnit(
  depth: number,
  channels: number,
  size: number,
  randn: () => number,
): Float64Array {
  const center = (size - 1) / 2;
  // Weights per layer: [outChannel][inChannel][dy][dx], He scaling.
  const weights: Float64Array[] = [];
  for (let layer = 0; layer < depth; layer++) {
    const inChannels = layer === 0 ? 1 : channels;
    const std = Math.sqrt(2 / (inChannels * 9));
    const w = new Float64Array(channels * inChannels * 9);
    for (let i = 0; i < w.length; i++) w[i] = randn() * std;
    weights.push(w);
  }

  // Forward pass, keeping pre-activations for the ReLU masks.
  let activation = new Float64Array(size * size);
  for (let i = 0; i < activation.length; i++) activation[i] = randn();
  const preActivations: Float64Array[] = [];
  let inChannels = 1;
  for (let layer = 0; layer < depth; layer++) {
    const w = weights[layer]!;
    const pre = new Float64Array(channels * size * size);
    for (let co = 0; co < channels; co++) {
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          let sum = 0;
          for (let ci = 0; ci < inChannels; ci++) {
            const wBase = (co * inChannels + ci) * 9;
            const inBase = ci * size * size;
            for (let dy = -1; dy <= 1; dy++) {
              const iy = y + dy;
              if (iy < 0 || iy >= size) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const ix = x + dx;
                if (ix < 0 || ix >= size) continue;
                sum += activation[inBase + iy * size + ix]! *
                  w[wBase + (dy + 1) * 3 + (dx + 1)]!;
              }
            }
          }
          pre[(co * size + y) * size + x] = sum;
        }
      }
    }
    preActivations.push(pre);
    if (layer < depth - 1) {
      activation = new Float64Array(pre.length);
      for (let i = 0; i < pre.length; i++) activation[i] = pre[i]! > 0 ? pre[i]! : 0;
    } else {
      activation = pre;
    }
    inChannels = channels;
  }

  // Backward pass: d(sum of center units)/d(output) is 1 at each
  // channel's center position and 0 elsewhere.
  let grad = new Float64Array(channels * size * size);
  for (let co = 0; co < channels; co++) {
    grad[(co * size + center) * size + center] = 1;
  }
  for (let layer = depth - 1; layer >= 0; layer--) {
    if (layer < depth - 1) {
      const pre = preActivations[layer]!;
      for (let i = 0; i < grad.length; i++) {
        if (pre[i]! <= 0) grad[i] = 0;
      }
    }
    const layerInChannels = layer === 0 ? 1 : channels;
    const w = weights[layer]!;
    const gradIn = new Float64Array(layerInChannels * size * size);
    for (let co = 0; co < channels; co++) {
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const g = grad[(co * size + y) * size + x]!;
          if (g === 0) continue;
          for (let ci = 0; ci < layerInChannels; ci++) {
            const wBase = (co * layerInChannels + ci) * 9;
            const inBase = ci * size * size;
            for (let dy = -1; dy <= 1; dy++) {
              const iy = y + dy;
              if (iy < 0 || iy >= size) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const ix = x + dx;
                if (ix < 0 || ix >= size) continue;
                const idx = inBase + iy * size + ix;
                gradIn[idx] = gradIn[idx]! + g * w[wBase + (dy + 1) * 3 + (dx + 1)]!;
              }
            }
          }
        }
      }
    }
    grad = gradIn;
  }
  return grad;
}
