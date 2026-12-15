/**
 * Three ways to buy the same context (receptive field 31) and what each
 * one costs in resolution:
 *
 *   dilated  - exponentially increasing dilation, stride 1 throughout
 *              (Yu & Koltun, 2016). Jump stays 1, resolution is kept,
 *              but each kernel samples its footprint sparsely.
 *   strided  - stride-2 3x3 convolutions. Jump doubles every layer and
 *              the feature map shrinks by 2x per layer.
 *   pooling  - stride-1 convolutions separated by stride-2 pools
 *              (the VGG/AlexNet pattern). Same resolution loss as
 *              striding, spread over more layers.
 *
 * All three stacks below were constructed by hand to land on exactly
 * RF = 31; the tests pin that down.
 */

import { analyze } from "./receptiveField";
import { Analysis, LayerSpec } from "./types";

export interface Strategy {
  id: string;
  title: string;
  layers: LayerSpec[];
  tradeoff: string;
}

export function dilatedStrategy(): Strategy {
  // k_eff = 3, 5, 9, 17  ->  RF = 3, 7, 15, 31 at jump 1.
  // padding = dilation keeps the spatial size unchanged.
  return {
    id: "dilated",
    title: "Dilated convs (d = 1, 2, 4, 8)",
    layers: [1, 2, 4, 8].map((d) => ({
      name: `conv3_d${d}`,
      type: "conv" as const,
      kernel: 3,
      stride: 1,
      padding: d,
      dilation: d,
    })),
    tradeoff:
      "Full resolution and jump 1, but the d=8 kernel touches only 9 of the " +
      "17x17 positions in its footprint (gridding artifacts if dilations " +
      "share a common factor).",
  };
}

export function stridedStrategy(): Strategy {
  // RF = 3, 7, 15, 31 while jump = 2, 4, 8, 16.
  return {
    id: "strided",
    title: "Strided convs (3x3, s = 2)",
    layers: [1, 2, 3, 4].map((i) => ({
      name: `conv3_s2_${i}`,
      type: "conv" as const,
      kernel: 3,
      stride: 2,
      padding: 1,
    })),
    tradeoff:
      "Dense sampling and cheap compute, but adjacent output units sit 16 " +
      "input pixels apart and the map is 16x smaller per side.",
  };
}

export function poolingStrategy(): Strategy {
  // RF: 5 -> 7 (j=2) -> 11 -> 15 (j=4) -> 23 -> 31 (j=8).
  return {
    id: "pooling",
    title: "Convs + max-pool (3x3 pool, s = 2)",
    layers: [
      { name: "conv5", type: "conv", kernel: 5, stride: 1, padding: 2 },
      { name: "pool3_1", type: "pool", kernel: 3, stride: 2, padding: 1 },
      { name: "conv3_1", type: "conv", kernel: 3, stride: 1, padding: 1 },
      { name: "pool3_2", type: "pool", kernel: 3, stride: 2, padding: 1 },
      { name: "conv3_2", type: "conv", kernel: 3, stride: 1, padding: 1 },
      { name: "pool3_3", type: "pool", kernel: 3, stride: 2, padding: 1 },
    ],
    tradeoff:
      "Translation invariance from pooling and a gentler resolution loss " +
      "than pure striding, paid for with extra layers and discarded " +
      "non-maximum activations.",
  };
}

export interface StrategyResult {
  strategy: Strategy;
  analysis: Analysis;
}

export function compareStrategies(inputSize = 256): StrategyResult[] {
  return [dilatedStrategy(), stridedStrategy(), poolingStrategy()].map(
    (strategy) => ({ strategy, analysis: analyze(strategy.layers, inputSize) }),
  );
}
