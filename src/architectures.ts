/**
 * Famous architectures reduced to their spatial layers, with the layer
 * configurations taken from the original papers. Channel counts and
 * fully-connected heads are omitted because they do not affect the
 * receptive field. Padding choices affect only the start offset, never
 * the receptive-field size or the jump.
 */

import { LayerSpec } from "./types";

export interface Architecture {
  id: string;
  title: string;
  /** Canonical input side length used for output-size reporting. */
  inputSize: number;
  layers: LayerSpec[];
  notes: string;
}

const conv = (
  name: string,
  kernel: number,
  stride = 1,
  padding = 0,
  dilation = 1,
): LayerSpec => ({ name, type: "conv", kernel, stride, padding, dilation });

const pool = (name: string, kernel: number, stride: number, padding = 0): LayerSpec => ({
  name,
  type: "pool",
  kernel,
  stride,
  padding,
});

/**
 * VGG16 (configuration D of Simonyan & Zisserman, 2015): stacks of 3x3
 * convolutions (padding 1) separated by 2x2 max-pools with stride 2.
 * Block depths: 2, 2, 3, 3, 3.
 */
export function vgg16(): Architecture {
  const depths = [2, 2, 3, 3, 3];
  const layers: LayerSpec[] = [];
  depths.forEach((depth, block) => {
    for (let i = 0; i < depth; i++) {
      layers.push(conv(`conv${block + 1}_${i + 1}`, 3, 1, 1));
    }
    layers.push(pool(`pool${block + 1}`, 2, 2));
  });
  return {
    id: "vgg16",
    title: "VGG16 (config D, Simonyan & Zisserman 2015)",
    inputSize: 224,
    layers,
    notes:
      "Thirteen 3x3 convs and five 2x2 stride-2 pools. The fully-connected " +
      "head after pool5 sees the whole 7x7 map, so its receptive field is " +
      "the full image; the number reported here is for one pool5 unit.",
  };
}

/**
 * AlexNet (Krizhevsky, Sutskever & Hinton, 2012): 11x11 stride-4 first
 * convolution, 3x3 stride-2 overlapping pools, one 5x5 convolution and
 * three 3x3 convolutions. Padding follows the common re-implementations
 * (2, 2, 1, 1, 1); it shifts start offsets only.
 */
export function alexNet(): Architecture {
  return {
    id: "alexnet",
    title: "AlexNet (Krizhevsky et al. 2012)",
    inputSize: 227,
    layers: [
      conv("conv1", 11, 4, 2),
      pool("pool1", 3, 2),
      conv("conv2", 5, 1, 2),
      pool("pool2", 3, 2),
      conv("conv3", 3, 1, 1),
      conv("conv4", 3, 1, 1),
      conv("conv5", 3, 1, 1),
      pool("pool3", 3, 2),
    ],
    notes:
      "Big early kernels and aggressive early strides buy a large receptive " +
      "field in only eight spatial layers, at the cost of a jump of 32 " +
      "already at pool3.",
  };
}

/**
 * ResNet-18 main path (He et al., 2016): 7x7 stride-2 stem, 3x3 stride-2
 * pool, then four stages of two basic blocks (two 3x3 convs each), with
 * stride 2 on the first conv of stages 2-4.
 *
 * Only the main (residual) path is listed. A shortcut branch has a smaller
 * receptive field than the main path through its block, so the main path
 * determines the theoretical receptive field of the sum.
 */
export function resNet18(): Architecture {
  const layers: LayerSpec[] = [conv("conv1", 7, 2, 3), pool("pool1", 3, 2, 1)];
  const stageStrides = [1, 2, 2, 2];
  stageStrides.forEach((stageStride, stage) => {
    for (let block = 0; block < 2; block++) {
      for (let i = 0; i < 2; i++) {
        const stride = block === 0 && i === 0 ? stageStride : 1;
        layers.push(conv(`stage${stage + 1}_b${block + 1}_conv${i + 1}`, 3, stride, 1));
      }
    }
  });
  return {
    id: "resnet18",
    title: "ResNet-18 main path (He et al. 2016)",
    inputSize: 224,
    layers,
    notes:
      "Shortcut branches are omitted: each shortcut's receptive field is " +
      "smaller than the main path through the same block, so the main path " +
      "sets the theoretical receptive field. The final receptive field " +
      "exceeds the 224x224 input, which is why padding and border effects " +
      "matter in practice.",
  };
}

export function allArchitectures(): Architecture[] {
  return [vgg16(), alexNet(), resNet18()];
}
