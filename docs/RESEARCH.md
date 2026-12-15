# Research notes: receptive fields, theoretical and effective

This document records the sources behind `receptive-field-lab`, what was
taken from each, and where the implementation deliberately simplifies.
All formulas and architecture configurations in the code trace back to
the references at the bottom; nothing here is based on blog-post folklore.

## 1. Theoretical receptive field arithmetic

Dumoulin & Visin (2016), *A guide to convolution arithmetic for deep
learning*, systematize how kernel size, stride, padding and dilation
transform spatial dimensions. The same recurrences, run forward from the
input, give the receptive field. For each layer, with `r` = receptive
field size, `j` = jump (distance in input pixels between adjacent output
units' receptive-field centers, sometimes called the effective stride)
and `start` = input coordinate of the receptive-field center of output
unit 0:

```
k_eff     = k + (k - 1) * (d - 1)              dilated kernel footprint
r_out     = r_in + (k_eff - 1) * j_in
j_out     = j_in * s
start_out = start_in + ((k_eff - 1) / 2 - p) * j_in
```

starting from `r = 1, j = 1, start = 0` at the input. Three consequences
drive most design intuition, and each is pinned by a unit test:

- **Stride is the multiplier.** A layer's kernel adds `(k_eff - 1) * j_in`
  to the receptive field, so kernels placed *after* downsampling cover
  far more input per parameter. This is why classification networks
  downsample early and stack small kernels late.
- **Padding moves, never grows.** Padding shifts `start` (where the
  receptive field sits) but leaves `r` and `j` untouched. "Same" padding
  (`p = (k_eff - 1) / 2`) keeps `start` fixed, which is why most of the
  architectures here report `start = 0` at every layer.
- **Small kernels compose.** Two 3x3 stride-1 convolutions have the same
  receptive field as one 5x5, three the same as one 7x7 — the core
  architectural argument of VGG (Simonyan & Zisserman, 2015), which
  trades one large kernel for a stack of 3x3 kernels with extra
  nonlinearities in between and fewer parameters.

The output-size formula `floor((n + 2p - k_eff) / s) + 1` is the standard
one from the same guide.

## 2. The effective receptive field is much smaller

Luo et al. (2016), *Understanding the Effective Receptive Field in Deep
Convolutional Neural Networks* (NeurIPS 2016), measured the gradient of a
center output unit with respect to the input and found that the
influence is **not** uniform over the theoretical receptive field: it
concentrates near the center, decays roughly like a Gaussian, and the
effective region grows much more slowly than the theoretical one as
layers are added. Only a small central fraction of the theoretical
receptive field contributes most of the gradient mass.

This project reproduces that finding two ways:

1. **Exact path counting.** In a stack of linear convolutions with
   all-ones weights, the gradient of the center output with respect to
   each input pixel equals the number of paths from that pixel to the
   center. For six 3x3 layers the center pixel has 19,881 paths, a
   corner pixel has 1, and the total is 531,441 (= 9^6). The path-count
   map is the convolution of the layer kernels, hence binomial-like and
   center-heavy by construction; its second-moment sigma is exactly
   `sqrt(2 * depth / 3)` pixels (each layer adds offset variance 2/3 per
   axis), i.e. sigma grows like `sqrt(depth)` while the theoretical
   receptive field grows linearly with depth.

2. **Empirical gradient measurement.** A small multi-channel ReLU CNN
   with seeded random (He-scaled) weights is built from scratch —
   forward and backward passes written by hand — and `|d(center output) /
   d(input)|` is averaged over 128 random networks/inputs, following
   Luo et al.'s protocol. For a 6-layer 3x3 stack (theoretical RF
   13x13, half-width 6 px) the measured sigma is 2.57 px and 46.6% of
   the gradient mass lies within radius 3 — half the half-width. The
   averaged map is additionally symmetrized over the 8 dihedral
   symmetries; the distribution is invariant under those symmetries, so
   this only reduces estimator variance (|gradient| is heavy-tailed and
   128 trials alone leave visible asymmetry).

Caveat: Luo et al. measured *trained* networks on real images. A random
untrained network shows the same qualitative concentration because it is
largely a consequence of path counting, but the exact sigma of a trained
model depends on its learned weights and data. The numbers here are a
demonstration of the phenomenon, not a claim about any specific trained
network.

## 3. Architecture configurations

Layer configurations are taken from the original papers; channel counts
and fully-connected heads are omitted because they do not affect the
spatial receptive field.

- **VGG16** (Simonyan & Zisserman, 2015, configuration D): thirteen 3x3
  convolutions with padding 1 in blocks of 2, 2, 3, 3, 3, each block
  followed by 2x2 max-pooling with stride 2. Computed final receptive
  field: **212**, jump 32, 224x224 -> 7x7.
- **AlexNet** (Krizhevsky, Sutskever & Hinton, 2012): 11x11 stride-4
  convolution, 3x3 stride-2 overlapping pools, one 5x5 and three 3x3
  convolutions. Padding follows common re-implementations (2, 2, 1, 1,
  1); padding affects only the start offset, not the receptive field or
  jump. Computed final receptive field: **195**, jump 32, 227x227 ->
  6x6.
- **ResNet-18 main path** (He et al., 2016): 7x7 stride-2 stem, 3x3
  stride-2 pool, four stages of two basic blocks (two 3x3 convolutions
  each), stride 2 on the first convolution of stages 2-4. Only the main
  path is modeled: a shortcut branch's receptive field is smaller than
  the main path through the same block, so the main path determines the
  theoretical receptive field of their sum. Computed final receptive
  field: **435**, jump 32, 224x224 -> 7x7. The receptive field exceeds
  the input size, which is why border/padding effects are unavoidable in
  such networks — and why the *effective* receptive field (Section 2) is
  the more meaningful quantity.

## 4. Dilated vs strided vs pooling

Yu & Koltun (2016), *Multi-Scale Context Aggregation by Dilated
Convolutions*, introduced dilated (atrous) convolutions as a way to grow
the receptive field exponentially — dilation 1, 2, 4, 8, ... — without
losing resolution or adding parameters. The comparison in
`src/compare.ts` constructs three stacks that all reach exactly RF 31
from a 256x256 input:

| strategy | final RF | jump | output | cost |
|----------|----------|------|--------|------|
| dilated (d = 1, 2, 4, 8) | 31 | 1 | 256x256 | sparse sampling of the footprint (gridding if dilations share a common factor) |
| strided (3x3, s = 2, x4) | 31 | 16 | 16x16 | adjacent outputs 16 input px apart |
| conv + pool (3x3 pool, s = 2) | 31 | 8 | 32x32 | extra layers, non-maximum activations discarded |

The dilated stack is the only one that keeps full resolution, which is
why dilation is standard in dense-prediction tasks (segmentation, audio)
where per-pixel output matters; striding/pooling remain cheaper and are
preferred when a compact feature map is the goal.

## 5. What is simplified

- Square kernels and square inputs only; the math is per-axis, so
  rectangular kernels would be a small extension.
- Residual shortcuts, inception-style branches and attention are not
  modeled as branches; for ResNet the main path is used (justified
  above). For a branched block in general, the theoretical receptive
  field is the max over branches.
- The empirical ERF uses random untrained weights and Gaussian inputs
  (see the caveat in Section 2), a single input channel, and sums the
  center unit over output channels before taking the gradient.
- Batch normalization and activation choice do not change the
  theoretical receptive field and are not modeled there; ReLU is modeled
  in the empirical ERF because its gating shapes the gradient.

## References

- Vincent Dumoulin and Francesco Visin, "A guide to convolution
  arithmetic for deep learning", 2016.
  https://arxiv.org/abs/1603.07285
- Wenjie Luo, Yujia Li, Raquel Urtasun, and Richard Zemel,
  "Understanding the Effective Receptive Field in Deep Convolutional
  Neural Networks", NeurIPS 2016.
  https://arxiv.org/abs/1701.04128
- Karen Simonyan and Andrew Zisserman, "Very Deep Convolutional Networks
  for Large-Scale Image Recognition", ICLR 2015.
  https://arxiv.org/abs/1409.1556
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun, "Deep Residual
  Learning for Image Recognition", CVPR 2016.
  https://arxiv.org/abs/1512.03385
- Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton, "ImageNet
  Classification with Deep Convolutional Neural Networks", NeurIPS 2012
  (reprinted in Communications of the ACM, 2017).
  https://doi.org/10.1145/3065386
- Fisher Yu and Vladlen Koltun, "Multi-Scale Context Aggregation by
  Dilated Convolutions", ICLR 2016.
  https://arxiv.org/abs/1511.07122
