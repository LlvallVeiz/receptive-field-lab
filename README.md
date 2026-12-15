# receptive-field-lab

Receptive fields from first principles in TypeScript — how much of the
input one output unit of a CNN can actually see, why stride is the
multiplier that makes deep networks work, and why the region that
*actually matters* (the effective receptive field) is far smaller than
the theory suggests.

No ML library: a theoretical receptive-field / jump / start-offset
calculator for conv-pool-dilated stacks, an analysis of VGG16, AlexNet
and the ResNet-18 main path from their paper configurations, a
dilated-vs-strided-vs-pooling comparison at equal context, and an
empirical effective-receptive-field measurement using a hand-written CNN
forward/backward pass. Every headline number below is copied from a real
run of this code, and the test suite pins the arithmetic to
hand-computed values.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Theory in 60 seconds

For each spatial layer, with `r` = receptive-field size, `j` = jump
(input-pixel distance between adjacent output units' receptive-field
centers) and `start` = input coordinate of the receptive-field center
of output unit 0 (Dumoulin & Visin, 2016):

```
k_eff     = k + (k - 1) * (d - 1)              dilated kernel footprint
r_out     = r_in + (k_eff - 1) * j_in
j_out     = j_in * s
start_out = start_in + ((k_eff - 1) / 2 - p) * j_in
```

starting from `r = 1, j = 1, start = 0` at the input. Consequences:

- A kernel adds `(k_eff - 1) * j_in` to the receptive field, so kernels
  after downsampling cover far more input. **Stride is the multiplier.**
- Padding shifts `start` but never changes `r` or `j`.
- Two stacked 3x3 convs = one 5x5 in receptive field; three = one 7x7
  (the VGG argument).
- Dilation grows the footprint without stride: a 3x3 kernel with
  dilation 2 covers the same span as a dense 5x5, at jump 1.

And the catch (Luo et al., 2016): influence inside the theoretical
receptive field is not uniform. The gradient of a center output unit
concentrates near the center, roughly Gaussian, so the **effective**
receptive field is much smaller than the theoretical one. This repo
measures that directly (Section "Effective receptive field" below).

## Quick start

Requires Node >= 20. TypeScript is a devDependency; there are no
runtime dependencies.

```bash
npm install
npm test          # builds with tsc, then runs node --test (27 tests)
npm run demo      # analyze + architectures + compare + erf
npm run examples  # the scripted examples in examples/
```

CLI:

```bash
node dist/cli.js analyze "conv11s4p2,pool3s2,conv5p2" --input 227
node dist/cli.js architectures
node dist/cli.js compare --input 256
node dist/cli.js erf --depth 6 --trials 128 --seed 42
```

## Example output (real run)

`node dist/cli.js analyze "conv11s4p2,pool3s2,conv5p2" --input 227`:

```
spec: conv11s4p2,pool3s2,conv5p2
layer                 k  s  p  d  k_eff    RF  jump  start  RF span        out
conv11s4p2           11  4  2  1     11    11     4      3  [-2, 8]          56
pool3s2               3  2  0  1      3    19     8      7  [-2, 16]         27
conv5p2               5  1  2  1      5    51     8      7  [-18, 32]        27
final: RF=51 jump=8 start=7 output=27x27
```

Famous architectures (`node dist/cli.js architectures`, summary lines;
full per-layer tables are printed by the command and analyzed in
[docs/RESEARCH.md](docs/RESEARCH.md)):

```
vgg16      input 224x224 -> 7x7, RF=212, jump=32
alexnet    input 227x227 -> 6x6, RF=195, jump=32
resnet18   input 224x224 -> 7x7, RF=435, jump=32
```

ResNet-18's theoretical receptive field (435) is larger than its
224x224 input — one reason the effective receptive field matters more
than the theoretical one.

Same context, three ways (`node dist/cli.js compare`, 256x256 input,
all three stacks constructed to reach exactly RF 31):

```
dilated  RF=31 jump=1 output=256x256
strided  RF=31 jump=16 output=16x16
pooling  RF=31 jump=8 output=32x32
```

Dilation (d = 1, 2, 4, 8) is the only strategy that keeps full
resolution; its cost is sparse sampling of the kernel footprint.
Striding is dense and cheap but leaves adjacent outputs 16 input pixels
apart; pooling sits in between.

The full captured output of `examples/run-examples.mjs` is saved in
[examples/demo-output.txt](examples/demo-output.txt).

## Effective receptive field, measured

`node dist/cli.js erf` (defaults: depth 6, 128 trials, seed 42):

```
Exact path counts: 6 stacked linear 3x3 all-ones convs (theoretical RF 13x13)
  center path count 19881, corner path count 1, total paths 531441
  mass within radius 2: 38.6%, within radius 3: 67.1%, sigma (2nd-moment fit): 2.00 px

Empirical ERF: 6 layers of 3x3 conv (8 channels, ReLU), |gradient| of center unit averaged over 128 random networks/inputs (seed 42)
  theoretical RF: 13x13
  peak at center: true
  gradient mass within radius 1: 10.1%, radius 2: 24.4%, radius 3: 46.6%
  sigma (2nd-moment fit): 2.57 px (theoretical RF half-width: 6 px)
  radial mass profile (cumulative % within radius r):
    r=0    2.0%  #
    r=1   10.1%  #####
    r=2   24.4%  ############
    r=3   46.6%  #######################
    r=4   66.8%  #################################
    r=5   85.4%  ###########################################
    r=6   94.8%  ###############################################
```

Two independent measurements agree on the phenomenon:

1. **Exact path counting** — in a linear all-ones stack, the gradient
   equals the number of paths from each input pixel to the center
   output: 19,881 paths for the center pixel vs 1 for a corner. Sigma
   is exactly `sqrt(2 * depth / 3)` px, growing like `sqrt(depth)`
   while the theoretical RF grows linearly.
2. **Empirical gradients** — a hand-written multi-channel ReLU CNN
   (forward and backward passes from scratch, seeded He-scaled random
   weights, Gaussian inputs) gives sigma 2.57 px against a theoretical
   half-width of 6 px; 46.6% of the gradient mass sits within radius 3,
   half the half-width.

## Project structure

```
src/
  types.ts            LayerSpec / LayerResult / Analysis types
  receptiveField.ts   theoretical RF/jump/start recurrences, spec parser, table formatter
  architectures.ts    VGG16, AlexNet, ResNet-18 main path (paper configurations)
  compare.ts          dilated vs strided vs pooling at equal RF
  erf.ts              exact path counts + empirical ERF (hand-written CNN fwd/bwd)
  cli.ts              analyze / architectures / compare / erf / demo
  index.ts            public exports
tests/                node --test suites, hand-computed expected values
examples/             run-examples.mjs + captured demo-output.txt
docs/RESEARCH.md      sources, derivations, simplifications, references
```

## Design decisions

- **Spatial layers only.** Channel counts, activations, normalization
  and fully-connected heads do not change the theoretical receptive
  field, so `LayerSpec` models only kernel/stride/padding/dilation.
  For ResNet, only the main path is listed: a shortcut's receptive
  field is smaller than the main path through its block, so the main
  path sets the theoretical RF of the sum.
- **`start` is the RF center of output unit 0**, following the
  recurrence above; `rfStart`/`rfEnd` give the explicit span. Even
  kernels and stride-2 pools legitimately produce half-integer centers.
- **Deterministic empirics.** The ERF measurement uses a seeded PRNG
  (mulberry32) and Box-Muller Gaussians, so every run reproduces
  bit-for-bit. The averaged gradient map is symmetrized over the 8
  dihedral symmetries — the distribution is invariant under them, so
  this only reduces estimator variance.
- **Tests import the built `dist/`** (`.test.mjs` files), matching the
  build-then-test flow of `npm test`; expected values are derived by
  hand in comments, not copied from program output.
- **No runtime dependencies.** TypeScript and `@types/node` are
  devDependencies only; the compiled output is plain CommonJS.

## Limitations

- Square kernels and square inputs only (the math is per-axis;
  rectangular support would be a small extension).
- Branched architectures (inception modules, attention) are not modeled
  as branches; for a branched block the theoretical RF is the max over
  branches, which the caller must combine manually.
- The empirical ERF uses random *untrained* weights and Gaussian
  inputs, following Luo et al.'s protocol qualitatively. A trained
  network's exact sigma depends on its learned weights and data; the
  numbers here demonstrate the phenomenon, they are not a claim about
  any specific trained model.
- The hand-written CNN in `erf.ts` is a measurement instrument, not a
  training framework: single input channel, no biases, no optimizer.

## Skills demonstrated

- Convolutional neural network theory: receptive fields, jump/effective
  stride, dilated (atrous) convolution, pooling, architecture analysis
- Deriving and implementing published formulas (Dumoulin & Visin;
  Luo et al.) and reproducing a paper's empirical finding from scratch
- Hand-written neural-network forward/backward passes (manual
  backpropagation through stacked convolutions and ReLU)
- TypeScript with strict mode, declaration output, and a typed public API
- Deterministic numerical experimentation: seeded PRNG, variance
  reduction by symmetry, second-moment Gaussian fitting
- Testing against hand-computed values with the Node.js built-in test
  runner; CLI design; technical writing with cited sources

## References

Full discussion in [docs/RESEARCH.md](docs/RESEARCH.md).

- Dumoulin & Visin, "A guide to convolution arithmetic for deep
  learning", 2016. https://arxiv.org/abs/1603.07285
- Luo et al., "Understanding the Effective Receptive Field in Deep
  Convolutional Neural Networks", NeurIPS 2016.
  https://arxiv.org/abs/1701.04128
- Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale
  Image Recognition", ICLR 2015. https://arxiv.org/abs/1409.1556
- He et al., "Deep Residual Learning for Image Recognition", CVPR 2016.
  https://arxiv.org/abs/1512.03385
- Krizhevsky, Sutskever & Hinton, "ImageNet Classification with Deep
  Convolutional Neural Networks", NeurIPS 2012.
  https://doi.org/10.1145/3065386
- Yu & Koltun, "Multi-Scale Context Aggregation by Dilated
  Convolutions", ICLR 2016. https://arxiv.org/abs/1511.07122

## License

MIT — see [LICENSE](LICENSE).
