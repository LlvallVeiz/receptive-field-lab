// Runnable examples. Build first: `npm run build`, then
// `node examples/run-examples.mjs` (or just `npm run examples`).
// The captured output of this script is saved in demo-output.txt.
import {
  allArchitectures,
  analyze,
  compareStrategies,
  formatAnalysis,
  massWithinRadius,
  measureRandomErf,
  onesEffectiveKernel,
  parseSpec,
  summarizeMap,
} from "../dist/index.js";

console.log("== 1. Three stacked 3x3 convs (the VGG argument) ==");
console.log(formatAnalysis(analyze(parseSpec("conv3p1,conv3p1,conv3p1"), 224)));
console.log("RF 7 at jump 1, same as one 7x7 conv, with two extra nonlinearities.");

console.log("\n== 2. Famous architectures: final RF / jump / output ==");
for (const arch of allArchitectures()) {
  const a = analyze(arch.layers, arch.inputSize);
  console.log(
    `${arch.id.padEnd(10)} input ${arch.inputSize}x${arch.inputSize} -> ` +
      `${a.finalOutputSize}x${a.finalOutputSize}, RF=${a.finalReceptiveField}, jump=${a.finalJump}`,
  );
}

console.log("\n== 3. Same context (RF=31), three ways, 256x256 input ==");
for (const { strategy, analysis } of compareStrategies(256)) {
  console.log(
    `${strategy.id.padEnd(8)} RF=${analysis.finalReceptiveField} ` +
      `jump=${analysis.finalJump} output=${analysis.finalOutputSize}x${analysis.finalOutputSize}`,
  );
}

console.log("\n== 4. Effective receptive field: exact path counts (ones stack) ==");
const ones = onesEffectiveKernel(6);
const onesSummary = summarizeMap(ones);
console.log(
  `6 stacked 3x3 all-ones convs: theoretical RF 13x13, ` +
    `center paths ${onesSummary.centerValue}, corner paths 1, ` +
    `total ${onesSummary.totalMass}`,
);
console.log(
  `mass within radius 2: ${(100 * massWithinRadius(ones, 2)).toFixed(1)}%, ` +
    `radius 3: ${(100 * massWithinRadius(ones, 3)).toFixed(1)}%, ` +
    `sigma=${onesSummary.sigma.toFixed(2)} px`,
);

console.log("\n== 5. Effective receptive field: measured on a random ReLU CNN ==");
const erf = measureRandomErf({ depth: 6, channels: 8, trials: 128, seed: 42 });
console.log(
  `${erf.depth} layers x ${erf.channels} channels, |gradient| of the center unit ` +
    `averaged over ${erf.trials} random networks/inputs (seed ${erf.seed})`,
);
console.log(
  `theoretical RF ${erf.theoreticalReceptiveField}x${erf.theoreticalReceptiveField}, ` +
    `peak at center: ${erf.summary.peakAtCenter}, sigma=${erf.summary.sigma.toFixed(2)} px ` +
    `(half-width ${erf.depth} px)`,
);
console.log(
  `gradient mass within radius 1: ${(100 * massWithinRadius(erf.map, 1)).toFixed(1)}%, ` +
    `radius 2: ${(100 * massWithinRadius(erf.map, 2)).toFixed(1)}%, ` +
    `radius 3: ${(100 * massWithinRadius(erf.map, 3)).toFixed(1)}%, ` +
    `radius 6: ${(100 * massWithinRadius(erf.map, 6)).toFixed(1)}%`,
);
