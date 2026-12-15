#!/usr/bin/env node
/**
 * Command-line interface:
 *
 *   node dist/cli.js analyze [spec] [--input N]
 *   node dist/cli.js architectures
 *   node dist/cli.js compare [--input N]
 *   node dist/cli.js erf [--depth D] [--trials T] [--seed S]
 *   node dist/cli.js demo
 *
 * `analyze` takes a compact spec such as "conv11s4p2,pool3s2,conv5p2"
 * (defaults to three stacked 3x3 convs). `demo` runs everything.
 */

import { allArchitectures } from "./architectures";
import { compareStrategies } from "./compare";
import { massWithinRadius, measureRandomErf, onesEffectiveKernel, summarizeMap } from "./erf";
import { analyze, formatAnalysis, parseSpec } from "./receptiveField";

function flagValue(args: string[], flag: string): string | undefined {
  const i = args.indexOf(flag);
  return i >= 0 ? args[i + 1] : undefined;
}

function printAnalyze(args: string[]): void {
  const spec = args.find((a) => !a.startsWith("--") && a !== flagValue(args, "--input"));
  const inputArg = flagValue(args, "--input");
  const layers = parseSpec(spec ?? "conv3p1,conv3p1,conv3p1");
  const analysis = analyze(layers, inputArg ? Number(inputArg) : undefined);
  console.log(`spec: ${spec ?? "conv3p1,conv3p1,conv3p1"}`);
  console.log(formatAnalysis(analysis));
  console.log(
    `final: RF=${analysis.finalReceptiveField} jump=${analysis.finalJump} ` +
      `start=${analysis.finalStart}` +
      (analysis.finalOutputSize !== undefined
        ? ` output=${analysis.finalOutputSize}x${analysis.finalOutputSize}`
        : ""),
  );
}

function printArchitectures(): void {
  for (const arch of allArchitectures()) {
    const analysis = analyze(arch.layers, arch.inputSize);
    console.log(`\n== ${arch.title} (input ${arch.inputSize}x${arch.inputSize}) ==`);
    console.log(formatAnalysis(analysis));
    console.log(
      `final: RF=${analysis.finalReceptiveField} jump=${analysis.finalJump} ` +
        `output=${analysis.finalOutputSize}x${analysis.finalOutputSize}`,
    );
    console.log(`note: ${arch.notes}`);
  }
}

function printCompare(args: string[]): void {
  const inputArg = flagValue(args, "--input");
  const inputSize = inputArg ? Number(inputArg) : 256;
  console.log(`Three ways to reach RF=31 from a ${inputSize}x${inputSize} input:\n`);
  for (const { strategy, analysis } of compareStrategies(inputSize)) {
    console.log(`-- ${strategy.title}`);
    console.log(formatAnalysis(analysis));
    console.log(
      `final: RF=${analysis.finalReceptiveField} jump=${analysis.finalJump} ` +
        `output=${analysis.finalOutputSize}x${analysis.finalOutputSize}`,
    );
    console.log(`tradeoff: ${strategy.tradeoff}\n`);
  }
}

function printErf(args: string[]): void {
  const depth = Number(flagValue(args, "--depth") ?? 6);
  const trials = Number(flagValue(args, "--trials") ?? 128);
  const seed = Number(flagValue(args, "--seed") ?? 42);

  const ones = onesEffectiveKernel(depth, 3);
  const onesSummary = summarizeMap(ones);
  const theoreticalRf = 1 + 2 * depth;
  console.log(
    `Exact path counts: ${depth} stacked linear 3x3 all-ones convs ` +
      `(theoretical RF ${theoreticalRf}x${theoreticalRf})`,
  );
  console.log(
    `  center path count ${onesSummary.centerValue}, corner path count 1, ` +
      `total paths ${onesSummary.totalMass}`,
  );
  console.log(
    `  mass within radius 2: ${(100 * massWithinRadius(ones, 2)).toFixed(1)}%, ` +
      `within radius 3: ${(100 * massWithinRadius(ones, 3)).toFixed(1)}%, ` +
      `sigma (2nd-moment fit): ${onesSummary.sigma.toFixed(2)} px`,
  );

  const result = measureRandomErf({ depth, trials, seed });
  const s = result.summary;
  console.log(
    `\nEmpirical ERF: ${depth} layers of 3x3 conv (${result.channels} channels, ` +
      `ReLU), |gradient| of center unit averaged over ${trials} random ` +
      `networks/inputs (seed ${seed})`,
  );
  console.log(`  theoretical RF: ${result.theoreticalReceptiveField}x${result.theoreticalReceptiveField}`);
  console.log(`  peak at center: ${s.peakAtCenter}`);
  console.log(
    `  gradient mass within radius 1: ${(100 * massWithinRadius(result.map, 1)).toFixed(1)}%, ` +
      `radius 2: ${(100 * massWithinRadius(result.map, 2)).toFixed(1)}%, ` +
      `radius 3: ${(100 * massWithinRadius(result.map, 3)).toFixed(1)}%`,
  );
  console.log(
    `  sigma (2nd-moment fit): ${s.sigma.toFixed(2)} px ` +
      `(theoretical RF half-width: ${depth} px)`,
  );
  console.log("  radial mass profile (cumulative % within radius r):");
  for (const point of s.radial) {
    if (point.radius > depth) break;
    const pct = 100 * point.fraction;
    const bar = "#".repeat(Math.round(pct / 2));
    console.log(`    r=${point.radius}  ${pct.toFixed(1).padStart(5)}%  ${bar}`);
  }
}

function main(argv: string[]): void {
  const [command, ...args] = argv;
  switch (command) {
    case "analyze":
      printAnalyze(args);
      break;
    case "architectures":
      printArchitectures();
      break;
    case "compare":
      printCompare(args);
      break;
    case "erf":
      printErf(args);
      break;
    case "demo":
      console.log("=== analyze: three stacked 3x3 convs ===");
      printAnalyze([]);
      console.log("\n=== architectures ===");
      printArchitectures();
      console.log("\n=== compare: dilated vs strided vs pooling ===");
      printCompare([]);
      console.log("=== effective receptive field ===");
      printErf([]);
      break;
    default:
      console.log(
        "usage: receptive-field-lab <analyze|architectures|compare|erf|demo>\n" +
          '  analyze [spec] [--input N]   e.g. analyze "conv11s4p2,pool3s2,conv5p2" --input 227\n' +
          "  architectures                VGG16 / AlexNet / ResNet-18 main path\n" +
          "  compare [--input N]          dilated vs strided vs pooling at RF=31\n" +
          "  erf [--depth D] [--trials T] [--seed S]\n" +
          "  demo                         run everything",
      );
      if (command !== undefined && command !== "help" && command !== "--help") {
        process.exitCode = 1;
      }
  }
}

main(process.argv.slice(2));
