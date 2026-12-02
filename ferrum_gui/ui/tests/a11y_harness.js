// The fake backend of the a11y page test (a11y_page.test.js): hardware, a Capable report and an
// over-budget GGUF.
"use strict";

const HW = { cpuModel: "T", ferrumThreads: 4, logicalCores: 4, physicalCores: 4, ramTotalMb: 8000, ramAvailableMb: 4000, gpus: [] };
const REPORT = { cpu: "T", cores: 4, threads: 4, memTotal: 8e9, memAvail: 4e9, memBwGbps: 3.5, gemmGflops: 60, inferInt4: 1e9, inferInt8: 5e8, inferF32: 1e8,
  trainChinchilla: 2e6, trainFixed1b: 1e6, testEval: 3e6, loadInt4: 5e9, loadInt8: 2e9, loadF32: 1e9, finetuneLo: 1e5, finetuneHi: 1e6, targetToks: 3,
  trainHours: 24, evalTokens: 1e7, fixedTrainTokens: 1e9, chinchillaRatio: 20, finetuneTokensLo: 1e7, finetuneTokensHi: 1e6, loadFraction: 0.9 };
const BIG = { architecture: "llama", runnable: true, version: 3, numTensors: 1, modelDim: 1, nLayers: 1, nHeads: 1, nKvHeads: 1, vocabSize: 1, tokenizer: "t", estInt4Mb: 1, estInt8Mb: 1, estF32Mb: 1, availMb: 1, note: "", paramCount: 9e9 };
const backend = async (cmd, args) => {
  switch (cmd) {
    case "list_datasets": return [];
    case "hardware_info": return HW;
    case "preflight_train": return { params: 1, peakRamMb: 1, ramAvailableMb: 9, ramLimitMb: 9, fitsInRam: true, seconds: 1, llamaCpp: { runs: true, reason: "" }, problems: [] };
    case "estimate_job": return { kind: args.kind, seconds: 5, lowSeconds: 3, highSeconds: 8, threadsUsed: 4, notes: [] };
    case "system_stats": return { cpuTotal: 12.5, memPercent: 40.4, ferrumThreads: 4, memUsed: 3e9, memTotal: 8e9, perCore: [10, 20] };
    case "capability_report": return REPORT;
    case "gguf_info": return BIG;
    default: throw new Error("no fake for " + cmd);
  }
};

module.exports = { backend };
