// The page loader of the error-path tests (error_paths.test.js, error_paths_export.test.js): the
// real app on the stub DOM with a backend whose answers a test overrides per command.
"use strict";
const { loadApp, settle } = require("./testapp.js");

const HW = { cpuModel: "T", ferrumThreads: 4, logicalCores: 4, physicalCores: 4, ramTotalMb: 8000, ramAvailableMb: 4000, gpus: [] };
const BIG = { architecture: "llama", runnable: true, version: 3, numTensors: 1, modelDim: 1, nLayers: 1, nHeads: 1, nKvHeads: 1, vocabSize: 1, tokenizer: "t", estInt4Mb: 1, estInt8Mb: 1, estF32Mb: 1, availMb: 1, note: "", paramCount: 9e9 };
const REPORT = { cpu: "c", cores: 4, threads: 4, memTotal: 8e9, memAvail: 4e9, memBwGbps: 3.5, gemmGflops: 60, inferInt4: 1e9, inferInt8: 5e8, inferF32: 1e8,
  trainChinchilla: 2e6, trainFixed1b: 1e6, testEval: 3e6, loadInt4: 5e9, loadInt8: 2e9, loadF32: 1e9, finetuneLo: 1e5, finetuneHi: 1e6, targetToks: 3,
  trainHours: 24, evalTokens: 1e7, fixedTrainTokens: 1e9, chinchillaRatio: 20, finetuneTokensLo: 1e7, finetuneTokensHi: 1e6, loadFraction: 0.9 };

async function start(overrides) {
  const calls = [];
  const backend = async (cmd, args) => {
    calls.push(cmd);
    if (overrides[cmd]) return overrides[cmd](args);
    switch (cmd) {
      case "list_datasets": return [];
      case "hardware_info": return HW;
      case "preflight_train": return { params: 1, peakRamMb: 1, ramAvailableMb: 4000, ramLimitMb: 3000, fitsInRam: true, seconds: 1, llamaCpp: { runs: true, reason: "" }, problems: [] };
      case "estimate_job": return { kind: args.kind, seconds: 5, lowSeconds: 3, highSeconds: 8, threadsUsed: 4, notes: [] };
      case "system_stats": return { cpuTotal: 1, memPercent: 1, ferrumThreads: 4, memUsed: 1, memTotal: 2, perCore: [1] };
      default: throw new Error("no fake for " + cmd);
    }
  };
  const app = loadApp({ backend });
  await settle(8);
  const $ = (id) => app.doc.getElementById(id);
  return { ...app, calls, $, set: (id, v) => { $(id).value = v; }, click: async (id) => { $(id).dispatch("click"); await settle(6); } };
}
// A backend answer that fails with message `m`.
  const fail = (m) => async () => { throw new Error(m); };

module.exports = { BIG, REPORT, start, fail };
