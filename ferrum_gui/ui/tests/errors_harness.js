// The page of errors_page.test.js: a backend whose commands fail with structured errors (or a
// plain string), a stand-in clipboard, and the real app loaded on the stub DOM.
"use strict";
const { loadApp, settle } = require("./testapp.js");

const HW = { cpuModel: "T", ferrumThreads: 4, logicalCores: 4, physicalCores: 4, ramTotalMb: 8000, ramAvailableMb: 4000, gpus: [] };
const LONG = "x".repeat(450);

// `onRun(release)`: run_gguf waits until the test calls `release`; `onWrite(text)`: what the
// clipboard was given.
async function errorsPage({ onRun, onWrite }) {
  const errors = {
    gguf_info: { code: "model", message: "cannot open /g.gguf: bad magic", hint: "The file may be damaged." },
    model_info: { code: "internal", message: LONG, hint: "Use Copy details." },
    capability_report: "plain string from Tauri",
  };
  const backend = async (cmd, args) => {
    switch (cmd) {
      case "list_datasets": return [];
      case "hardware_info": return HW;
      case "preflight_train": return { params: 1, peakRamMb: 1, ramAvailableMb: 9, ramLimitMb: 9, fitsInRam: true, seconds: 1, llamaCpp: { runs: true, reason: "" }, problems: [] };
      case "estimate_job": return { kind: args.kind, seconds: 5, lowSeconds: 3, highSeconds: 8, threadsUsed: 4, notes: [] };
      case "system_stats": return { cpuTotal: 1, memPercent: 1, ferrumThreads: 4, memUsed: 1, memTotal: 2, perCore: [1] };
      case "run_gguf": await new Promise((r) => { onRun(r); }); throw { code: "memory", message: "estimated resident memory (3 GB) exceeds 90% of available (2 GB)", hint: "Pick a smaller model." };
      default:
        if (errors[cmd]) throw errors[cmd];
        throw new Error("no fake for " + cmd);
    }
  };
  const navigator = { clipboard: { writeText: async (s) => { onWrite(s); } } };
  const app = loadApp({ backend, navigator });
  await settle(8);
  return { app, backend };
}

module.exports = { LONG, errorsPage };
