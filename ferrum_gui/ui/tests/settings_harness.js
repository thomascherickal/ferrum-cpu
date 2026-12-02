// Shared helpers of the settings.js tests: the page markup, a stand-in storage, the module on a
// stub page, and the fake backend of the real-page test.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const S = require("../core/settings.js");
const { documentFromHtml } = require("./testdom.js");

const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
const memory = (initial = {}) => {
  const m = { data: { ...initial }, sets: 0 };
  m.getItem = (k) => (k in m.data ? m.data[k] : null);
  m.setItem = (k, v) => { m.sets++; m.data[k] = String(v); };
  m.removeItem = (k) => { delete m.data[k]; };
  return m;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const stored = (m) => JSON.parse(m.data[S.KEY]);
// ── The module on a stub page ──
function page(storage) {
  const doc = documentFromHtml(html);
  const winL = {};
  const win = { addEventListener: (t, f) => (winL[t] = winL[t] || []).push(f) };
  const settings = S.create({ doc, getStorage: () => storage, win });
  return { doc, settings, $: (id) => doc.getElementById(id), pagehide: () => (winL.pagehide || []).forEach((f) => f()), win };
}

// ── The real page: an Evaluate result and the fake backend ──
const EVAL = [{ label: "held-out", model: "m.gguf", numPredictions: 1234, crossEntropy: 1.5, bitsPerToken: 2.16, bitsPerByte: 1, perplexity: 4.5, uniformBaseline: 300, seconds: 1, report: { x: 1 } }];
const backend = async (cmd, args) => {
  switch (cmd) {
    case "list_datasets": return [];
    case "hardware_info": return { cpuModel: "T", ferrumThreads: 4, logicalCores: 4, physicalCores: 4, ramTotalMb: 8000, ramAvailableMb: 4000, gpus: [] };
    case "preflight_train": return { params: 1, peakRamMb: 1, ramAvailableMb: 9, ramLimitMb: 9, fitsInRam: true, seconds: 1, llamaCpp: { runs: true, reason: "" }, problems: [] };
    case "estimate_job": return { kind: args.kind, seconds: 5, lowSeconds: 3, highSeconds: 8, threadsUsed: 4, notes: [] };
    case "system_stats": return { cpuTotal: 1, memPercent: 1, ferrumThreads: 4, memUsed: 1, memTotal: 2, perCore: [1] };
    case "evaluate_slm": return EVAL;
    default: throw new Error("no fake for " + cmd);
  }
};

module.exports = { S, html, memory, sleep, stored, page, EVAL, backend };
