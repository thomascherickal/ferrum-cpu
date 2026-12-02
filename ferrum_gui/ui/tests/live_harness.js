// Shared setup of the live.js tests: the REAL index.html in a stub DOM, live.js with a fake
// Tauri backend and a fake timer queue, and small page helpers.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { documentFromHtml } = require("./testdom.js");
const help = require("../core/help.js");
const tooltip = require("../core/tooltip.js");
const view = require("../core/estimate_view.js");
const Live = require("../core/live.js");

const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
const settle = () => new Promise((r) => setImmediate(r));

const HW = {
  cpuModel: "Test CPU", ferrumThreads: 8, logicalCores: 8, physicalCores: 4, ramTotalMb: 16000, ramAvailableMb: 11468,
  gpus: [{ name: "Test GPU", memoryMb: 4096, cores: null, usedByFerrum: false }],
};

function build(overrides = {}) {
  const doc = documentFromHtml(html);
  for (const id of ["hwLine", "hwSystem"]) { // the page has these spans; the stub parser only builds controls
    const e = doc.createElement("span"); e.id = id; doc.body.appendChild(e);
  }
  const timers = []; // fake setTimeout queue
  const intervals = [];
  const calls = [];
  const state = { hw: { ...HW }, fail: null, estimate: null };
  const invoke = async (cmd, args) => {
    calls.push({ cmd, args: JSON.parse(JSON.stringify(args || {})) });
    if (state.fail === cmd) throw new Error(state.failMsg || "boom");
    if (cmd === "hardware_info") return state.hw;
    if (cmd === "estimate_job") {
      if (state.estimate) return state.estimate(args);
      const secs = 100 * (args.params.epochs || 1);
      return { kind: args.kind, seconds: secs, lowSeconds: secs * 0.6, highSeconds: secs * 1.6, peakRamMb: 450, ramLimitMb: 8000,
        ramAvailableMb: state.hw.ramAvailableMb, fitsInRam: true, threadsUsed: 8, usesGpu: false,
        notes: ["Rates measured on a 4-core Core i5-1135G7; run the Capable check to scale them to this machine."] };
    }
    throw new Error("unexpected command " + cmd);
  };
  const live = Live.create({
    doc, invoke, help, tooltip, view,
    setTimeout: (f, ms) => { timers.push({ f, ms, live: true }); return timers.length; },
    clearTimeout: (id) => { if (id && timers[id - 1]) timers[id - 1].live = false; },
    setInterval: (f, ms) => { intervals.push({ f, ms }); return intervals.length; },
    tooltipEnv: { document: doc, viewport: () => ({ width: 1300, height: 900 }), setTimeout: (f) => f(), clearTimeout() {} },
    ...overrides,
  });
  doc.getElementById("ferrum-tooltip") || null;
  const pending = () => timers.filter((t) => t.live);
  const flushTimers = async () => { const t = pending(); timers.length = 0; t.forEach((x) => x.f()); await settle(); await settle(); };
  const estimateCalls = () => calls.filter((c) => c.cmd === "estimate_job");
  return { doc, live, calls, state, timers, intervals, pending, flushTimers, estimateCalls };
}
const bubbleOf = (doc) => doc.getElementById("ferrum-tooltip");
// What app.js's tab handler does, then the click that live.js listens to.
const gotoTab = (doc, name, from = "datasets") => {
  doc.getElementById("panel-" + from).classList.remove("active");
  doc.getElementById("panel-" + name).classList.add("active");
  doc.getElementById("tab-" + name).dispatch("click");
};
const show = (doc, live, id) => { const el = doc.getElementById(id); el.rect = { left: 100, top: 100, right: 220, bottom: 130, width: 120, height: 30 }; el.dispatch("focus"); return bubbleOf(doc).textContent; };

module.exports = { help, tooltip, view, Live, HW, settle, build, bubbleOf, gotoTab, show };
