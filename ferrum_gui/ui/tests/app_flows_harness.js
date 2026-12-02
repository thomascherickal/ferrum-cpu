// Shared setup of the app.js flow tests (app_flows*.test.js): the real app on the stub DOM with a
// fake backend a test overrides per command, fixtures, and the part runner.
"use strict";
const { loadApp, settle } = require("./testapp.js");

const PF_OK = { params: 64000, peakRamMb: 300, ramAvailableMb: 4000, ramLimitMb: 3000, fitsInRam: true, seconds: 5, llamaCpp: { runs: true, reason: "Byte-level BPE models are saved as gpt2." }, problems: [] };
const HW = { cpuModel: "T", ferrumThreads: 4, logicalCores: 4, physicalCores: 4, ramTotalMb: 8000, ramAvailableMb: 4000, gpus: [] };
const EVIL = "<img src=x onerror=alert(1)>";

// A backend whose answers a test can override per command.
function makeBackend(overrides = {}) {
  const calls = [];
  const backend = async (cmd, args) => {
    calls.push({ cmd, args: JSON.parse(JSON.stringify(args === undefined ? null : args)) });
    if (overrides[cmd]) return overrides[cmd](args);
    switch (cmd) {
      case "list_datasets": return [];
      case "hardware_info": return HW;
      case "preflight_train": return PF_OK;
      case "estimate_job": return { kind: args.kind, seconds: 5, lowSeconds: 3, highSeconds: 8, threadsUsed: 4, notes: [] };
      case "system_stats": return { cpuTotal: 12.5, memPercent: 40, ferrumThreads: 4, memUsed: 3e9, memTotal: 8e9, perCore: [10, 20] };
      default: throw new Error("no fake for " + cmd);
    }
  };
  return { backend, calls, of: (cmd) => calls.filter((c) => c.cmd === cmd) };
}

async function start(overrides, opts = {}) {
  const b = makeBackend(overrides);
  const app = loadApp({ backend: b.backend, ...opts });
  await settle(8);
  const $ = (id) => app.doc.getElementById(id);
  const set = (id, v) => { $(id).value = v; };
  const click = async (id) => { $(id).dispatch("click"); await settle(6); };
  return { ...app, ...b, $, set, click };
}

const TRAINED = { modelPath: "/m/out.gguf", method: "transformer", seconds: 1.5, finalLoss: 2.25, inputDim: 8, outputDim: 300, tokenizer: "byte-level BPE", layers: 5, bytes: 999 };

// Stop buttons (G9): is a control hidden; a job that stays pending until the test releases it.
const hidden = (a, id) => a.$(id).classList.contains("hidden");
const pending = () => { let release; const p = new Promise((res) => { release = res; }); return { p, release: (v) => release(v) }; };

// The Serve tab's fake server: `get`/`set` read and replace the test's `status`; `copied` collects
// what the clipboard was given.
const startServe = (get, set, copied) => start({
  serve_start: async (args) => set({ running: true, url: "http://127.0.0.1:41234", requests: 0, auth: args.params.token !== null }),
  serve_stop: async () => set({ running: false, url: null, requests: get().requests, auth: false }),
  serve_status: async () => get(),
}, { navigator: { clipboard: { writeText: async (t) => { copied.push(t); } } } });

// A flow file runs its flows alone (`node app_flows_x.test.js`) and exports them, so that
// app_flows.test.js can run the ones that capture command arguments for the pinned fixture.
function part(mod, name, run) {
  mod.exports = run;
  if (require.main === mod) run({}).then(() => console.log(name + ": all assertions passed")).catch((e) => { console.error(e); process.exit(1); });
}

module.exports = { PF_OK, HW, EVIL, TRAINED, settle, start, hidden, pending, startServe, part };
