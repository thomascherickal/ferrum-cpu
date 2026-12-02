// app.js flows: the Capable check and the Browse buttons' native dialogs. Run with: node ui/tests/app_flows_capable.test.js
"use strict";
const assert = require("node:assert");
const { EVIL, settle, start, part } = require("./app_flows_harness.js");

part(module, "app_flows_capable.test.js", async () => {
  // ── Capable ─────────────────────────────────────────────────────────────
  {
    const report = { cpu: EVIL, cores: 4, threads: 4, memTotal: 8e9, memAvail: 4e9, memBwGbps: 3.5, gemmGflops: 60, inferInt4: 1e9, inferInt8: 5e8, inferF32: 1e8,
      trainChinchilla: 2e6, trainFixed1b: 1e6, testEval: 3e6, loadInt4: 5e9, loadInt8: 2e9, loadF32: 1e9, finetuneLo: 1e5, finetuneHi: 1e6, targetToks: 3,
      trainHours: 24, evalTokens: 1e7, fixedTrainTokens: 1e9, chinchillaRatio: 20, finetuneTokensLo: 1e7, finetuneTokensHi: 1e6, loadFraction: 0.9 };
    const a = await start({ capability_report: async () => report });
    await a.click("tab-capable");
    await a.click("capCheck");
    assert.ok(a.$("capCards").innerHTML.includes("&lt;img") && !a.$("capCards").innerHTML.includes("<img"));
    assert.ok(a.$("capDialog").open, "report dialog opened");
    assert.strictEqual(a.$("capCheck").disabled, false);
    // Capable ran, so the bounds are known: running an oversized GGUF asks first.
    const big = { architecture: "llama", runnable: true, version: 3, numTensors: 1, modelDim: 1, nLayers: 1, nHeads: 1, nKvHeads: 1, vocabSize: 1, tokenizer: "t", estInt4Mb: 1, estInt8Mb: 1, estF32Mb: 1, availMb: 1, note: "", paramCount: 9e9 };
    const b = await start({ capability_report: async () => report, gguf_info: async () => big, run_gguf: async () => ({ text: "x", promptTokens: 1, generated: 1, seconds: 1, tokensPerSec: 1 }) });
    await b.click("capCheck");
    b.set("ggPath", "/g.gguf"); b.set("ggPrompt", "hi");
    b.$("ggRun").dispatch("click"); await settle(6);
    assert.ok(b.$("ggWarnDialog").open, "warning dialog is shown for a 9B model");
    assert.ok(b.$("ggWarnBody").innerHTML.includes("9.00 B"), b.$("ggWarnBody").innerHTML);
    await b.click("ggWarnCancel");
    assert.strictEqual(b.$("ggStatus").textContent, "cancelled");
    assert.strictEqual(b.of("run_gguf").length, 0, "cancel means the model is never loaded");
    b.$("ggRun").dispatch("click"); await settle(6);
    await b.click("ggWarnProceed");
    await settle(6);
    assert.strictEqual(b.of("run_gguf").length, 1, "proceed runs it");
  }

  // ── Browse buttons use the native dialogs ───────────────────────────────
  {
    const a = await start({}, { dialogs: { open: "/picked/file.txt", save: "/picked/save.gguf", dir: "/picked/dir" } });
    await a.click("trCorpusBrowse");
    assert.strictEqual(a.$("trCorpus").value, "/picked/file.txt");
    await a.click("trModelBrowse");
    assert.strictEqual(a.$("trModel").value, "/picked/save.gguf");
    await a.click("dsDestDirBrowse");
    assert.strictEqual(a.$("dsDestDir").value, "/picked/dir");
  }
});
