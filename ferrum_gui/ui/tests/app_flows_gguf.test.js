// app.js flows: the GGUF tab (live fragments, run, inspect) and Fine-tune. Run with: node ui/tests/app_flows_gguf.test.js
"use strict";
const assert = require("node:assert");
const { settle, start, part } = require("./app_flows_harness.js");

part(module, "app_flows_gguf.test.js", async (captured) => {
  // ── GGUF run (live fragments and progress bar) ─────────────────────────
  {
    let release;
    const a = await start({ run_gguf: () => new Promise((res) => { release = res; }) });
    await a.click("tab-gguf");
    a.set("ggPath", "/g.gguf"); a.set("ggPrompt", "hi");
    a.$("ggRun").dispatch("click"); await settle(3);
    a.emit("gguf-fragment", "a"); a.emit("gguf-fragment", "b");
    assert.strictEqual(a.$("ggOut").textContent, "ab");
    a.emit("gguf-progress", { generated: 1, total: 4 });
    assert.strictEqual(a.$("ggBar").style.width, "25%");
    release({ text: "hiab!", promptTokens: 1, generated: 3, seconds: 1, tokensPerSec: 3, stopped: false });
    await settle(6);
    assert.strictEqual(a.$("ggOut").textContent, "hiab!", "the returned text replaces the stream");
    assert.strictEqual(a.$("ggBar").style.width, "100%");
    a.emit("gguf-fragment", "LATE");
    assert.strictEqual(a.$("ggOut").textContent, "hiab!");
  }

  // ── GGUF run / inspect ──────────────────────────────────────────────────
  {
    const info = { architecture: "llama", runnable: true, version: 3, numTensors: 10, modelDim: 8, nLayers: 2, nHeads: 2, nKvHeads: 2, vocabSize: 32, tokenizer: "t", estInt4Mb: 1, estInt8Mb: 2, estF32Mb: 4, availMb: 4000, note: "n", paramCount: 1000 };
    const a = await start({
      gguf_info: async () => info,
      run_gguf: async () => ({ text: "hi there", promptTokens: 3, generated: 4, seconds: 2, tokensPerSec: 2 }),
    });
    await a.click("tab-gguf");
    await a.click("ggInspect");
    assert.ok(a.$("errGguf").textContent.includes("GGUF file is required"));
    a.set("ggPath", "/g.gguf");
    await a.click("ggInspect");
    assert.ok(a.$("ggInfo").innerHTML.includes("llama"));
    await a.click("ggRun");
    assert.ok(a.$("errGguf").textContent.includes("Enter a prompt"));
    a.set("ggPrompt", "hello"); a.set("ggQuant", "int4"); a.set("ggSeed", "5"); a.set("ggTopK", "40"); a.$("ggChatFmt").checked = false;
    await a.click("ggRun");
    captured.run_gguf = a.of("run_gguf")[0].args.params;
    assert.deepStrictEqual(a.of("run_gguf")[0].args.params, {
      modelPath: "/g.gguf", prompt: "hello", quant: "int4", maxNew: 64, temp: 0.8, topK: 40, topP: 1, repPenalty: 1,
      genSeed: 5, ids: null, force: false, resume: null, raw: true, stop: [],
    });
    assert.strictEqual(a.$("ggOut").textContent, "hi there");
    assert.ok(a.$("ggStatus").textContent.startsWith("done — 4 tokens in 2.0s"), a.$("ggStatus").textContent);
    // Token IDs alone are a valid prompt; invalid numbers are rejected before any call.
    a.set("ggPrompt", ""); a.set("ggIds", "1 2 3");
    await a.click("ggRun");
    assert.strictEqual(a.of("run_gguf")[1].args.params.ids, "1 2 3");
    // Stop strings: one per line, CR and empty lines dropped, escapes left for the backend.
    a.set("ggStop", "\\n\r\n\nEND\n");
    await a.click("ggRun");
    assert.deepStrictEqual(a.of("run_gguf")[2].args.params.stop, ["\\n", "END"]);
    a.set("ggStop", "");
    a.set("ggMax", "0");
    const n = a.of("run_gguf").length;
    await a.click("ggRun");
    assert.ok(a.$("errGguf").textContent.includes("Max new tokens must be an integer"));
    assert.strictEqual(a.of("run_gguf").length, n);
  }

  // ── Fine-tune ───────────────────────────────────────────────────────────
  {
    const a = await start({ finetune_gguf: async () => ({ outPath: "/o.flck", epochs: 3, firstLoss: 3.5, finalLoss: 2.5, seconds: 12.5, tokens: 999, steps: 30, bytes: 512 }) });
    await a.click("tab-finetune");
    await a.click("ftRun");
    assert.ok(a.$("errFt").textContent.includes("GGUF file is required"));
    a.set("ftPath", "/g.gguf"); a.set("ftCorpus", "/c.txt"); a.set("ftOut", "/o.flck");
    await a.click("ftRun");
    captured.finetune_gguf = a.of("finetune_gguf")[0].args.params;
    assert.deepStrictEqual(a.of("finetune_gguf")[0].args.params, {
      modelPath: "/g.gguf", corpusPath: "/c.txt", outPath: "/o.flck", epochs: 3, lr: 0.0001, batchSize: 8, seqLen: 64, warmup: 0,
      clip: 1, weightDecay: 0, dropout: 0, qat: false, seed: 1337, threads: 0, resume: null, force: false, verbose: false,
      maxSeconds: null, sample: false, temp: 0.8, sampleTokens: 48,
    });
    a.$("ftVerbose").checked = true;
    await a.click("ftRun");
    assert.strictEqual(a.of("finetune_gguf")[1].args.params.verbose, true, "the Verbose box is sent");
    a.set("ftMaxSeconds", " 90.5 "); a.$("ftSample").checked = true; a.set("ftTemp", "0"); a.set("ftSampleTokens", "7");
    await a.click("ftRun");
    assert.deepStrictEqual(
      (({ maxSeconds, sample, temp, sampleTokens }) => ({ maxSeconds, sample, temp, sampleTokens }))(a.of("finetune_gguf")[2].args.params),
      { maxSeconds: 90.5, sample: true, temp: 0, sampleTokens: 7 }, "budget and sample controls are sent");
    a.set("ftMaxSeconds", "0");
    await a.click("ftRun");
    assert.strictEqual(a.of("finetune_gguf")[3].args.params.maxSeconds, 0, "0 reaches the backend, which refuses it");
    a.set("ftMaxSeconds", ""); a.$("ftSample").checked = false; a.$("ftVerbose").checked = false;
    assert.ok(a.$("ftResult").textContent.includes("Saved 512 bytes → /o.flck"));
    assert.strictEqual(a.$("ggResume").value, "/o.flck", "the GGUF tab is prefilled with the checkpoint");
    a.emit("finetune-progress", { epoch: 1, total: 3, loss: 3.5, ppl: 33.1 });
    assert.strictEqual(a.$("ftBar").style.width, "33%");
    assert.ok(a.$("ftStatus").textContent.includes("ppl 33.10"));
  }
});
