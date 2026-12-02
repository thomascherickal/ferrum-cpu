// app.js flows: the Train tab: the exact arguments, the result, a backend error. Run with: node ui/tests/app_flows_train.test.js
"use strict";
const assert = require("node:assert");
const { TRAINED, start, part } = require("./app_flows_harness.js");

part(module, "app_flows_train.test.js", async (captured) => {
  // ── Train ───────────────────────────────────────────────────────────────
  {
    const a = await start({ train_slm: async () => TRAINED });
    await a.click("tab-train");
    await a.click("trStart");
    assert.strictEqual(a.$("errTrain").textContent, "Corpus is required");
    assert.strictEqual(a.of("train_slm").length, 0, "nothing is sent for an invalid form");

    a.set("trCorpus", "/data/c.txt"); a.set("trModel", "/m/out.gguf");
    a.set("trHeads", "3"); // 32 % 3 != 0
    await a.click("trStart");
    assert.ok(/divisible by heads/.test(a.$("errTrain").textContent), a.$("errTrain").textContent);
    a.set("trHeads", "4"); a.set("trVocab", "100");
    await a.click("trStart");
    assert.ok(/Vocab must be 0/.test(a.$("errTrain").textContent));

    a.set("trVocab", "512"); a.set("trTokens", "5e7"); a.$("trCosine").checked = true; a.$("trVal").value = "0.1";
    await a.click("trStart");
    assert.strictEqual(a.$("errTrain").textContent, "");
    const sent = a.of("train_slm")[0].args.params;
    captured.train_slm = sent;
    assert.deepStrictEqual(sent, {
      method: "transformer", corpusPath: "/data/c.txt", modelPath: "/m/out.gguf", contextLen: 16, embedDim: 32, numHeads: 4,
      numBlocks: 2, hiddenDim: 64, epochs: 100, lr: 0.01, batchSize: 16, vocabSize: 512, seed: 1337, threads: 0, verbose: false,
      windowStride: 0, maxTokens: 50000000, weightDecay: 0, dropout: 0, gradClip: 0, warmupSteps: 0, cosineLr: true,
      weightTying: false, qat: true, tokenizerPath: "", checkpointPath: "", checkpointEvery: 0, resume: false,
      valFraction: 0.1, patience: 0, force: false, quant: "int8", maxSeconds: null, metricsCsv: "",
    });
    assert.strictEqual(a.$("trStatus").textContent, "done");
    // Max seconds and the metrics CSV are sent as typed (empty seconds = null), trimmed.
    a.set("trMaxSeconds", " 90.5 "); a.set("trMetricsCsv", " run.csv ");
    await a.click("trStart");
    const extra = a.of("train_slm").pop().args.params;
    assert.deepStrictEqual([extra.maxSeconds, extra.metricsCsv], [90.5, "run.csv"]);
    a.set("trMaxSeconds", "0");
    await a.click("trStart");
    assert.strictEqual(a.of("train_slm").pop().args.params.maxSeconds, 0, "0 reaches the backend, which refuses it like the CLI");
    a.set("trMaxSeconds", ""); a.set("trMetricsCsv", "");
    // The precision select offers the CLI's three values and is sent as chosen.
    a.set("trQuant", "int4");
    await a.click("trStart");
    assert.strictEqual(a.of("train_slm").pop().args.params.quant, "int4");
    assert.ok(a.$("trResult").textContent.includes("Saved 999 bytes → /m/out.gguf"), a.$("trResult").textContent);
    assert.ok(a.$("trResult").textContent.includes("final loss=2.250000"));
    // The trained model flows into the other tabs.
    assert.deepStrictEqual(["genModel", "evModel", "miPath"].map((i) => a.$(i).value), ["/m/out.gguf", "/m/out.gguf", "/m/out.gguf"]);
    assert.strictEqual(a.$("trStart").disabled, false, "button re-enabled");

    // Progress events drive the bar and status (and tolerate a token budget: total null).
    a.emit("train-progress", { epoch: 2, total: 4, loss: 1.5 });
    assert.strictEqual(a.$("trBar").style.width, "50%");
    assert.strictEqual(a.$("trStatus").textContent, "epoch 2/4 — loss 1.500000");
    a.emit("train-progress", { epoch: 3, total: null, loss: 1.25 });
    assert.strictEqual(a.$("trStatus").textContent, "epoch 3 — loss 1.250000");
    a.emit("engine-log", "hello from the engine");
    assert.ok(a.$("termOut").textContent.includes("hello from the engine"));
  }

  // Backend errors are shown in the form, not thrown; the button comes back.
  {
    const a = await start({ train_slm: async () => { throw "corpus /data/c.txt is empty"; } });
    a.set("trCorpus", "/data/c.txt"); a.set("trModel", "/m/o.gguf");
    await a.click("trStart");
    assert.strictEqual(a.$("errTrain").textContent, "corpus /data/c.txt is empty");
    assert.strictEqual(a.$("trStatus").textContent, "error");
    assert.strictEqual(a.$("trStart").disabled, false);
    assert.ok(a.$("toasts").children.some((t) => t.textContent.startsWith("Training failed")));
  }
});
