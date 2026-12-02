// live.js on the real page: the Prepare, Export and Train tabs' estimate requests.
// Run with: node ui/tests/live_tabs.test.js
"use strict";
const assert = require("node:assert");
const { build, gotoTab, show } = require("./live_harness.js");

(async () => {
  // 1b. The Prepare tab: its button asks for a "prepare" estimate with the input list (one path per
  // line, blanks dropped) and the output folder, and re-asks when the list changes.
  {
    const { doc, live, flushTimers, estimateCalls } = build();
    await live.start();
    gotoTab(doc, "prepare");
    await flushTimers();
    const first = estimateCalls().filter((c) => c.args.kind === "prepare");
    assert.strictEqual(first.length, 1);
    assert.deepStrictEqual(first[0].args.params, { inputPaths: [], outDir: "" });
    doc.getElementById("dpInputs").value = "/data/a.txt\n\n  /data/dir \n";
    doc.getElementById("dpOut").value = "/out";
    doc.getElementById("dpInputs").dispatch("input");
    await flushTimers();
    const last = estimateCalls().filter((c) => c.args.kind === "prepare").pop();
    assert.deepStrictEqual(last.args.params, { inputPaths: ["/data/a.txt", "/data/dir"], outDir: "/out" });
    const text = show(doc, live, "dpRun");
    assert.ok(text.startsWith("Prepare") && text.includes("Estimated time: about"), text);
    // The Stop and "use the splits" buttons are instant: no estimate is requested for them.
    assert.ok(!estimateCalls().some((c) => c.args.kind === "instant"));
  }

  // 1c. The Export tab's run-it-in buttons: one request per button, with the target in the parameters;
  // the preview and the Stop button cost nothing to ask for.
  {
    const { doc, live, flushTimers, estimateCalls } = build();
    await live.start();
    gotoTab(doc, "export");
    doc.getElementById("rxPath").value = "/m/m.gguf";
    doc.getElementById("rxPath").dispatch("input");
    await flushTimers();
    const by = (kind) => estimateCalls().filter((c) => c.args.kind === kind).map((c) => c.args.params);
    assert.deepStrictEqual(by("runtime_export").slice(-3), [
      { modelPath: "/m/m.gguf", target: "ollama" }, { modelPath: "/m/m.gguf", target: "lmstudio" }, { modelPath: "/m/m.gguf", target: "modelfile" },
    ]);
    assert.deepStrictEqual(by("model_info").slice(-1), [{ modelPath: "/m/m.gguf" }]);
    assert.ok(show(doc, live, "rxOllama").includes("Estimated time: about"));
    assert.ok(show(doc, live, "rxCancel").includes("Estimated time: instant"));
  }

  // 1d. The Train tab's Tokenize corpus button asks for a "tokenize" estimate with its input and
  // output, and the Train button also sends the tokenizer field.
  {
    const { doc, live, flushTimers, estimateCalls } = build();
    await live.start();
    gotoTab(doc, "train");
    doc.getElementById("tkInput").value = "/data/corpus";
    doc.getElementById("tkOut").value = "/data/c.tok.gguf";
    doc.getElementById("trTokenizer").value = "/data/tok.gguf";
    doc.getElementById("tkInput").dispatch("input");
    await flushTimers();
    const tk = estimateCalls().filter((c) => c.args.kind === "tokenize").pop();
    assert.deepStrictEqual(tk.args.params, { inputPaths: ["/data/corpus"], outDir: "/data/c.tok.gguf" });
    assert.strictEqual(estimateCalls().filter((c) => c.args.kind === "train").pop().args.params.tokenizerPath, "/data/tok.gguf");
    assert.ok(show(doc, live, "tkRun").includes("Estimated time: about"));
    assert.ok(show(doc, live, "tkCancel").includes("Estimated time: instant"));
  }

  console.log("live_tabs.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
