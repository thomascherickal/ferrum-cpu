// live.js on the real page: button tooltips with an estimate, and re-estimating after a change.
// Run with: node ui/tests/live_estimate.test.js
"use strict";
const assert = require("node:assert");
const { tooltip, build, bubbleOf, gotoTab, show } = require("./live_harness.js");

(async () => {
  // 2. A button tooltip says what it does AND an estimate; fields only help text.
  {
    const { doc, live, flushTimers, estimateCalls, calls } = build();
    await live.start();
    doc.getElementById("tab-train").dispatch("click");
    // app.js's own tab handler switches the panel; emulate it.
    doc.getElementById("panel-datasets").classList.remove("active");
    doc.getElementById("panel-train").classList.add("active");
    await flushTimers();
    const train = estimateCalls().filter((c) => c.args.kind === "train");
    assert.strictEqual(train.length, 1);
    assert.deepStrictEqual(train[0].args.params, {
      corpusPath: "", tokenizerPath: "", contextLen: 16, embedDim: 32, numHeads: 4, numBlocks: 2, hiddenDim: 64, epochs: 100, batchSize: 16,
      vocabSize: 512, threads: 0, windowStride: 0, maxTokens: 0, valFraction: 0,
    });
    let text = show(doc, live, "trStart");
    assert.ok(text.startsWith("Train"), text);
    assert.ok(text.includes("What it does: Trains a new transformer"), text);
    assert.ok(text.includes("Estimated time: about 3 h on your 8 CPU threads"), text); // 10000 s
    assert.ok(text.includes("(likely"), text);
    assert.ok(text.includes("11.2 GB free RAM; GPU detected but not used by Ferrum"), text);
    assert.ok(text.includes("Memory: needs about 450 MB RAM (you have 11.2 GB free)."), text);
    assert.ok(!text.includes("New to AI?"), text); // unset mode = Advanced view
    // The estimate comes right after "What it does".
    assert.ok(text.indexOf("What it does") < text.indexOf("Estimated time"));
    // A field shows help text only, no estimate.
    text = show(doc, live, "trEpochs");
    assert.ok(text.includes("What it is:") && !text.includes("Estimated time"), text);
    // An instant button.
    text = show(doc, live, "termClear");
    assert.ok(text.includes("Estimated time: instant"), text);
    assert.strictEqual(calls.filter((c) => c.args && c.args.kind === "instant").length, 0);
  }

  // 3. Changing a field re-estimates after a debounce and refreshes the open tooltip.
  {
    const { doc, live, flushTimers, pending, estimateCalls, state } = build();
    await live.start();
    gotoTab(doc, "train");
    await flushTimers();
    const before = estimateCalls().length;
    let text = show(doc, live, "trStart");
    assert.ok(text.includes("about 3 h"), text);
    const epochs = doc.getElementById("trEpochs");
    for (const v of ["2", "20", "200"]) { epochs.value = v; epochs.dispatch("input"); }
    assert.strictEqual(pending().length, 1, "rapid edits collapse into one pending estimate");
    assert.strictEqual(pending()[0].ms, 300);
    assert.strictEqual(estimateCalls().length, before, "nothing is sent before the debounce fires");
    await flushTimers();
    assert.strictEqual(estimateCalls().length, before + 2, "the Train panel has two estimated buttons: Tokenize corpus and Train");
    assert.strictEqual(estimateCalls().pop().args.params.epochs, 200);
    text = bubbleOf(doc).textContent;
    assert.ok(text.includes("about 5.5 h"), "open tooltip shows the new estimate: " + text); // 20000 s
    // change events (selects, checkboxes) also schedule.
    doc.getElementById("trQat").dispatch("change");
    assert.strictEqual(pending().length, 1);
    // Blank / garbage numbers never become NaN or null.
    epochs.value = ""; doc.getElementById("trLr").value = "abc"; doc.getElementById("trTokens").value = "5e7";
    await flushTimers();
    const p = estimateCalls().pop().args.params;
    assert.strictEqual(p.epochs, 0);
    assert.strictEqual(p.maxTokens, 50000000);
    assert.ok(!JSON.stringify(p).includes("null") && !JSON.stringify(p).includes("NaN"));
    assert.ok(state);
  }

  console.log("live_estimate.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
