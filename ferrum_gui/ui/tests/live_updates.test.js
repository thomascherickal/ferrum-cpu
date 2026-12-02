// live.js on the real page: hardware changes, failures, and an older response that comes late.
// Run with: node ui/tests/live_updates.test.js
"use strict";
const assert = require("node:assert");
const { HW, settle, build, bubbleOf, gotoTab, show } = require("./live_harness.js");

(async () => {
  // 4. Hardware changes: the line and the tooltips follow free RAM; small wobbles do not re-estimate.
  {
    const { doc, live, state, estimateCalls, intervals, flushTimers } = build();
    await live.start();
    gotoTab(doc, "train");
    await flushTimers();
    let n = estimateCalls().length;
    show(doc, live, "trStart");
    state.hw = { ...HW, ramAvailableMb: 11468 + 20 }; // +0.17%: ignored
    await intervals[0].f(); await settle();
    assert.strictEqual(estimateCalls().length, n, "no re-estimate for a tiny RAM change");
    state.hw = { ...HW, ramAvailableMb: 2048, gpus: [] }; // big drop, GPU gone
    await intervals[0].f(); await settle();
    assert.ok(estimateCalls().length > n, "re-estimate after a real change");
    assert.ok(doc.getElementById("hwLine").textContent.includes("2.0 GB free"), doc.getElementById("hwLine").textContent);
    assert.ok(doc.getElementById("hwLine").textContent.includes("no GPU detected"));
    const text = bubbleOf(doc).textContent;
    assert.ok(text.includes("2.0 GB free RAM; GPU not used"), text);
  }

  // 5. Failures are shown, not swallowed or thrown.
  {
    const { doc, live, state, flushTimers } = build();
    state.fail = "hardware_info"; state.failMsg = "no backend";
    await live.start();
    assert.strictEqual(doc.getElementById("hwLine").textContent, "Hardware unavailable (no backend)");
    state.fail = "estimate_job"; state.failMsg = "disk on fire";
    doc.getElementById("panel-datasets").classList.remove("active");
    doc.getElementById("panel-train").classList.add("active");
    await flushTimers(); // tab switch not clicked; trigger explicitly
    await live.estimateVisible();
    assert.ok(show(doc, live, "trStart").includes("Estimated time: not available (disk on fire)"));
  }

  // 6. An older, slower response never overwrites a newer one.
  {
    const slow = [];
    const { doc, live, state, estimateCalls } = build();
    state.estimate = (args) => (args.kind !== "train" ? { kind: args.kind, seconds: 1, notes: [], threadsUsed: 1 }
      : new Promise((res) => slow.push(() => res({ kind: args.kind, seconds: 10 * (args.params.epochs || 1), notes: [], threadsUsed: 1 }))));
    doc.getElementById("panel-datasets").classList.remove("active");
    doc.getElementById("panel-train").classList.add("active");
    const started = live.start(); // blocks on the first (slow) estimate
    await settle();
    assert.strictEqual(slow.length, 1, "train request #1 is in flight");
    doc.getElementById("trEpochs").value = "5";
    const second = live.estimateVisible();
    await settle();
    assert.strictEqual(slow.length, 2);
    slow[1](); // the newest request answers first...
    await settle();
    slow[0](); // ...then the stale one
    await Promise.all([started, second]);
    assert.strictEqual(estimateCalls().filter((c) => c.args.kind === "train").length, 2);
    const text = show(doc, live, "trStart");
    assert.ok(text.includes("about 50 seconds"), text); // epochs 5 -> 50 s, not the stale 1000 s
  }

  console.log("live_updates.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
