// Error and edge paths of the tab scripts that app_flows.test.js does not reach: a failing
// backend call per tab, the non-streaming Generate result, fmtParams below 1000, and testdom's
// attribute selectors (the Export and GGUF Inspect paths: error_paths_export.test.js).
// Run: node ui/tests/error_paths.test.js
"use strict";
const assert = require("node:assert");
const { fmtParams } = require("../core/common.js");
const { documentFromHtml } = require("./testdom.js");
const { start, fail } = require("./error_paths_harness.js");

(async () => {
  assert.strictEqual(fmtParams(7), "7");

  // A failing backend command shows the error, the "error" status and re-enables the button.
  {
    const a = await start({ evaluate_slm: fail("eval down") });
    a.set("evModel", "/m.gguf"); a.set("evText", "t");
    await a.click("evRun");
    assert.strictEqual(a.$("evStatus").textContent, "error");
    assert.ok(a.$("errEval").textContent.includes("eval down"));
    assert.ok(!a.$("evRun").disabled);
  }
  {
    const a = await start({ finetune_gguf: fail("ft down") });
    a.set("ftPath", "/g.gguf"); a.set("ftCorpus", "/c.txt"); a.set("ftOut", "/o.flck");
    await a.click("ftRun");
    assert.strictEqual(a.$("ftStatus").textContent, "error");
    assert.ok(a.$("errFt").textContent.includes("ft down"));
  }
  {
    const a = await start({ generate_slm: fail("gen down") });
    a.set("genModel", "/m.gguf");
    await a.click("genStart");
    assert.strictEqual(a.$("genStatus").textContent, "error");
    assert.ok(a.$("errGen").textContent.includes("gen down"));
    assert.ok(!a.$("genStart").disabled);
  }
  {
    // Not streaming: the returned text is the output.
    const a = await start({ generate_slm: async () => "whole text" });
    a.set("genModel", "/m.gguf");
    a.$("genStream").checked = false;
    await a.click("genStart");
    assert.strictEqual(a.$("genOut").textContent, "whole text");
    assert.strictEqual(a.$("genStatus").textContent, "done (10 chars)");
  }
  {
    // Stopping the server fails: the error is shown and the status is polled again.
    const a = await start({ serve_start: async () => ({ running: true, url: "http://127.0.0.1:1", requests: 0, modelPath: "/m.gguf", hasToken: false, curl: "curl" }),
      serve_status: async () => ({ running: true, url: "http://127.0.0.1:1", requests: 0, modelPath: "/m.gguf", hasToken: false, curl: "curl" }), serve_stop: fail("stop down") });
    a.set("svModel", "/m.gguf");
    await a.click("svStart");
    await a.click("svStop");
    assert.strictEqual(a.$("svStatus").textContent, "error");
    assert.ok(a.$("errServe").textContent.includes("stop down"));
    assert.ok(!a.$("svStop").disabled);
  }

  // testdom: attribute selectors, with and without a value; unsupported selectors throw.
  {
    const d = documentFromHtml('<div><a data-x="1" id="p">a</a><a id="q">b</a></div>');
    assert.strictEqual(d.querySelectorAll("a[data-x]").length, 1);
    assert.strictEqual(d.querySelectorAll('a[data-x="1"]').length, 1);
    assert.strictEqual(d.querySelectorAll('a[data-x="2"]').length, 0);
    assert.strictEqual(d.querySelectorAll("a[href]").length, 0);
  }
  console.log("error_paths.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
