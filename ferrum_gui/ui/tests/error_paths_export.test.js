// Error and edge paths of the Export tab (Inspect, its failure, the size gate on Inspect and
// Export) and of the GGUF tab's Inspect warning. Run: node ui/tests/error_paths_export.test.js
"use strict";
const assert = require("node:assert");
const { settle } = require("./testapp.js");
const { BIG, REPORT, start, fail } = require("./error_paths_harness.js");

(async () => {
  // Export tab: Inspect (needs a path; failure; runnable / not), the size gate on Inspect and Export.
  {
    let info = { ...BIG, paramCount: 1000 };
    const a = await start({ gguf_info: async () => info, export_gguf: async () => ({ outPath: "/o", bytes: 1, seconds: 1, tensorSummary: "t" }), capability_report: async () => REPORT });
    await a.click("tab-export");
    await a.click("exInspect");
    assert.ok(a.$("errExport").textContent.includes("Source GGUF is required"));
    a.set("exPath", "/g.gguf");
    await a.click("exInspect");
    assert.ok(a.$("exInfo").innerHTML.includes("llama"));
    assert.strictEqual(a.$("exStatus").textContent, "");
    info = { ...info, runnable: false };
    await a.click("exInspect");
    // With the Capable bounds known, an oversized model asks before inspect (advisory) and export.
    await a.click("capCheck");
    info = { ...BIG };
    await a.click("exInspect");
    assert.ok(a.$("ggWarnDialog").open, "advisory dialog on Inspect");
    await a.click("ggWarnProceed");
    a.set("exOut", "/o.gguf");
    a.$("exExport").dispatch("click"); await settle(6);
    assert.ok(a.$("ggWarnDialog").open, "gate on Export");
    await a.click("ggWarnCancel");
    assert.strictEqual(a.$("exStatus").textContent, "cancelled");
    assert.strictEqual(a.calls.filter((c) => c === "export_gguf").length, 0);
    // Proceeding exports; a failing inspect inside the gate is swallowed and the export runs.
    a.$("exExport").dispatch("click"); await settle(6);
    await a.click("ggWarnProceed");
    assert.strictEqual(a.calls.filter((c) => c === "export_gguf").length, 1);
    info = null;
    const gi = a.calls.length;
    a.$("exExport").dispatch("click"); await settle(6);
    assert.strictEqual(a.calls.slice(gi).filter((c) => c === "export_gguf").length, 1);
  }
  {
    const a = await start({ gguf_info: fail("no such file") });
    a.set("exPath", "/g.gguf");
    await a.click("exInspect");
    assert.strictEqual(a.$("exStatus").textContent, "error");
    assert.ok(a.$("errExport").textContent.includes("no such file"));
  }
  {
    const a = await start({ export_gguf: fail("export down") });
    a.set("exPath", "/g.gguf"); a.set("exOut", "/o.gguf");
    await a.click("exExport");
    assert.strictEqual(a.$("exStatus").textContent, "error");
    assert.ok(a.$("errExport").textContent.includes("export down"));
  }

  // The GGUF tab's Inspect also warns once the Capable bounds are known.
  {
    const a = await start({ gguf_info: async () => BIG, capability_report: async () => REPORT });
    await a.click("capCheck");
    a.set("ggPath", "/g.gguf");
    await a.click("ggInspect");
    assert.ok(a.$("ggWarnDialog").open);
    await a.click("ggWarnProceed");
  }
  console.log("error_paths_export.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
