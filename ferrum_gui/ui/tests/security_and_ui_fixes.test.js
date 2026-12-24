// Regression tests for UI shell, mode presets, GGUF seed validation, and browser-mode startup.
// Run with: node ui/tests/security_and_ui_fixes.test.js
"use strict";
const assert = require("node:assert");
const { loadApp, settle } = require("./testapp.js");
const { applyPreset } = require("../core/mode_presets.js");

(async () => {
  // 1. applyPreset dispatches a real Event("input") when dispatchEvent is available.
  {
    const fired = [];
    const el = { value: "", dispatchEvent(e) { fired.push({ type: e.type, bubbles: e.bubbles }); } };
    const doc = { getElementById: (id) => (id === "trContext" ? el : null) };
    assert.strictEqual(applyPreset(doc, "tiny"), true);
    assert.strictEqual(el.value, "64");
    assert.deepStrictEqual(fired, [{ type: "input", bubbles: true }]);
  }

  // 2. Shell keyboard navigation skips .adv-only tabs in Beginner mode, visits them in Expert mode.
  {
    const app = loadApp({ backend: async () => [], dialogs: { open: "/picked/corpus.txt" } });
    await settle(6);
    const $ = (id) => app.doc.getElementById(id);
    const press = (id, key) => $(id).dispatch("keydown", { key, preventDefault() {} });
    assert.strictEqual(app.doc.body.dataset.mode, "beginner");
    press("tab-datasets", "ArrowRight");
    assert.strictEqual(app.doc.activeElement, $("tab-train"), "skips adv-only Prepare");
    press("tab-train", "ArrowLeft");
    assert.strictEqual(app.doc.activeElement, $("tab-datasets"), "skips adv-only Prepare backwards");
    $("uiMode").value = "expert";
    $("uiMode").dispatch("change");
    press("tab-datasets", "ArrowRight");
    assert.strictEqual(app.doc.activeElement, $("tab-prepare"), "visits Prepare in Expert mode");

    // 3. Browse dispatches input on the target field.
    let inputs = 0;
    $("dsFile").addEventListener("input", () => { inputs += 1; });
    $("dsFileBrowse").dispatch("click");
    await settle(6);
    assert.strictEqual($("dsFile").value, "/picked/corpus.txt");
    assert.strictEqual(inputs, 1);
  }

  // 4. GGUF tab rejects negative or non-integer ggSeed before invoking run_gguf.
  {
    const app = loadApp({ backend: async () => ({}) });
    await settle(6);
    const $ = (id) => app.doc.getElementById(id);
    $("ggPath").value = "/m.gguf";
    $("ggPrompt").value = "hello";
    for (const bad of ["-1", "abc"]) {
      $("ggSeed").value = bad;
      $("ggRun").dispatch("click");
      await settle(4);
      assert.ok($("errGguf").textContent.includes("Seed must be an integer"), bad);
    }
    assert.strictEqual(app.calls.filter((c) => c.cmd === "run_gguf").length, 0);
  }

  // 5. Plain browser mode (hasTauri=false) skips loadCatalog on startup.
  {
    const app = loadApp({ tauri: false });
    await settle(6);
    assert.strictEqual(app.doc.getElementById("errDsCatalog").textContent, "");
  }

  console.log("security_and_ui_fixes.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
