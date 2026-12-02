// Functional tests of app.js: the real script, the real index.html (stub DOM),
// a fake Tauri backend. Each test is a user flow: fill the form, click the
// button, check the command that was sent and what the page shows.
// What this CANNOT see (no display here): layout, the real webview, the CSP in
// a running window. The other flows are in app_flows_<topic>.test.js (each runs alone); this file
// runs the ones that capture command arguments again and pins them. Run: node ui/tests/app_flows.test.js
"use strict";
const assert = require("node:assert");
const { settle, start } = require("./app_flows_harness.js");

// The flow files whose sent arguments are pinned below, in the original order.
const CAPTURING = ["train", "datasets", "generate", "evaluate", "gguf", "export", "prepare", "tokenize", "serve"];

// The exact `params` objects each flow sent; pinned to ui/tests/command_params.fixture.json,
// which src/commands.rs-side tests (ipc_tests/) deserialize into the Rust types.
const captured = {};

(async () => {
  // ── Tabs ────────────────────────────────────────────────────────────────
  {
    const a = await start();
    await a.click("tab-train");
    assert.ok(a.$("panel-train").classList.contains("active") && !a.$("panel-datasets").classList.contains("active"));
    assert.ok(a.$("tab-train").classList.contains("active") && !a.$("tab-datasets").classList.contains("active"));
    await a.click("tab-capable");
    assert.ok(a.$("panel-capable").classList.contains("active") && !a.$("panel-train").classList.contains("active"));
  }

  // ── Plain browser (no Tauri) ────────────────────────────────────────────
  {
    const a = await start({}, { tauri: false });
    assert.ok(!a.$("webBanner").classList.contains("hidden"));
    a.set("trCorpus", "/c.txt"); a.set("trModel", "/m.gguf");
    await a.click("trStart");
    assert.ok(a.$("errTrain").textContent.includes("Not running inside the Tauri runtime"));
    assert.strictEqual(a.$("trStart").disabled, false);
  }

  // ── Beginner / Expert mode, presets, log toggle & guided CTAs ───────────
  {
    const a = await start();
    // Default mode is beginner, with collapsed terminal log
    assert.strictEqual(a.doc.body.getAttribute("data-mode"), "beginner");
    assert.ok(a.$("terminal").classList.contains("collapsed"));
    await a.click("btnToggleLog");
    assert.ok(!a.$("terminal").classList.contains("collapsed"));
    await a.click("btnToggleLog");
    assert.ok(a.$("terminal").classList.contains("collapsed"));

    // Switch to expert mode via #uiMode
    a.$("uiMode").value = "expert";
    a.$("uiMode").dispatch("change");
    assert.strictEqual(a.doc.body.getAttribute("data-mode"), "expert");
    assert.ok(!a.$("terminal").classList.contains("collapsed"));

    // Dataset -> Train CTA
    a.set("dsOut", "/data/clean.txt");
    await a.click("btnGoTrain");
    assert.ok(a.$("panel-train").classList.contains("active"));
    assert.strictEqual(a.$("trCorpus").value, "/data/clean.txt");

    // Preset selector on Train tab
    a.$("trPreset").value = "small";
    a.$("trPreset").dispatch("change");
    await settle(6);
    assert.strictEqual(a.$("trEmbed").value, "128");
    assert.strictEqual(a.$("trContext").value, "128");
    a.$("trPreset").value = "custom";
    a.$("trPreset").dispatch("change");

    // Train -> Generate & Evaluate CTAs
    a.set("trModel", "/models/my.gguf");
    await a.click("btnGoGenerate");
    assert.ok(a.$("panel-generate").classList.contains("active"));
    assert.strictEqual(a.$("genModel").value, "/models/my.gguf");
    await a.click("tab-train");
    await a.click("btnGoEvaluate");
    assert.ok(a.$("panel-evaluate").classList.contains("active"));
    assert.strictEqual(a.$("evModel").value, "/models/my.gguf");
  }

  for (const t of CAPTURING) await require(`./app_flows_${t}.test.js`)(captured);

  // Pin the captured arguments to the fixture the Rust tests read.
  {
    const file = require("node:path").join(__dirname, "command_params.fixture.json");
    const sorted = Object.fromEntries(Object.keys(captured).sort().map((k) => [k, captured[k]]));
    assert.strictEqual(Object.keys(sorted).length, 12, "every flow captured its arguments");
    if (process.env.UPDATE_FIXTURE) require("node:fs").writeFileSync(file, JSON.stringify(sorted, null, 2) + "\n");
    assert.deepStrictEqual(JSON.parse(require("node:fs").readFileSync(file, "utf8")), sorted, "command_params.fixture.json is stale; run UPDATE_FIXTURE=1 node ui/tests/app_flows.test.js");
  }

  console.log("app_flows.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
