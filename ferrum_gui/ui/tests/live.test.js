// Functional test of the tooltip + estimate wiring (live.js) against the REAL
// index.html structure (parsed into a stub DOM) and a fake Tauri backend.
// Run with: node ui/tests/live.test.js
// The other cases: live_tabs, live_estimate, live_updates and live_safety (.test.js).
"use strict";
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { help, view, Live, HW, build } = require("./live_harness.js");

(async () => {
  // 0. The parameter objects live.js builds from the default form values are the
  // contract with the Rust `JobParams`; src/../tests/ui_contract.rs checks the same
  // file field by field. Regenerate with UPDATE_FIXTURE=1 after changing PARAMS.
  {
    const { doc } = build();
    const current = {};
    for (const id of Object.keys(Live.PARAMS).sort()) {
      current[id] = { kind: help.helpFor(id).kind, params: Live.PARAMS[id](doc) };
    }
    const file = path.join(__dirname, "live_params.fixture.json");
    if (process.env.UPDATE_FIXTURE) fs.writeFileSync(file, JSON.stringify(current, null, 2) + "\n");
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(file, "utf8")), current, "live_params.fixture.json is stale; run UPDATE_FIXTURE=1 node ui/tests/live.test.js");
  }

  // 1. Startup: every control with a help entry gets a tooltip description; hardware line is filled.
  {
    const { doc, live, calls, intervals, estimateCalls } = build();
    await live.start();
    const controls = doc.querySelectorAll("input,textarea,select,button");
    const withHelp = controls.filter((c) => help.helpFor(c.id));
    assert.strictEqual(withHelp.length, controls.length, "every control has help");
    for (const c of withHelp) {
      const d = doc.getElementById(c.getAttribute("aria-describedby"));
      assert.ok(d && d.textContent.length > 40, `#${c.id} has a screen-reader description`);
    }
    // Every other element takes its tip from data-tip; an element with neither gets none.
    const tipped = doc.querySelectorAll("[data-tip]");
    assert.ok(tipped.length >= 100, "found only " + tipped.length);
    const descOf = (el) => doc.getElementById(el.getAttribute("aria-describedby")).textContent;
    for (const el of tipped.filter((e) => !e.hasAttribute("data-tip-live"))) assert.strictEqual(descOf(el), el.getAttribute("data-tip"));
    // #hwLine's tip ends with the line as it is now (refreshed with the hardware).
    const hw = doc.getElementById("hwLine");
    assert.strictEqual(descOf(hw), hw.getAttribute("data-tip") + " Now: " + view.hardwareLine(HW) + ".");
    const bare = doc.createElement("div");
    doc.body.appendChild(bare);
    live.attach(bare);
    assert.strictEqual(bare.getAttribute("aria-describedby"), null);
    assert.strictEqual(doc.getElementById("hwLine").textContent, view.hardwareLine(HW));
    assert.strictEqual(doc.getElementById("hwSystem").textContent, view.hardwareLine(HW));
    assert.ok(doc.getElementById("hwLine").textContent.includes("Test GPU") && /not used by Ferrum/.test(doc.getElementById("hwLine").textContent));
    assert.deepStrictEqual(intervals.map((i) => i.ms), [5000], "hardware polled every 5 s");
    assert.strictEqual(calls[0].cmd, "hardware_info");
    // Visible tab = Datasets: its non-instant buttons were estimated, instant ones were not.
    const kinds = estimateCalls().map((c) => c.args.kind).sort();
    assert.deepStrictEqual(kinds, ["clean_text", "download", "download", "download", "load_file"]);
    assert.ok(!estimateCalls().some((c) => c.args.kind === "instant"));
  }



  console.log("live.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
