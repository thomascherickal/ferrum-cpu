// The accessibility behaviour wired into the real page (see a11y.test.js for a11y.js itself).
// Run with: node ui/tests/a11y_page.test.js
"use strict";
const assert = require("node:assert");
const { loadApp, settle } = require("./testapp.js");
const { backend } = require("./a11y_harness.js");

(async () => {
  const app = loadApp({ backend });
  await settle(8);
  const $ = (id) => app.doc.getElementById(id);
  const tabs = app.doc.querySelectorAll(".tab");
  const state = () => tabs.map((t) => `${t.getAttribute("aria-selected")}/${t.getAttribute("tabindex")}`);

  // Tab bar: clicking moves aria-selected and the roving tabindex with the visible state.
  assert.strictEqual(state()[0], "true/0");
  $("tab-models").dispatch("click");
  assert.strictEqual($("tab-models").getAttribute("aria-selected"), "true");
  assert.strictEqual($("tab-models").getAttribute("tabindex"), "0");
  assert.strictEqual(state().filter((s) => s === "true/0").length, 1);
  assert.strictEqual(state().filter((s) => s === "false/-1").length, tabs.length - 1);
  assert.ok($("panel-models").classList.contains("active") && !$("panel-datasets").classList.contains("active"));

  // Arrow keys focus and activate the neighbour; Home/End jump; others do nothing.
  const press = (id, key) => { const e = $(id).dispatch("keydown", { key, preventDefault() { this.stopped = true; } }); return e; };
  let e = press("tab-models", "ArrowRight");
  assert.ok(e.stopped);
  assert.strictEqual(app.doc.activeElement, $("tab-gguf"));
  assert.ok($("panel-gguf").classList.contains("active"));
  assert.strictEqual($("tab-gguf").getAttribute("aria-selected"), "true");
  press("tab-gguf", "End");
  assert.strictEqual(app.doc.activeElement, $("tab-capable"));
  press("tab-capable", "ArrowRight"); // wraps
  assert.strictEqual(app.doc.activeElement, $("tab-datasets"));
  press("tab-datasets", "ArrowLeft"); // wraps back
  assert.strictEqual(app.doc.activeElement, $("tab-capable"));
  press("tab-capable", "Home");
  assert.strictEqual(app.doc.activeElement, $("tab-datasets"));
  e = press("tab-datasets", "x");
  assert.ok(!e.stopped);
  // Moving to Train by key also runs the Train tab's own click listener (the pre-flight).
  const before = app.calls.filter((c) => c.cmd === "preflight_train").length;
  $("tab-prepare").focus();
  press("tab-prepare", "ArrowRight");
  await new Promise((r) => setTimeout(r, 400));
  assert.ok(app.calls.filter((c) => c.cmd === "preflight_train").length > before, "pre-flight did not follow a keyboard tab switch");

  // Toasts: an error is announced at once; the others rely on the polite container.
  $("dsLoadFile").dispatch("click"); // empty path -> inline error (a role=alert line), no toast
  await settle();
  assert.ok(/File path is required/.test($("errDsSource").textContent));
  $("miInspect").dispatch("click"); // empty -> inline error only
  $("ggRun").dispatch("click"); await settle(); // validation error only
  $("miPath").value = "/m.gguf";
  $("miInspect").dispatch("click"); await settle(); // model_info has no fake -> error toast
  const toast = $("toasts").children[$("toasts").children.length - 1];
  assert.ok(toast.classList.contains("err"));
  assert.strictEqual(toast.getAttribute("role"), "alert");

  // Progress bars: the width and aria-valuenow move together (system monitor bars here).
  await settle(8);
  assert.strictEqual($("sysCpuBar").style.width, "12.5%");
  assert.strictEqual($("sysCpuBar").parentNode.getAttribute("aria-valuenow"), "13");
  assert.strictEqual($("sysMemBar").parentNode.getAttribute("aria-valuenow"), "40");

  // The connection dot: filled and spoken when connected.
  assert.strictEqual($("connDot").textContent, "●");
  assert.strictEqual($("connDot").getAttribute("aria-label"), "Backend connected");
  const plain = loadApp({ tauri: false });
  await settle(6);
  const dot = plain.doc.getElementById("connDot");
  assert.strictEqual(dot.textContent, "○");
  assert.ok(/not connected/.test(dot.getAttribute("aria-label")));

  // Dialogs open through the page's own wiring: the Capable report, then the over-budget
  // warning. Esc closes each and focus goes back to the button that opened it.
  $("capCheck").focus();
  $("capCheck").dispatch("click"); await settle(6);
  assert.ok($("capDialog").open);
  $("capDialogClose").focus();
  $("capDialog").dispatch("keydown", { key: "Escape", preventDefault() {} });
  assert.ok(!$("capDialog").open);
  assert.strictEqual(app.doc.activeElement, $("capCheck"));

  $("ggPath").value = "/g.gguf"; $("ggPrompt").value = "hi";
  $("ggRun").focus();
  $("ggRun").dispatch("click"); await settle(6);
  assert.ok($("ggWarnDialog").open);
  $("ggWarnProceed").focus();
  $("ggWarnDialog").dispatch("keydown", { key: "Tab", shiftKey: false, preventDefault() {} }); // last -> first
  assert.strictEqual(app.doc.activeElement, $("ggWarnCancel"));
  $("ggWarnDialog").dispatch("keydown", { key: "Escape", preventDefault() {} });
  assert.ok(!$("ggWarnDialog").open);
  assert.strictEqual(app.doc.activeElement, $("ggRun"));
  await settle();
  assert.strictEqual($("ggStatus").textContent, "cancelled"); // Esc means "do not proceed"
  console.log("a11y_page.test.js: all assertions passed");
  console.log("a11y.test.js: all assertions passed");
})().catch((err) => { console.error(err); process.exit(1); });
