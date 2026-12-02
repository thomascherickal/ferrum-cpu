// How the page shows a structured error ({ code, message, hint }); errors.js itself is in
// errors.test.js. Stub DOM and a stand-in clipboard. Run with: node ui/tests/errors_page.test.js
"use strict";
const assert = require("node:assert");
const { loadApp, settle } = require("./testapp.js");
const { LONG, errorsPage } = require("./errors_harness.js");

(async () => {
  // ── The page ──
  let release = null;
  let written = null;
  const { app, backend } = await errorsPage({ onRun: (r) => { release = r; }, onWrite: (s) => { written = s; } });
  const $ = (id) => app.doc.getElementById(id);
  const more = (id) => $(id).nextSibling;
  const btn = (box, label) => box.children.find((c) => c.tagName === "BUTTON" && c.textContent === label);

  // A structured error: message in the line, hint beneath, Copy details next to it.
  $("ggPath").value = "/g.gguf";
  $("ggInspect").dispatch("click"); await settle(6);
  assert.strictEqual($("errGguf").textContent, "cannot open /g.gguf: bad magic");
  const box = more("errGguf");
  assert.ok(box.classList.contains("errmore") && !box.classList.contains("hidden"));
  assert.strictEqual(box.children[0].textContent, "The file may be damaged.");
  assert.ok(btn(box, "Show full message").classList.contains("hidden"), "a short message needs no expander");
  btn(box, "Copy details").dispatch("click"); await settle(6);
  assert.ok(/^Ferrum SLM Studio error\ncode: model\nmessage: cannot open \/g.gguf: bad magic\nhint: The file may be damaged\.\ntime: /.test(written), written);
  assert.ok(Array.from($("toasts").children).some((t) => t.textContent === "Error details copied"));
  // The error toast carries the message only (no "[object Object]").
  assert.ok(Array.from($("toasts").children).some((t) => t.classList.contains("err") && t.textContent === "Inspect failed: cannot open /g.gguf: bad magic"));

  // Clearing the line (a new attempt) hides the companion and empties the hint.
  $("ggPath").value = "";
  $("ggInspect").dispatch("click"); await settle(4);
  assert.strictEqual($("errGguf").textContent, "GGUF file is required");
  assert.strictEqual(box.children[0].textContent, "", "a plain Error has no hint");

  // A long message: cut with an ellipsis, the rest behind "Show full message".
  $("miPath").value = "/m.bin";
  $("miInspect").dispatch("click"); await settle(6);
  const mbox = more("errModel");
  assert.strictEqual($("errModel").textContent, "x".repeat(300) + "…");
  const expand = btn(mbox, "Show full message");
  assert.ok(!expand.classList.contains("hidden"));
  expand.dispatch("click");
  assert.strictEqual($("errModel").textContent, LONG);
  assert.strictEqual(expand.textContent, "Show less");
  expand.dispatch("click");
  assert.strictEqual($("errModel").textContent.length, 301);
  // The toast is cut too.
  const errToasts = Array.from($("toasts").children).filter((t) => t.classList.contains("err"));
  assert.ok(errToasts.some((t) => t.textContent.length <= 241 && t.textContent.endsWith("…")));
  // A toast leaves when its timer fires: 15 s for an error, 5 s for the rest.
  assert.deepStrictEqual([...new Set(app.timeouts.map((t) => t.ms))].sort((x, y) => x - y), [5000, 15000]);
  const before = $("toasts").children.length;
  app.timeouts.forEach((t) => t.f());
  assert.strictEqual($("toasts").children.length, before - app.timeouts.length);

  // Copy falls back when the clipboard API is missing, and says so when nothing works.
  const bare = loadApp({ backend, navigator: undefined });
  await settle(8);
  bare.doc.execCommand = () => false;
  const b$ = (id) => bare.doc.getElementById(id);
  b$("miPath").value = "/m.bin";
  b$("miInspect").dispatch("click"); await settle(6);
  const bb = b$("errModel").nextSibling.children.find((c) => c.textContent === "Copy details");
  bb.dispatch("click"); await settle(6);
  assert.ok(Array.from(b$("toasts").children).some((t) => t.classList.contains("err") && /Could not copy/.test(t.textContent)));

  // A plain string from Tauri itself is shown as is, with no hint.
  $("capCheck").dispatch("click"); await settle(6);
  assert.strictEqual($("capStatus").textContent, "error");
  assert.ok(Array.from($("toasts").children).some((t) => t.textContent === "Capability check failed: plain string from Tauri"));

  // The busy spinner shows while run_gguf runs and goes away with the error.
  $("ggPath").value = "/g.gguf"; $("ggPrompt").value = "hi";
  assert.ok($("ggSpin").classList.contains("hidden"));
  $("ggRun").dispatch("click"); await settle(6);
  assert.ok(!$("ggSpin").classList.contains("hidden"), "spinner while the model loads and runs");
  assert.ok($("ggRun").disabled);
  release(); await settle(8);
  assert.ok($("ggSpin").classList.contains("hidden"));
  assert.strictEqual(app.doc.getElementById("errGguf").textContent, "estimated resident memory (3 GB) exceeds 90% of available (2 GB)");
  assert.strictEqual(more("errGguf").children[0].textContent, "Pick a smaller model.");

  // The Capable check shows a spinner too.
  assert.ok($("capSpin").classList.contains("hidden"));
  console.log("errors_page.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
