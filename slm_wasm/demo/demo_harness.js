// Test harness for demo_run.test.js: runs the real demo.js in a vm against a stub page and Worker.
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const js = fs.readFileSync(path.join(__dirname, "demo.js"), "utf8");

// Run demo.js itself (absolute filename, so coverage is attributed to it) against a stub page.
function page(search, fetchImpl) {
  const els = {};
  const el = (id) => (els[id] ||= {
    id, textContent: "", value: "", hidden: false, disabled: false, dataset: {}, files: [],
    classList: { add(c) { this.c = c; }, remove() { this.c = null; } },
  });
  for (const [k, v] of Object.entries({ "max-tokens": "5.9", temperature: "0.5", "top-k": "3", "top-p": "1", seed: "7", prompt: "hi" })) el(k).value = v;
  const worker = { sent: [], postMessage(m) { this.sent.push(m); } };
  const ctx = {
    document: { getElementById: el }, Worker: function () { return worker; },
    URLSearchParams, location: { search }, performance, fetch: fetchImpl, Number, Math, JSON, Error, Promise,
    // Globals a browser page has; a demo.js that starts using them must not hit a ReferenceError.
    console, setTimeout, clearTimeout,
  };
  vm.runInNewContext(js, ctx, { filename: path.join(__dirname, "demo.js") });
  return { el, worker };
}
// A macrotask: every promise callback queued by the page (fetch, then, arrayBuffer) is a
// microtask and has run before it, so the ?model= results below do not depend on timing.
const flush = () => new Promise((r) => setImmediate(r));

module.exports = { page, flush };
