// app.js flows: the Serve tab: a refused start, and a server already running at load. Run with: node ui/tests/app_flows_serve_errors.test.js
"use strict";
const assert = require("node:assert");
const { start, hidden, part } = require("./app_flows_harness.js");

part(module, "app_flows_serve_errors.test.js", async () => {
  // ── Serve tab: a refused start, a server running at load ──
  {
    // A refused start shows the structured error and leaves the form usable.
    const a = await start({ serve_start: async () => { throw { code: "busy", message: "a model server is already running", hint: "Stop it first." }; } });
    a.set("svModel", "/m/m.gguf");
    await a.click("svStart");
    assert.strictEqual(a.$("errServe").textContent, "a model server is already running");
    assert.strictEqual(a.$("svStatus").textContent, "error");
    assert.ok(!a.$("svStart").disabled && a.$("svRunning").classList.contains("hidden"));
    // A server that was already running when the page loaded is shown.
    const b = await start({ serve_status: async () => ({ running: true, url: "http://127.0.0.1:8080", requests: 3, auth: true }) });
    assert.strictEqual(b.$("svUrl").textContent, "http://127.0.0.1:8080");
    assert.strictEqual(b.$("svRequests").textContent, "3");
    assert.ok(b.$("svStart").disabled && !b.$("svStop").classList.contains("hidden"));
  }
});
