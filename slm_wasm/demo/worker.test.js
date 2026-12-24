// Node test (no dependencies): the worker's message protocol against a fake `Slm`.
// Run: node slm_wasm/demo/worker.test.js
"use strict";
const assert = require("assert");
const { fakeSlm, boot } = require("./worker_harness.js");

const test = require("node:test");

const gen = { type: "generate", id: 1, prompt: "p", max_tokens: 9, temperature: 0.8, top_k: 0, top_p: 1, repetition_penalty: 1, seed: 1, stop: [] };
const text = (out, id) => out.filter((m) => m.type === "chunk" && m.id === id).map((m) => m.text).join("");

test("worker message protocol", async () => {
  // Load, generate: the chunks concatenate to the whole completion, then "done" with the count.
  let w = boot(fakeSlm(6, 0));
  w.post({ type: "load", bytes: new ArrayBuffer(4) });
  await w.wait((m) => m.type === "ready");
  assert.strictEqual(w.out[0].info, '{"params":1}');
  w.post(gen);
  await w.wait((m) => m.type === "done");
  assert.strictEqual(text(w.out, 1), "a0a1a2a3a4a5");
  const done = w.out.find((m) => m.type === "done");
  assert.deepStrictEqual([done.id, done.tokens, done.cancelled], [1, 6, false]);

  // Generating before loading is an error that carries the request id.
  w = boot(fakeSlm(1, 0));
  w.post(gen);
  await w.wait((m) => m.type === "error");
  assert.match(w.out[0].message, /load a model/);
  assert.strictEqual(w.out[0].id, 1);

  // Cancel in the middle (slow chunks make the worker yield, so the message gets in).
  w = boot(fakeSlm(20, 35));
  w.post({ type: "load", bytes: new ArrayBuffer(4) });
  await w.wait((m) => m.type === "ready");
  w.post(gen);
  await w.wait((m) => m.type === "chunk");
  w.post({ type: "cancel" });
  await w.wait((m) => m.type === "done");
  const d = w.out.find((m) => m.type === "done");
  assert.strictEqual(d.cancelled, true);
  assert(d.tokens < 20, `stopped early (${d.tokens} tokens)`);

  // A new generate replaces the run in progress; the old one reports cancelled with its id.
  w = boot(fakeSlm(20, 35));
  w.post({ type: "load", bytes: new ArrayBuffer(4) });
  await w.wait((m) => m.type === "ready");
  w.post(gen);
  await w.wait((m) => m.type === "chunk");
  w.post({ ...gen, id: 2, max_tokens: 3 });
  await w.wait((m) => m.type === "done" && m.id === 2);
  assert(w.out.some((m) => m.type === "done" && m.id === 1 && m.cancelled));
  // A cancel with no model loaded is harmless; a constructor failure becomes an error message.
  w = boot(fakeSlm(1, 0));
  w.post({ type: "cancel" });
  w.post({ type: "load", bytes: -1 });
  await w.wait((m) => m.type === "error");
  assert.strictEqual(w.out.length, 1);
  assert.strictEqual(w.out[0].id, undefined);
  w = boot(class { constructor() { throw "plain string"; } });
  w.post({ type: "load", bytes: new ArrayBuffer(1) });
  await w.wait((m) => m.type === "error");
  assert.strictEqual(w.out[0].message, "plain string");
  w = boot(class { constructor() { throw ""; } });
  w.post({ type: "load", bytes: new ArrayBuffer(1) });
  await w.wait((m) => m.type === "error");
  assert.strictEqual(w.out[0].message, "");
  // Reload frees the previous Slm instance and cancels any in-flight generation.
  let freed = 0;
  const Tracked = class extends fakeSlm(20, 35) { free() { freed += 1; } };
  w = boot(Tracked);
  w.post({ type: "load", bytes: new ArrayBuffer(4) });
  await w.wait((m) => m.type === "ready");
  w.post(gen);
  await w.wait((m) => m.type === "chunk");
  w.post({ type: "load", bytes: new ArrayBuffer(4) });
  await w.wait((m) => m.type === "done" && m.id === 1);
  assert.strictEqual(freed, 1);
  assert(w.out.some((m) => m.type === "done" && m.id === 1 && m.cancelled));
  // Unknown message types are ignored cleanly (covering the final else-if fallthrough).
  w.post({ type: "noop" });
  await new Promise((r) => setImmediate(r));
  console.log("worker.test.js: ok");
});
