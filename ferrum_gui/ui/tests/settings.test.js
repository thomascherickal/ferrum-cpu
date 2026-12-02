// Tests of settings.js (remembered form values, folders and the Evaluate table) and of how the
// page uses it. Storage is a stand-in object; a real webview's localStorage was NOT exercised.
// Run with: node ui/tests/settings.test.js
// The module on a stub page: settings_module.test.js, settings_store.test.js; the real page:
// settings_page.test.js.
"use strict";
const assert = require("node:assert");
const { S, html } = require("./settings_harness.js");
const { documentFromHtml } = require("./testdom.js");

// ── parse: junk in, empty state out ──
const EMPTY = { fields: {}, folders: {}, evalRuns: [] };
for (const bad of ["", "{", "null", "[]", "42", '"x"', '{"version":2,"fields":{"a":"b"}}', '{"fields":{"a":"b"}}']) {
  assert.deepStrictEqual(S.parse(bad), EMPTY, bad);
}
{
  const p = S.parse(JSON.stringify({
    version: 1,
    fields: { a: "x", b: true, c: 5, d: null, e: { z: 1 }, f: "y".repeat(5000) },
    folders: { open: "/data", save: 7, dir: "", bogus: "/x" },
    evalRuns: [[{ label: "held-out" }], "junk", [], [1], [{ label: "b" }]],
  }));
  assert.deepStrictEqual(p.fields, { a: "x", b: true });
  assert.deepStrictEqual(p.folders, { open: "/data" });
  assert.deepStrictEqual(p.evalRuns, [[{ label: "held-out" }], [{ label: "b" }]]);
  const many = S.parse(JSON.stringify({ version: 1, evalRuns: Array.from({ length: 80 }, (_, i) => [{ i }]) }));
  assert.strictEqual(many.evalRuns.length, 50);
  assert.strictEqual(many.evalRuns[49][0].i, 79, "keeps the latest runs");
}
assert.strictEqual(S.dirOf("/a/b/c.txt"), "/a/b");
assert.strictEqual(S.dirOf("C:\\data\\c.txt"), "C:\\data");
assert.strictEqual(S.dirOf("/c.txt"), "/");
assert.strictEqual(S.dirOf("c.txt"), "");

// ── What is saved: never contents or secrets ──
{
  const doc = documentFromHtml(html);
  const ids = S.savedFields(doc).map((e) => e.id);
  assert.ok(ids.length >= 90, "only " + ids.length + " saved fields");
  for (const id of ["trCorpus", "trEpochs", "trLr", "genSeed", "genTemp", "ggQuant", "exQuant", "sysOn", "dpInputs", "trCosine", "svModel", "svHost", "svPort", "svMaxTokens"]) assert.ok(ids.includes(id), id);
  for (const id of ["dsRaw", "dsPreview", "evText", "dsHfToken", "svToken", "svShowToken", "trForce", "ggForce", "exForce", "ftForce", "evForce"]) assert.ok(!ids.includes(id), id + " must not be saved");
  // Every field that could hold file contents or a secret is accounted for: a new textarea or
  // token-like field has to be named here (and in settings.js) on purpose.
  const textareas = Array.from(doc.querySelectorAll("textarea")).map((e) => e.id).sort();
  const contentOrSecret = ["dsRaw", "dsPreview", "evText", "rxModelfile"];
  const typedSettings = ["dpInputs", "genSeed", "genStop", "ggPrompt", "ggStop"];
  assert.deepStrictEqual(textareas, [...contentOrSecret, ...typedSettings].sort());
  for (const id of contentOrSecret) assert.ok(S.isNever(id));
  for (const id of ids) assert.ok(!/(token|secret|password|apikey|key)$/i.test(id), id + " looks like a secret");
}

console.log("settings.test.js: all assertions passed");
