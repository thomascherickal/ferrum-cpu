// Tests of errors.js and of how the page shows a structured error ({ code, message, hint }):
// message + hint, "Show full message" for long ones, "Copy details" with the clipboard API and
// its fallback, toasts, and the busy spinner. Stub DOM and a stand-in clipboard; the real
// clipboard and webview were NOT exercised.
// The page part is in errors_page.test.js.
// Run with: node ui/tests/errors.test.js
"use strict";
const assert = require("node:assert");
const E = require("../core/errors.js");

// ── normalize ──
const RUST = { code: "not_found", message: "model path: /x does not exist", hint: "Check the path." };
assert.deepStrictEqual(E.normalize(RUST), RUST);
assert.deepStrictEqual(E.normalize("plain text"), { code: "error", message: "plain text", hint: "" });
assert.deepStrictEqual(E.normalize(new Error("Corpus is required")), { code: "error", message: "Corpus is required", hint: "" });
assert.deepStrictEqual(E.normalize({ message: "m", code: 5, hint: null }), { code: "error", message: "m", hint: "" });
assert.deepStrictEqual(E.normalize(undefined), { code: "error", message: "", hint: "" });
assert.deepStrictEqual(E.normalize({ foo: 1 }), { code: "error", message: "[object Object]", hint: "" });
assert.strictEqual(E.text(RUST), RUST.message);
assert.ok(E.isCancelled({ code: "cancelled", message: "x", hint: "" }));
assert.ok(E.isCancelled("export cancelled; no file was written"));
assert.ok(!E.isCancelled(RUST) && !E.isCancelled(new Error("nope")));

// ── truncate ──
assert.deepStrictEqual(E.truncate("short"), { shown: "short", truncated: false });
assert.deepStrictEqual(E.truncate("a".repeat(300)), { shown: "a".repeat(300), truncated: false });
const t = E.truncate("a".repeat(301));
assert.ok(t.truncated && t.shown === "a".repeat(300) + "…");
const emoji = E.truncate("x".repeat(9) + "😀".repeat(5), 10); // the cut would fall inside a surrogate pair
assert.ok(emoji.truncated && emoji.shown === "x".repeat(9) + "…", JSON.stringify(emoji.shown));

// ── details ──
const d = E.details(RUST, new Date("2026-01-02T03:04:05Z"));
assert.strictEqual(d, "Ferrum SLM Studio error\ncode: not_found\nmessage: model path: /x does not exist\nhint: Check the path.\ntime: 2026-01-02T03:04:05.000Z");
assert.ok(E.details("bare").includes("hint: -"));

(async () => {
  // ── copy ──
  {
    let got = null;
    assert.strictEqual(await E.copy("abc", { navigator: { clipboard: { writeText: async (s) => { got = s; } } }, document: null }), true);
    assert.strictEqual(got, "abc");
    // Clipboard API refused -> the textarea fallback.
    const { Document } = require("./testdom.js");
    const doc = new Document();
    let copied = null;
    doc.execCommand = (c) => { copied = { c, text: doc.body.children[doc.body.children.length - 1].value }; return true; };
    const denied = { clipboard: { writeText: async () => { throw new Error("denied"); } } };
    assert.strictEqual(await E.copy("xyz", { navigator: denied, document: doc }), true);
    assert.deepStrictEqual(copied, { c: "copy", text: "xyz" });
    assert.strictEqual(doc.body.children.length, 0, "the helper textarea is removed");
    // No clipboard API at all, and a failing execCommand.
    doc.execCommand = () => false;
    assert.strictEqual(await E.copy("q", { navigator: undefined, document: doc }), false);
    assert.strictEqual(await E.copy("q", { navigator: {}, document: { createElement() { throw new Error("no dom"); } } }), false);
  }

  console.log("errors.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
