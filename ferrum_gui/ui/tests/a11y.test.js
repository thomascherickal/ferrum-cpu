// Tests of a11y.js (tab keys, the modal dialog helper) and of the accessibility behaviour wired
// into the real page: the tab bar's roving tabindex and keys, toasts, progress bars, the
// connection dot and the dialogs' focus handling, all against the stub DOM. A screen reader and
// a real focus ring were NOT exercised.
// The real-page part is in a11y_page.test.js.
// Run with: node ui/tests/a11y.test.js
"use strict";
const assert = require("node:assert");
const { nextTabIndex, openDialog } = require("../core/a11y.js");
const { Document } = require("./testdom.js");

// ── nextTabIndex ──
assert.strictEqual(nextTabIndex("ArrowRight", 0, 4), 1);
assert.strictEqual(nextTabIndex("ArrowRight", 3, 4), 0);
assert.strictEqual(nextTabIndex("ArrowLeft", 0, 4), 3);
assert.strictEqual(nextTabIndex("ArrowLeft", 2, 4), 1);
assert.strictEqual(nextTabIndex("Home", 2, 4), 0);
assert.strictEqual(nextTabIndex("End", 0, 4), 3);
for (const k of ["a", "Enter", "Tab", " ", "ArrowDown", "ArrowUp"]) assert.strictEqual(nextTabIndex(k, 1, 4), -1, k);

// ── openDialog on its own ──
{
  const doc = new Document();
  const opener = doc.createElement("button"); doc.body.appendChild(opener);
  const dlg = doc.createElement("dialog"); doc.body.appendChild(dlg);
  const [a, b] = ["button", "button"].map(() => dlg.appendChild(doc.createElement("button")));
  const gone = doc.createElement("button"); gone.disabled = true; dlg.appendChild(gone);
  opener.focus();
  openDialog(dlg, doc);
  assert.ok(dlg.open);
  // Tab on the last control wraps to the first; Shift+Tab on the first wraps to the last.
  b.focus();
  let e = dlg.dispatch("keydown", { key: "Tab", shiftKey: false, preventDefault() { this.stopped = true; } });
  assert.ok(e.stopped); assert.strictEqual(doc.activeElement, a);
  e = dlg.dispatch("keydown", { key: "Tab", shiftKey: true, preventDefault() { this.stopped = true; } });
  assert.ok(e.stopped); assert.strictEqual(doc.activeElement, b);
  // Tab in the middle is left to the browser.
  a.focus();
  e = dlg.dispatch("keydown", { key: "Tab", shiftKey: false, preventDefault() { this.stopped = true; } });
  assert.ok(!e.stopped);
  // Escape closes it and hands focus back to the opener.
  dlg.dispatch("keydown", { key: "Escape", preventDefault() {} });
  assert.ok(!dlg.open);
  assert.strictEqual(doc.activeElement, opener);
  assert.strictEqual((dlg.listeners.keydown || []).length, 0, "listeners removed on close");
  // Closed by a button: focus returns too, and a second open works.
  opener.focus();
  openDialog(dlg, doc);
  a.focus();
  dlg.close();
  assert.strictEqual(doc.activeElement, opener);
}

console.log("a11y.test.js: all assertions passed");
