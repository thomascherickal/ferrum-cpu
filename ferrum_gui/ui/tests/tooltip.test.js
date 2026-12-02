// Node test for tooltip.js. Run with: node ui/tests/tooltip.test.js
"use strict";
const assert = require("node:assert");
const { placeTooltip, contentFromHelp, plainText } = require("../core/tooltip.js");
const { HELP } = require("../core/help.js");
const { rect, VP } = require("./tooltip_harness.js");

// ── placeTooltip (pure) ─────────────────────────────────────────────────────
{
  const a = rect(100, 100, 80, 24);
  let p = placeTooltip(a, { width: 300, height: 200 }, VP);
  assert.deepStrictEqual(p, { left: 100, top: 132, placement: "below" });

  // No room below -> above.
  p = placeTooltip(rect(100, 600, 80, 24), { width: 300, height: 200 }, VP);
  assert.strictEqual(p.placement, "above");
  assert.strictEqual(p.top, 600 - 8 - 200);

  // Right edge: slide left so the bubble stays inside.
  p = placeTooltip(rect(900, 100, 80, 24), { width: 300, height: 100 }, VP);
  assert.strictEqual(p.left, 1000 - 300 - 8);

  // Anchor scrolled off to the left.
  assert.strictEqual(placeTooltip(rect(-50, 100, 80, 24), { width: 300, height: 100 }, VP).left, 8);

  // Taller than the space on both sides: pick the roomier side and clamp inside.
  p = placeTooltip(rect(100, 300, 80, 24), { width: 300, height: 600 }, VP);
  assert.ok(p.top >= 8 && p.top + 600 <= 700 - 8 + 1e-9, JSON.stringify(p));

  // Bigger than the whole viewport: never negative, pinned to the margin.
  p = placeTooltip(rect(100, 100, 80, 24), { width: 2000, height: 2000 }, VP);
  assert.deepStrictEqual([p.left, p.top], [8, 8]);

  // Property: whenever the bubble fits the viewport, the result is fully inside it.
  let seed = 42;
  const rnd = (n) => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed % n; };
  for (let i = 0; i < 2000; i++) {
    const tip = { width: 50 + rnd(500), height: 30 + rnd(500) };
    const an = rect(rnd(1200) - 100, rnd(900) - 100, 10 + rnd(200), 10 + rnd(50));
    const r = placeTooltip(an, tip, VP);
    assert.ok(r.left >= 8 && r.left + tip.width <= VP.width - 8, "x " + JSON.stringify([an, tip, r]));
    assert.ok(r.top >= 8 && r.top + tip.height <= VP.height - 8, "y " + JSON.stringify([an, tip, r]));
  }
}

// ── content ─────────────────────────────────────────────────────────────────
{
  const field = contentFromHelp(HELP.trEpochs);
  assert.deepStrictEqual(field.sections.map((s) => s.label), ["What it is", "How it works"]);
  const begField = contentFromHelp(HELP.trEpochs, "beginner");
  assert.deepStrictEqual(begField.sections.map((s) => s.label), ["New to AI?", "What it is"]);
  const button = contentFromHelp(HELP.trStart);
  assert.strictEqual(button.sections[0].label, "What it does");
  assert.ok(!button.sections.some((s) => s.label === "New to AI?"));
  const begButton = contentFromHelp(HELP.trStart, "beginner");
  assert.deepStrictEqual(begButton.sections.map((s) => s.label), ["New to AI?", "What it does"]);
  // "expert" and an unset mode both give the Advanced view.
  assert.deepStrictEqual(contentFromHelp(HELP.trEpochs, "expert").sections.map((s) => s.label), ["What it is", "How it works"]);
  // No `beginner` text: Beginner mode keeps How it works, so nothing is lost.
  assert.deepStrictEqual(contentFromHelp({ title: "T", what: "w", how: "h" }, "beginner").sections.map((s) => s.label), ["What it is", "How it works"]);
  assert.strictEqual(contentFromHelp(null), null);
  assert.strictEqual(plainText(null), "");
  const t = plainText(field);
  assert.ok(t.startsWith("Epochs.") && t.includes("What it is: ") && !t.includes(".."), t);
}

console.log("tooltip.test.js: all assertions passed");
