// Node test for tooltip.js against a stub DOM: hover, focus, Escape, live update, placement,
// untrusted text. Run with: node ui/tests/tooltip_dom.test.js
"use strict";
const assert = require("node:assert");
const { HOVER_MS } = require("../core/tooltip.js");
const { rect, setup } = require("./tooltip_harness.js");

// ── behaviour with a stub DOM ───────────────────────────────────────────────
{
  const { doc, tips, input, label, fire } = setup();
  assert.strictEqual(tips.bubble.getAttribute("role"), "tooltip");
  assert.ok(tips.bubble.classList.contains("hidden"));
  let content = { title: "Epochs", sections: [{ label: "What it is", text: "A pass." }] };
  tips.attach(input, () => content);

  // Screen readers: aria-describedby points at a persistent description node.
  const descId = input.getAttribute("aria-describedby");
  const desc = doc.getElementById(descId);
  assert.ok(desc && desc.textContent === "Epochs. What it is: A pass.", desc && desc.textContent);

  // Hover shows after the delay, not before; leaving hides.
  label.dispatch("mouseenter");
  assert.ok(tips.bubble.classList.contains("hidden"));
  const t = fire();
  assert.strictEqual(t.ms, HOVER_MS);
  assert.ok(!tips.bubble.classList.contains("hidden") && tips.current() === input);
  assert.strictEqual(tips.bubble.textContent, "EpochsWhat it is: A pass.");
  assert.strictEqual(tips.bubble.style.left, "200px");
  assert.strictEqual(tips.bubble.style.top, "138px"); // below the input + 8
  assert.strictEqual(tips.bubble.getAttribute("data-placement"), "below");
  label.dispatch("mouseleave");
  assert.ok(tips.bubble.classList.contains("hidden"));

  // Keyboard focus shows immediately; blur hides.
  input.dispatch("focus");
  assert.ok(tips.isVisible());
  input.dispatch("blur");
  assert.ok(!tips.isVisible());

  // Escape dismisses and the tooltip does not come back until focus leaves.
  input.dispatch("focus");
  doc.dispatch("keydown", { key: "Tab" });
  assert.ok(tips.isVisible(), "other keys must not dismiss");
  doc.dispatch("keydown", { key: "Escape" });
  assert.ok(!tips.isVisible());
  label.dispatch("mouseenter"); fire();
  assert.ok(!tips.isVisible(), "dismissed tooltip stays dismissed while the pointer/focus is still there");
  input.dispatch("blur");
  input.dispatch("focus");
  assert.ok(tips.isVisible(), "re-shows after leaving and coming back");

  // Live update: changing the content refreshes the open bubble and the description.
  content = { title: "Epochs", sections: [{ label: "Estimated time", text: "about 4 min" }] };
  tips.refreshTarget(input);
  assert.ok(tips.bubble.textContent.includes("about 4 min"));
  assert.ok(desc.textContent.includes("about 4 min"));
  // ...and refreshing a target that is not shown does not open it.
  input.dispatch("blur");
  content = { title: "Epochs", sections: [{ label: null, text: "again" }] };
  tips.refreshAll();
  assert.ok(!tips.isVisible() && desc.textContent === "Epochs. again.");

  // The bubble repositions above when the anchor is near the bottom.
  input.rect = rect(200, 600, 120, 30);
  input.dispatch("focus");
  assert.strictEqual(tips.bubble.getAttribute("data-placement"), "above");
  tips.hide();
}

// Untrusted text is never parsed as markup.
{
  const { tips, input } = setup();
  const evil = "<img src=x onerror=alert(1)>";
  tips.attach(input, () => ({ title: evil, sections: [{ label: evil, text: evil, tone: "warn" }] }));
  input.dispatch("focus");
  let imgs = 0;
  tips.bubble.walk((n) => { if (n.tagName === "IMG") imgs++; });
  assert.strictEqual(imgs, 0);
  assert.ok(tips.bubble.textContent.includes(evil));
  assert.ok(!tips.bubble.innerHTML, "no innerHTML was used");
  assert.ok(tips.store.textContent.includes(evil));
}

console.log("tooltip_dom.test.js: all assertions passed");
