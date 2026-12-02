// Node test for tooltip.js: empty content, attaching twice, the bubble inside a modal dialog,
// the stylesheet rule and data-tip content. Run with: node ui/tests/tooltip_dialog.test.js
"use strict";
const assert = require("node:assert");
const { plainText } = require("../core/tooltip.js");
const { rect, setup } = require("./tooltip_harness.js");

// No content (e.g. no help entry) -> nothing shown.
{
  const { tips, input } = setup();
  tips.attach(input, () => null);
  input.dispatch("focus");
  assert.ok(!tips.isVisible());
  assert.strictEqual(tips.store.textContent, "");
}

// Attaching twice replaces the content getter instead of adding listeners.
{
  const { tips, input, doc } = setup();
  tips.attach(input, () => ({ title: "A", sections: [] }));
  tips.attach(input, () => ({ title: "B", sections: [] }));
  assert.strictEqual(doc.getElementById("ferrum-descriptions").children.length, 1);
  assert.strictEqual(input.listeners.focus.length, 1);
  input.dispatch("focus");
  assert.strictEqual(tips.bubble.textContent, "B");
}

// Inside a modal <dialog> the bubble must live in the dialog (the top layer sits above any z-index
// outside it); back in the page it returns to <body>; a closed dialog does not capture it.
{
  const { doc, tips, input } = setup();
  const dlg = doc.createElement("dialog");
  const btn = doc.createElement("button");
  dlg.appendChild(btn);
  doc.body.appendChild(dlg);
  btn.rect = rect(300, 200, 80, 24);
  tips.attach(btn, () => ({ title: "Proceed", sections: [{ label: "What it does", text: "Goes on." }] }));
  tips.attach(input, () => ({ title: "Epochs", sections: [] }));

  input.dispatch("focus");
  assert.strictEqual(tips.bubble.parentNode, doc.body, "page controls keep the bubble in <body>");
  input.dispatch("blur");

  dlg.showModal();
  btn.dispatch("focus");
  assert.ok(tips.isVisible());
  assert.strictEqual(tips.bubble.parentNode, dlg, "the bubble is inside the open dialog, in the top layer");
  assert.ok(dlg.querySelector("#ferrum-tooltip"), "found through the dialog");
  assert.strictEqual(tips.bubble.style.left, "300px", "still positioned by viewport coordinates");
  btn.dispatch("blur");
  dlg.close();

  input.dispatch("focus");
  assert.strictEqual(tips.bubble.parentNode, doc.body, "back in <body> once the dialog is closed");
  input.dispatch("blur");

  // A control in a dialog that is not open never pulls the bubble into it.
  btn.dispatch("focus");
  assert.strictEqual(tips.bubble.parentNode, doc.body);
  tips.hide();
}

// The stylesheet keeps the bubble out of the layout (fixed) and above the page, which is what
// lets it sit inside a dialog and still be placed by viewport coordinates.
{
  const css = require("node:fs").readFileSync(require("node:path").join(__dirname, "..", "styles.css"), "utf8");
  const rule = css.match(/\n\.tip \{([^}]*)\}/)[1];
  assert.ok(/position:\s*fixed/.test(rule) && /z-index:\s*1000/.test(rule), rule);
  assert.ok(!/(^|[;\s])(transform|filter|perspective)\s*:/.test(rule), "a transform would make it relative to its parent");
}

// data-tip content: one plain section, no title; the bubble and the description skip the title.
{
  const { MIN_WORDS, wordCount, contentFromTip } = require("../core/tooltip.js");
  assert.strictEqual(MIN_WORDS, 30);
  assert.strictEqual(wordCount("one  two\nthree\t four "), 4);
  assert.strictEqual(wordCount(null), 0);
  assert.strictEqual(contentFromTip(""), null);
  assert.strictEqual(contentFromTip(null), null);
  const c = contentFromTip("  Shows the training loss.  ");
  assert.deepStrictEqual(c, { title: "", sections: [{ label: null, text: "Shows the training loss." }] });
  assert.strictEqual(plainText(c), "Shows the training loss.");
  assert.deepStrictEqual(contentFromTip("Tip.", "  "), { title: "", sections: [{ label: null, text: "Tip." }] }, "blank live text adds nothing");
  assert.strictEqual(plainText(contentFromTip("Tip.", "4 CPU threads")), "Tip. Now: 4 CPU threads.");

  const { doc, tips } = setup();
  const h2 = doc.createElement("h2");
  doc.body.appendChild(h2);
  h2.rect = rect(10, 10, 300, 30);
  tips.attach(h2, () => c);
  assert.strictEqual(doc.getElementById(h2.getAttribute("aria-describedby")).textContent, "Shows the training loss.");
  h2.dispatch("focus");
  assert.strictEqual(tips.bubble.textContent, "Shows the training loss.");
  assert.ok(!tips.bubble.querySelector(".tip-title"), "no empty title line");
  tips.hide();
}
console.log("tooltip_dialog.test.js: all assertions passed");
