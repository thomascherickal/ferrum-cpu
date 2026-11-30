// Guard: every_element_has_a_30_word_tooltip. Scans index.html and fails, listing each offender,
// when an element a user can see or use has no tool-tip of at least MIN_WORDS words (words =
// whitespace-separated pieces, counted by tooltip.js `wordCount`). A tip comes from one of two
// places: the help.js entry of a control (input, select, textarea, button; its section texts,
// not the title or the "What it does:" labels) or a `data-tip` attribute on any element.
// Run with: node ui/tests/tooltips_guard.test.js
"use strict";
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { parse, all } = require("./testhtml.js");
const { wordCount, MIN_WORDS } = require("../core/tooltip.js");
const { helpFor } = require("../core/help.js");
const { ERR_TIPS } = require("../core/common.js");
const { CONTROLS, helpWords, exempt, missingTips } = require("./tooltip_rules.js");

// ── The rule itself: 29 words fail, 30 pass, for a data-tip and for a wrapped label ──
{
  const words = (n) => Array.from({ length: n }, (_, i) => "w" + i).join(" ");
  assert.strictEqual(wordCount(words(30)), 30);
  assert.strictEqual(wordCount("  a\tb\n c  "), 3);
  assert.strictEqual(wordCount(""), 0);
  assert.strictEqual(missingTips(`<body><h2 data-tip="${words(29)}">T</h2></body>`).length, 1, "29 words must fail");
  assert.deepStrictEqual(missingTips(`<body><h2 data-tip="${words(30)}">T</h2></body>`), [], "30 words must pass");
  assert.strictEqual(missingTips(`<body><label>X <input id="x" data-tip="${words(29)}" /></label></body>`).length, 2, "the input and its label both fail");
  assert.deepStrictEqual(missingTips(`<body><label>X <input id="x" data-tip="${words(30)}" /></label></body>`), []);
  assert.deepStrictEqual(missingTips(`<body><div class="row"><div><select id="s" data-tip="${words(30)}"><option>a</option></select></div></div></body>`), [], "wrappers and options are exempt");
  assert.strictEqual(missingTips(`<body><div id="out"></div><span>text</span></body>`).length, 2, "an id or own text needs a tip");
}

// ── The real page ──
const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
const missing = missingTips(html);
assert.deepStrictEqual(missing, [], `${missing.length} element(s) without a ${MIN_WORDS}-word tool-tip:\n` + missing.map((m) => `  ${m.what} (${m.words} words)`).join("\n"));

// Controls built at runtime (not in index.html): the catalog's Download buttons
// (datasets_tab.js, help entry dsCatalogDownload) and the two buttons of every error line
// (common.js ERR_TIPS). No other tab module creates a control.
assert.ok(helpWords("dsCatalogDownload") >= MIN_WORDS, "dsCatalogDownload help is too short");
for (const [k, v] of Object.entries(ERR_TIPS)) assert.ok(wordCount(v) >= MIN_WORDS, `ERR_TIPS.${k} has ${wordCount(v)} words`);

// A help entry and a data-tip on one control would be two texts for one bubble.
const root = parse(html);
for (const n of all(root, (x) => CONTROLS.has(x.tag) && x.attrs["data-tip"] !== undefined)) {
  assert.ok(!helpFor(n.attrs.id), `#${n.attrs.id} has both a help entry and a data-tip`);
}
// Tips are plain text in an attribute: no markup or quotes that would need escaping.
for (const n of all(root, (x) => x.attrs["data-tip"] !== undefined)) assert.ok(!/[<>&"]/.test(n.attrs["data-tip"]), `data-tip of <${n.tag} #${n.attrs.id}> contains markup`);
// Native title tool-tips would show a second bubble next to ours.
assert.deepStrictEqual(all(root, (x) => x.attrs.title !== undefined).map((x) => x.tag + "#" + x.attrs.id), [], "use data-tip, not title");

const tipped = all(root, (x) => x.tag !== "#root" && !exempt(x)).length;
console.log(`tooltips_guard.test.js: every_element_has_a_30_word_tooltip passed (${tipped} elements with their own tip)`);
