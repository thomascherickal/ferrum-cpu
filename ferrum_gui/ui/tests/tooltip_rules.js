// The every_element_has_a_30_word_tooltip rule, shared by tooltips_guard.test.js: which elements
// need a tool-tip, how many words a tip has, and which elements of a page lack one.
"use strict";
const { parse, all, textOf } = require("./testhtml.js");
const { wordCount, contentFromHelp, MIN_WORDS } = require("../core/tooltip.js");
const { helpFor } = require("../core/help.js");

const CONTROLS = new Set(["input", "select", "textarea", "button"]);
// Elements that always show something, even before they have text.
const ALWAYS = new Set(["img", "canvas", "pre", "table", "h1", "h2", "h3", "legend", "th"]);
// Inline formatting is part of the text around it and shares that block's tip.
const INLINE = new Set(["b", "strong", "em", "i", "code", "br"]);
// Page background and wrappers whose parts carry their own tips (documented in docs/gui-tooltips.md).
const STRUCTURAL_IDS = new Set(["topbar", "miniStats", "tabs", "content", "svRunning", "terminal", "capDialog", "ggWarnDialog"]);

const ancestors = function* (n) { for (let p = n.parent; p && p.tag !== "#root"; p = p.parent) yield p; };
const directText = (n) => n.children.some((c) => c.text !== undefined && c.text.trim());
// An entry's words are its whole text (what/does, how and beginner): each mode shows a subset of it,
// the entry as a whole must carry MIN_WORDS.
const helpWords = (id) => {
  const e = id ? helpFor(id) : null;
  if (!e) return 0;
  const all = [contentFromHelp(e, "beginner"), contentFromHelp(e)].flatMap((c) => c.sections.map((s) => s.text));
  return wordCount([...new Set(all)].join(" "));
};
// Words of the element's own tip (0 = none).
function tipWords(n) {
  if (CONTROLS.has(n.tag) && helpWords(n.attrs.id)) return helpWords(n.attrs.id);
  return n.attrs["data-tip"] === undefined ? 0 : wordCount(n.attrs["data-tip"]);
}

// Why `n` needs no tip of its own, or null when it does. `n` is any parsed element.
function exempt(n) {
  if (n.tag === "option") return "covered by its <select>";
  if (n.attrs["aria-hidden"] === "true") return "decorative (aria-hidden)";
  if (INLINE.has(n.tag)) return "inline text, shares the tip of its block";
  if (STRUCTURAL_IDS.has(n.attrs.id) || n.attrs.role === "tabpanel") return "background / wrapper";
  for (const a of ancestors(n)) if (a.attrs.role === "progressbar") return "covered by its progress bar";
  if (n.tag === "label") {
    const control = all(n, (c) => CONTROLS.has(c.tag))[0];
    if (control && tipWords(control) >= MIN_WORDS) return "covered by the control it wraps";
    return null;
  }
  const needs = CONTROLS.has(n.tag) || ALWAYS.has(n.tag) || n.attrs.id || n.attrs.role || n.attrs["aria-label"] || directText(n);
  return needs ? null : "structural wrapper";
}

// Every element of `html` that needs a tip and lacks one: [{ what, words }].
function missingTips(html) {
  const out = [];
  for (const n of all(parse(html), (x) => x.tag !== "#root")) {
    if (exempt(n)) continue;
    const words = tipWords(n);
    if (words < MIN_WORDS) out.push({ what: `<${n.tag}${n.attrs.id ? " #" + n.attrs.id : ""}> "${textOf(n).replace(/\s+/g, " ").trim().slice(0, 40)}"`, words });
  }
  return out;
}

module.exports = { CONTROLS, helpWords, exempt, missingTips };
