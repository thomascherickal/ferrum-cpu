// Node test for core/theme.js. Run with: node ui/tests/theme.test.js
"use strict";
const assert = require("node:assert");
const { toggle, wire } = require("../core/theme.js");

function fakeDoc(withButton) {
  const attrs = {};
  const button = {
    textContent: "Light Mode",
    handlers: [],
    addEventListener(ev, fn) {
      assert.strictEqual(ev, "click");
      this.handlers.push(fn);
    },
  };
  return {
    button,
    documentElement: {
      getAttribute: (k) => (k in attrs ? attrs[k] : null),
      setAttribute: (k, v) => (attrs[k] = v),
      removeAttribute: (k) => delete attrs[k],
    },
    getElementById: (id) => (withButton && id === "themeSwitch" ? button : null),
  };
}

// toggle: dark (no attribute) -> light -> dark, and the label names the other theme.
const doc = fakeDoc(true);
toggle(doc, doc.button);
assert.strictEqual(doc.documentElement.getAttribute("data-theme"), "light");
assert.strictEqual(doc.button.textContent, "Dark Mode");
toggle(doc, doc.button);
assert.strictEqual(doc.documentElement.getAttribute("data-theme"), null);
assert.strictEqual(doc.button.textContent, "Light Mode");

// wire: one click handler on #themeSwitch that toggles; a page without the button is fine.
const wired = fakeDoc(true);
wire(wired);
assert.strictEqual(wired.button.handlers.length, 1);
wired.button.handlers[0]();
assert.strictEqual(wired.documentElement.getAttribute("data-theme"), "light");
wire(fakeDoc(false));

console.log("theme.test.js: all assertions passed");
