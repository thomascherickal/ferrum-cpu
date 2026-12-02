// Shared fixtures for the tooltip.js tests: rectangles, the viewport and a stub-DOM setup.
"use strict";
const { createTooltips } = require("../core/tooltip.js");
const { Document } = require("./testdom.js");

const rect = (left, top, width, height) => ({ left, top, width, height, right: left + width, bottom: top + height });
const VP = { width: 1000, height: 700 };

function setup() {
  const doc = new Document();
  const timers = [];
  const env = {
    document: doc,
    setTimeout: (f, ms) => { timers.push({ f, ms }); return timers.length; },
    clearTimeout: (id) => { if (id) timers[id - 1] = null; },
    viewport: () => VP,
  };
  const tips = createTooltips(env);
  const label = doc.createElement("label");
  const input = doc.createElement("input");
  label.appendChild(input);
  doc.body.appendChild(label);
  input.rect = rect(200, 100, 120, 30);
  tips.bubble.rect = rect(0, 0, 320, 180);
  const fire = () => { const t = timers.filter(Boolean).pop(); timers.length = 0; t && t.f(); return t; };
  return { doc, tips, label, input, fire, timers };
}

module.exports = { rect, VP, setup };
