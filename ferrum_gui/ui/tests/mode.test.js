// Unit tests for ui/core/mode.js (Beginner and Expert modes, presets, log dock collapse).
// Run with: node ui/tests/mode.test.js
"use strict";
const assert = require("node:assert");
const { Document, Mode, makeEnv } = require("./mode_harness.js");

// 1. Default initialization is beginner mode and collapses log dock
{
  const { doc, $, mode } = makeEnv();
  mode.init();
  assert.strictEqual(mode.getMode(), "beginner");
  assert.strictEqual(doc.body.getAttribute("data-mode"), "beginner");
  assert.strictEqual($("uiMode").value, "beginner");
  assert.strictEqual(mode.isLogCollapsed(), true);
  assert.ok($("terminal").classList.contains("collapsed"));
  assert.strictEqual($("btnToggleLog").textContent, "Show log");
  assert.strictEqual($("btnToggleLog").getAttribute("aria-expanded"), "false");
}

// 2. Switching to expert mode updates attribute, storage, and expands log
{
  const { doc, $, store, mode } = makeEnv();
  mode.init();
  $("uiMode").value = "expert";
  $("uiMode").dispatch("change");
  assert.strictEqual(mode.getMode(), "expert");
  assert.strictEqual(doc.body.getAttribute("data-mode"), "expert");
  assert.strictEqual(store[Mode.MODE_KEY], "expert");
  assert.strictEqual(mode.isLogCollapsed(), false);
  assert.ok(!$("terminal").classList.contains("collapsed"));
  assert.strictEqual($("btnToggleLog").textContent, "Hide log");
  assert.strictEqual($("btnToggleLog").getAttribute("aria-expanded"), "true");
}

// 3. Switching back to beginner while on an .adv-only tab returns to #tab-datasets
{
  const { $, mode } = makeEnv({ [Mode.MODE_KEY]: "expert" });
  mode.init();
  assert.strictEqual(mode.getMode(), "expert");
  $("tab-finetune").click();
  assert.ok($("tab-finetune").classList.contains("active"));
  mode.setMode("beginner");
  assert.ok($("tab-datasets").classList.contains("active"));
  assert.ok(!$("tab-finetune").classList.contains("active"));
}

// 4. Legacy "advanced" stored value normalizes to "expert", and manual log toggle works
{
  const { $, mode } = makeEnv({ [Mode.MODE_KEY]: "advanced" });
  mode.init();
  assert.strictEqual(mode.getMode(), "expert");
  assert.strictEqual(mode.isLogCollapsed(), false);
  $("btnToggleLog").click();
  assert.strictEqual(mode.isLogCollapsed(), true);
  $("btnToggleLog").click();
  assert.strictEqual(mode.isLogCollapsed(), false);
  assert.strictEqual(Mode.normalizeMode("advanced"), "expert");
  assert.strictEqual(Mode.normalizeMode("bogus"), "beginner");
}

// 5. Blocked storage degrades gracefully to beginner mode
{
  const doc = new Document();
  const $ = (id) => doc.getElementById(id);
  const mode = Mode.create({
    $,
    doc,
    getStorage: () => {
      throw new Error("blocked");
    },
  });
  mode.init();
  assert.strictEqual(mode.getMode(), "beginner");
  mode.setMode("expert");
  assert.strictEqual(mode.getMode(), "expert");
}
