// The Beginner / Expert mode constants and the model presets (pure; no DOM state), used by mode.js.
// Loaded as a plain <script> in the browser and `require`d by the Node tests.
"use strict";
(function (global) {
  const MODE_KEY = "ferrum.ui.mode";
  const DEFAULT_MODE = "beginner";
  const VALID_MODES = ["beginner", "expert"];

  // Mirrors slm_cli/src/preset.rs (`train --preset`): pinned by ui/tests/mode.test.js.
  // The CLI preset sets sizes and LR only, so Batch and Epochs keep their form values.
  const PRESETS = {
    tiny: { trContext: 64, trEmbed: 64, trHeads: 4, trBlocks: 2, trHidden: 256, trVocab: 512, trLr: 0.01 },
    small: { trContext: 128, trEmbed: 128, trHeads: 4, trBlocks: 4, trHidden: 512, trVocab: 2048, trLr: 0.003 },
    medium: { trContext: 256, trEmbed: 256, trHeads: 8, trBlocks: 6, trHidden: 1024, trVocab: 4096, trLr: 0.001 },
  };

  function normalizeMode(mode) {
    if (mode === "advanced") return "expert";
    return VALID_MODES.includes(mode) ? mode : DEFAULT_MODE;
  }

  function applyPreset(doc, name) {
    const p = PRESETS[name];
    if (!p || !doc) return false;
    for (const [id, val] of Object.entries(p)) {
      const el = doc.getElementById(id);
      if (el) {
        el.value = String(val);
        if (typeof el.dispatchEvent === "function" && typeof Event === "function") el.dispatchEvent(new Event("input", { bubbles: true }));
        else if (typeof el.dispatch === "function") el.dispatch("input");
      }
    }
    return true;
  }

  const api = { MODE_KEY, DEFAULT_MODE, VALID_MODES, PRESETS, normalizeMode, applyPreset };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumModePresets = api;
})(typeof window !== "undefined" ? window : globalThis);
