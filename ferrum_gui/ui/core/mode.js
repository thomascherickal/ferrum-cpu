// Beginner and Expert UI mode controller, model presets, and log-dock collapse.
// Loaded as a plain <script> in the browser and `require`d by the Node tests.
"use strict";
(function (global) {
  const P = typeof module !== "undefined" && module.exports ? require("./mode_presets.js") : global.FerrumModePresets;
  const { MODE_KEY, DEFAULT_MODE, VALID_MODES, PRESETS, normalizeMode, applyPreset } = P;

  function create(env) {
    const { $, doc, getStorage } = env;
    let currentMode = DEFAULT_MODE;
    let logCollapsed = false;

    function readStoredMode() {
      try {
        const s = getStorage && getStorage();
        const v = s && s.getItem(MODE_KEY);
        if (v === "advanced") return "expert";
        return VALID_MODES.includes(v) ? v : DEFAULT_MODE;
      } catch (_) {
        return DEFAULT_MODE;
      }
    }

    function writeStoredMode(m) {
      try {
        const s = getStorage && getStorage();
        if (s) s.setItem(MODE_KEY, m);
      } catch (_) {}
    }

    function setLogCollapsed(collapsed) {
      logCollapsed = !!collapsed;
      const term = $("terminal");
      const btn = $("btnToggleLog");
      if (term) term.classList.toggle("collapsed", logCollapsed);
      if (btn) {
        btn.textContent = logCollapsed ? "Show log" : "Hide log";
        btn.setAttribute("aria-expanded", String(!logCollapsed));
      }
    }

    function toggleLog() {
      setLogCollapsed(!logCollapsed);
    }

    function setMode(mode, opts = {}) {
      const next = normalizeMode(mode);
      currentMode = next;
      if (doc && doc.body) {
        doc.body.setAttribute("data-mode", next);
      }
      const sel = $("uiMode");
      if (sel && sel.value !== next) sel.value = next;

      // In beginner mode, if an advanced-only tab is currently active, switch to Datasets.
      if (next === "beginner" && doc) {
        const activeTab = doc.querySelector(".tab.active");
        if (activeTab && activeTab.classList.contains("adv-only")) {
          const fallback = $("tab-datasets");
          if (fallback) fallback.click();
        }
      }

      if (!opts.keepLog) {
        setLogCollapsed(next === "beginner");
      }
      if (!opts.skipSave) {
        writeStoredMode(next);
      }
    }

    function init() {
      const initial = readStoredMode();
      setMode(initial, { skipSave: true });
      const sel = $("uiMode");
      if (sel) {
        sel.addEventListener("change", () => setMode(sel.value));
      }
      const btnLog = $("btnToggleLog");
      if (btnLog) {
        btnLog.addEventListener("click", () => toggleLog());
      }
    }

    return {
      init,
      getMode: () => currentMode,
      setMode,
      isLogCollapsed: () => logCollapsed,
      setLogCollapsed,
      toggleLog,
      applyPreset: (name) => applyPreset(doc, name),
    };
  }

  const api = { ...P, create };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumMode = api;
})(typeof window !== "undefined" ? window : globalThis);
