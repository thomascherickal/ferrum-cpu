// Remembers the form between runs: every tab's field values, the folder each file dialog last
// used and the Evaluate table, in localStorage under one versioned key. Storage can be missing,
// blocked, full or hold junk (private windows, cleared data, an older build), so every access is
// in try/catch and the page works the same without it. File contents and secrets are never
// stored: only field values the user typed or picked (paths, numbers, switches, short texts) and
// the evaluation result rows (re-rendered through the escaping builders on load). The stateless
// field rules and the stored-text checks live in settings_fields.js.
"use strict";
(function (global) {
  const isNode = typeof module !== "undefined" && module.exports;
  const F = isNode ? require("./settings_fields.js") : global.FerrumSettingsFields;
  const { KEY, VERSION, MAX_TEXT, MAX_EVAL_RUNS, FOLDER_KINDS, isNever, savedFields, isCheckbox, read, write, parse, dirOf } = F;
  const SAVE_DELAY_MS = 400;

  // `getStorage()` answers the Storage or throws / returns null when there is none.
  function create({ doc, getStorage, win }) {
    const store = () => { try { return getStorage() || null; } catch (_) { return null; } };
    const s = store();
    let raw = null;
    try { raw = s ? s.getItem(KEY) : null; } catch (_) { /* blocked: start empty */ }
    const state = raw ? parse(raw) : parse("");
    const fields = savedFields(doc);
    const defaults = Object.fromEntries(fields.map((el) => [el.id, read(el)]));
    let timer = null;
    let quiet = false; // true while reset() announces the defaults: that must not save them again

    function save() {
      clearTimeout(timer);
      timer = null;
      const out = { version: VERSION, fields: Object.fromEntries(fields.map((el) => [el.id, read(el)])), folders: state.folders, evalRuns: state.evalRuns };
      try { const st = store(); if (st) st.setItem(KEY, JSON.stringify(out)); } catch (_) { /* full or blocked: keep working */ }
    }
    function scheduleSave() {
      if (quiet) return;
      clearTimeout(timer);
      timer = setTimeout(save, SAVE_DELAY_MS);
    }

    // Apply the stored values and start watching the fields. Call once, after the page is built.
    function restore() {
      for (const el of fields) if (el.id in state.fields) write(el, state.fields[el.id]);
      for (const el of fields) {
        el.addEventListener("input", scheduleSave);
        el.addEventListener("change", scheduleSave);
      }
      if (win && win.addEventListener) win.addEventListener("pagehide", save);
    }

    // Forget everything: storage, folders, the Evaluate table; the form returns to its defaults.
    function reset() {
      try { const st = store(); if (st) st.removeItem(KEY); } catch (_) { /* nothing to remove */ }
      clearTimeout(timer);
      state.folders = {};
      state.evalRuns = [];
      for (const el of fields) {
        const d = defaults[el.id];
        if (isCheckbox(el)) el.checked = d; else el.value = d;
      }
      // Tell the live estimates and the pre-flight that the fields changed.
      quiet = true;
      for (const el of fields) for (const type of ["input", "change"]) {
        if (typeof el.dispatchEvent === "function") el.dispatchEvent(new global.Event(type, { bubbles: true }));
        else if (typeof el.dispatch === "function") el.dispatch(type);
      }
      quiet = false;
    }

    return {
      restore, save, scheduleSave, reset,
      folder: (kind) => state.folders[kind] || undefined,
      setFolder(kind, path) {
        if (!FOLDER_KINDS.includes(kind) || typeof path !== "string" || !path || path.length > MAX_TEXT || state.folders[kind] === path) return;
        state.folders[kind] = path;
        scheduleSave();
      },
      evalRuns: () => state.evalRuns.slice(),
      addEvalRun(rows) { state.evalRuns = state.evalRuns.concat([rows]).slice(-MAX_EVAL_RUNS); scheduleSave(); },
      clearEval() { state.evalRuns = []; scheduleSave(); },
      savedIds: () => fields.map((el) => el.id),
    };
  }

  const api = { create, parse, dirOf, isNever, savedFields, KEY, VERSION };
  if (isNode) module.exports = api;
  else global.FerrumSettings = api;
})(typeof window !== "undefined" ? window : globalThis);
