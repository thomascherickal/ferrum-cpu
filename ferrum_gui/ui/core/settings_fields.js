// The stateless half of settings.js: which fields are remembered (and which never are), how a
// value is read from and written into a field, how stored text is checked, and the folder of a
// path. Re-exported by settings.js.
"use strict";
(function (global) {
  const KEY = "ferrum-slm-studio:settings";
  const VERSION = 1;
  const MAX_TEXT = 4096;      // a longer value is not a setting; it is dropped, not cut
  const MAX_EVAL_RUNS = 50;
  const FOLDER_KINDS = ["open", "save", "dir"];

  // Fields that must never be written down: pasted, downloaded or generated text (file contents),
  // the HuggingFace token, the UI mode switch (managed by mode.js), and the "try anyway" switches
  // that skip a safety check.
  const NEVER = new Set(["dsRaw", "dsPreview", "evText", "rxModelfile", "dsHfToken", "uiMode"]);
  const isNever = (id) => NEVER.has(id) || /Force$|Token$/.test(id);

  // The fields worth remembering on a page: text, number and select inputs, checkboxes and the
  // remaining textareas, each with an id.
  function savedFields(doc) {
    return Array.from(doc.querySelectorAll("input,select,textarea")).filter((el) => {
      const type = (el.getAttribute("type") || "text").toLowerCase();
      return el.id && !isNever(el.id) && ["text", "number", "checkbox"].includes(el.tagName === "INPUT" ? type : "text");
    });
  }

  const isCheckbox = (el) => el.tagName === "INPUT" && (el.getAttribute("type") || "").toLowerCase() === "checkbox";
  const read = (el) => (isCheckbox(el) ? !!el.checked : String(el.value));

  // Put a stored value into a field if it has the right type (and, for a select, is an option).
  function write(el, v) {
    if (isCheckbox(el)) { if (typeof v === "boolean") el.checked = v; return; }
    if (typeof v !== "string" || v.length > MAX_TEXT) return;
    if (el.tagName === "SELECT" && !Array.from(el.querySelectorAll("option")).some((o) => (o.getAttribute("value") || "") === v)) return;
    el.value = v;
  }

  // Stored text -> a clean state, or the empty state for anything unusable (junk, other version).
  function parse(text) {
    const empty = () => ({ fields: {}, folders: {}, evalRuns: [] });
    let o;
    try { o = JSON.parse(text); } catch (_) { return empty(); }
    if (!o || typeof o !== "object" || Array.isArray(o) || o.version !== VERSION) return empty();
    const plain = (x) => (x && typeof x === "object" && !Array.isArray(x) ? x : {});
    const fields = {};
    for (const [id, v] of Object.entries(plain(o.fields))) {
      if (typeof v === "boolean" || (typeof v === "string" && v.length <= MAX_TEXT)) fields[id] = v;
    }
    const folders = {};
    for (const k of FOLDER_KINDS) {
      const v = plain(o.folders)[k];
      if (typeof v === "string" && v && v.length <= MAX_TEXT) folders[k] = v;
    }
    const evalRuns = (Array.isArray(o.evalRuns) ? o.evalRuns : [])
      .filter((run) => Array.isArray(run) && run.length && run.every((r) => r && typeof r === "object" && !Array.isArray(r)))
      .slice(-MAX_EVAL_RUNS);
    return { fields, folders, evalRuns };
  }

  // The directory part of a path (either separator); "" when there is none.
  function dirOf(p) {
    const i = Math.max(p.lastIndexOf("/"), p.lastIndexOf("\\"));
    return i > 0 ? p.slice(0, i) : i === 0 ? p.slice(0, 1) : "";
  }

  const api = { KEY, VERSION, MAX_TEXT, MAX_EVAL_RUNS, FOLDER_KINDS, isNever, savedFields, isCheckbox, read, write, parse, dirOf };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumSettingsFields = api;
})(typeof window !== "undefined" ? window : globalThis);
