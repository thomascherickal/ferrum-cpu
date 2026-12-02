// Helpers every tab module shares: toasts and inline errors, form-field readers and number
// formatting, and the loss chart. `create({ $, doc })` binds the DOM-touching ones to a page;
// the formatters are pure (common_format.js) and the error lines live in common_errline.js,
// both re-exported here.
"use strict";
(function (global) {
  const isNode = typeof module !== "undefined" && module.exports;
  const F = isNode ? require("./common_format.js") : global.FerrumCommonFormat;
  const ErrLine = isNode ? require("./common_errline.js") : global.FerrumCommonErrline;
  const { setBar } = F;

  // `getLive()` answers live.js once it exists (it gives the error buttons their tool-tips).
  function create({ $, doc, navigator: nav, getLive }) {
    const E = global.FerrumErrors;
    const env = { navigator: nav };
    // ── Toasts & errors ──
    function toast(msg, kind = "info") {
      const el = doc.createElement("div");
      el.className = "toast " + (kind === "error" ? "err" : kind === "ok" ? "ok" : "");
      el.textContent = msg.length > 240 ? msg.slice(0, 239) + "…" : msg;
      // The container is a polite live region; an error is also announced at once and stays
      // longer, so a slow reader does not lose it.
      if (kind === "error") el.setAttribute("role", "alert");
      $("toasts").appendChild(el);
      setTimeout(() => el.remove(), kind === "error" ? 15000 : 5000);
    }
    const { setErr, clearErr } = ErrLine.create({ $, doc, env, getLive, toast });
    // A spinner next to a status line while a long call runs.
    function busy(spinId, on) { $(spinId).classList.toggle("hidden", !on); }

    // ── Number/validation helpers ──
    function num(id) { return parseFloat($(id).value); }
    function int(id) { return parseInt($(id).value, 10); }
    function reqInt(id, name, min = 1) {
      const v = int(id);
      if (!Number.isFinite(v) || v < min) throw new Error(`${name} must be an integer ≥ ${min}`);
      return v;
    }
    function reqNum(id, name, min = 0, allowEq = false) {
      const v = num(id);
      if (!Number.isFinite(v) || (allowEq ? v < min : v <= min)) {
        throw new Error(`${name} must be a number ${allowEq ? "≥" : ">"} ${min}`);
      }
      return v;
    }
    // The sampler fields shared by the Generate and GGUF tabs (ids differ by prefix).
    function samplerParams(prefix) {
      const topP = reqNum(prefix + "TopP", "Top-p", 0);
      if (topP > 1) throw new Error("Top-p must be a number in (0, 1]");
      return {
        temp: reqNum(prefix + "Temp", "Temperature", 0, true),
        topK: reqInt(prefix + "TopK", "Top-k", 0),
        topP,
        repPenalty: reqNum(prefix + "Rep", "Repetition penalty", 0),
      };
    }
    function reqStr(id, name) {
      const v = $(id).value.trim();
      if (!v) throw new Error(`${name} is required`);
      return v;
    }
    return { toast, setErr, clearErr, busy, errText: E.text, isCancelled: E.isCancelled, setBar: (id, pct) => setBar($, id, pct), num, int, reqInt, reqNum, reqStr, samplerParams };
  }

  const api = { create, fmtBytes: F.fmtBytes, fmtParams: F.fmtParams, drawLoss: F.drawLoss, setBar, ERR_TIPS: ErrLine.ERR_TIPS };
  if (isNode) module.exports = api;
  else global.FerrumCommon = api;
})(typeof window !== "undefined" ? window : globalThis);
