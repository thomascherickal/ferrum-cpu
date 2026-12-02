// The live estimates of live.js: asks `estimate_job` for every button of the visible tab, keeps
// only the newest answer per button, and debounces re-estimating 300 ms after a change.
"use strict";
(function (global) {
  const DEBOUNCE_MS = 300;
  const P = typeof module !== "undefined" && module.exports ? require("./live_params.js") : global.FerrumLiveParams;
  const { PARAMS } = P;

  // `helpKey(el)` names the help entry of an element; `tips` is the tooltip set to refresh.
  function create({ doc, invoke, help, tips, helpKey, setT, clearT }) {
    const estimates = {}; // button id -> Estimate | { error } | undefined (pending)
    const requestSeq = {};
    let debounce = null;

    function visibleButtons() {
      const panel = doc.querySelector(".panel.active");
      return panel ? Array.from(panel.querySelectorAll("button")) : [];
    }

    async function estimateButton(btn) {
      const id = helpKey(btn);
      const entry = help.helpFor(id);
      if (!entry || entry.kind === "instant") return;
      const params = PARAMS[id] ? PARAMS[id](doc) : {};
      const n = (requestSeq[id] = (requestSeq[id] || 0) + 1);
      try {
        const est = await invoke("estimate_job", { kind: entry.kind, params });
        if (requestSeq[id] !== n) return; // a newer request superseded this one
        estimates[id] = est;
      } catch (e) {
        if (requestSeq[id] !== n) return;
        estimates[id] = { error: String(e && e.message ? e.message : e) };
      }
      tips.refreshTarget(btn);
    }

    function estimateVisible() {
      return Promise.all(visibleButtons().map(estimateButton));
    }

    function schedule() {
      clearT(debounce);
      debounce = setT(() => { debounce = null; estimateVisible(); }, DEBOUNCE_MS);
    }

    return { estimates, estimateVisible, schedule };
  }

  const api = { create, DEBOUNCE_MS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumLiveEstimate = api;
})(typeof window !== "undefined" ? window : globalThis);
