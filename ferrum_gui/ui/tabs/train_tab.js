// The Train tab: the pre-flight check that gates Start, the hand-off buttons and the "Tokenize
// corpus" block (tokenize_tab.js); the form as `train_slm` parameters (train_params.js), the run
// and the loss chart (train_run.js). Everything it needs comes in through `env`.
"use strict";
(function (global) {
  const isNode = typeof module !== "undefined" && module.exports;
  const Run = isNode ? require("./train_run.js") : global.FerrumTrainRun;

  function create(env) {
    const { $, doc, invoke, hasTauri, setBar, toast, setErr, clearErr, errText, isCancelled, jobRunning, stopAsked } = env;
    const { preflightView, preflightWhy } = global.FerrumEscape;

    // Pre-flight (preflight_train): parameter count, estimated peak RAM, llama.cpp verdict. It
    // follows the form (300 ms after the last change); Start is blocked while the run would exceed
    // what the engine allows, unless "I know, try anyway" is ticked.
    let preflight = null;
    let preflightSeq = 0;
    let preflightTimer = null;
    let trRunning = false;
    function updateStartGate() {
      const why = preflightWhy(preflight);
      const blocked = !!why && !$("trForce").checked;
      $("trForceLabel").classList.toggle("hidden", !why);
      $("trPreflightWhy").textContent = !why ? "" : blocked ? why : "RAM check skipped: the run may be slow, swap, or be killed by the system.";
      $("trStart").disabled = trRunning || blocked;
    }
    async function runPreflight() {
      if (!hasTauri) return;
      const n = ++preflightSeq;
      try {
        const pf = await invoke("preflight_train", { params: global.FerrumLive.PARAMS.trStart(doc) });
        if (n !== preflightSeq) return; // a newer request superseded this one
        preflight = pf;
        $("trPreflight").innerHTML = preflightView(pf);
      } catch (e) {
        if (n !== preflightSeq) return;
        preflight = null;
        $("trPreflight").textContent = "Pre-flight unavailable: " + errText(e);
      }
      updateStartGate();
    }
    function schedulePreflight() {
      clearTimeout(preflightTimer);
      preflightTimer = setTimeout(runPreflight, 300);
    }
    $("panel-train").querySelectorAll("input,select").forEach((el) => {
      el.addEventListener("input", schedulePreflight);
      el.addEventListener("change", schedulePreflight);
    });
    if ($("trPreset")) {
      $("trPreset").addEventListener("change", () => {
        const v = $("trPreset").value;
        if (v !== "custom" && global.FerrumMode) {
          global.FerrumMode.applyPreset(doc, v);
          schedulePreflight();
        }
      });
    }
    if ($("btnGoGenerate")) {
      $("btnGoGenerate").addEventListener("click", () => {
        const path = $("trModel").value.trim();
        if (path) $("genModel").value = path;
        $("tab-generate").click();
      });
    }
    if ($("btnGoEvaluate")) {
      $("btnGoEvaluate").addEventListener("click", () => {
        const path = $("trModel").value.trim();
        if (path) $("evModel").value = path;
        $("tab-evaluate").click();
      });
    }
    $("trForce").addEventListener("change", updateStartGate);
    // A finished token file becomes the Train corpus, and the pre-flight is asked again.
    const tokenizeTab = global.FerrumTokenizeTab.create({
      $, invoke, setBar, toast, setErr, clearErr, errText, isCancelled, jobRunning, stopAsked,
      useAsCorpus: (path) => { $("trCorpus").value = path; schedulePreflight(); },
    });
    $("tab-train").addEventListener("click", schedulePreflight);

    // Start, the result and the loss chart: train_run.js, gated by this pre-flight.
    const run = Run.create(env, {
      preflight: () => preflight,
      setRunning: (on) => { trRunning = on; updateStartGate(); },
    });

    return { onProgress: run.onProgress, onTokenizeProgress: tokenizeTab.onProgress, runPreflight };
  }

  const api = { create };
  if (isNode) module.exports = api;
  else global.FerrumTrainTab = api;
})(typeof window !== "undefined" ? window : globalThis);
