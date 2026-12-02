// Wires tooltips and live estimates into the page. Everything it needs from the outside
// (document, Tauri `invoke`, timers, the help/tooltip/view modules) is passed in, so live.test.js
// drives it against a stub DOM and a fake backend.
//  - Every input/textarea/select/button with a help entry gets a tooltip; any other element
//    (heading, status line, output area...) gets one from its `data-tip` attribute; with
//    `data-tip-live` its current text is appended.
//  - Buttons also show an estimate (time, RAM) for the visible tab (live_estimate.js, parameters
//    from live_params.js), recomputed 300 ms after a field changes, when the tab changes, and when
//    the hardware (free RAM) changes, which is polled every 5 s. Backend text: textContent only.
"use strict";
(function (global) {
  const HARDWARE_MS = 5000;
  const isNode = typeof module !== "undefined" && module.exports;
  const { PARAMS } = isNode ? require("./live_params.js") : global.FerrumLiveParams;
  const Est = isNode ? require("./live_estimate.js") : global.FerrumLiveEstimate;

  function create(env) {
    const { doc, invoke, help, tooltip, view } = env;
    const setT = env.setTimeout || setTimeout;
    const clearT = env.clearTimeout || clearTimeout;
    const setI = env.setInterval || setInterval;
    const tips = tooltip.createTooltips(env.tooltipEnv || { document: doc });

    let hardware = null;
    let hardwareError = null;
    const helpKey = (el) => el.id || (el.dataset && el.dataset.help) || "";
    const { estimates, estimateVisible, schedule } = Est.create({ doc, invoke, help, tips, helpKey, setT, clearT });

    function content(el) {
      const entry = help.helpFor(helpKey(el));
      const mode = doc && doc.body && doc.body.getAttribute ? doc.body.getAttribute("data-mode") : undefined;
      const base = tooltip.contentFromHelp(entry, mode);
      if (!base || !help.isButton(entry) || entry.kind === undefined) return base;
      const id = helpKey(el);
      let extra;
      if (entry.kind === "instant") extra = [{ label: "Estimated time", text: "instant" }];
      else if (estimates[id] && estimates[id].error) extra = [{ label: "Estimated time", text: "not available (" + estimates[id].error + ")", tone: "warn" }];
      else if (estimates[id]) extra = view.estimateSections(estimates[id], hardware);
      else extra = [{ label: "Estimated time", text: "calculating..." }];
      const sections = base.sections.slice();
      const at = sections.findIndex((s) => s.label === "What it does") + 1;
      sections.splice(at, 0, ...extra); // right after "What it does"
      return { title: base.title, sections };
    }

    function attach(el) {
      if (help.helpFor(helpKey(el))) tips.attach(el, () => content(el));
      else if (el.getAttribute("data-tip")) {
        tips.attach(el, () => tooltip.contentFromTip(el.getAttribute("data-tip"), el.hasAttribute("data-tip-live") ? el.textContent : ""));
      }
    }

    function renderHardware() {
      const text = hardware ? view.hardwareLine(hardware) : hardwareError ? "Hardware unavailable (" + hardwareError + ")" : view.hardwareLine(null);
      for (const id of ["hwLine", "hwSystem"]) {
        const e = doc.getElementById(id);
        if (e) e.textContent = text; // #hwLine's tip shows it in full (data-tip-live)
      }
    }

    async function refreshHardware() {
      let before = hardware && hardware.ramAvailableMb;
      try {
        hardware = await invoke("hardware_info");
        hardwareError = null;
      } catch (e) {
        hardwareError = String(e && e.message ? e.message : e);
      }
      renderHardware();
      tips.refreshAll(); // descriptions mention the free RAM
      const now = hardware && hardware.ramAvailableMb;
      // Re-estimate only when something worth re-estimating changed.
      if (before === undefined || before === null || !now || Math.abs(now - before) / Math.max(before, 1) >= 0.01) {
        await estimateVisible();
      }
    }

    function start() {
      Array.from(doc.querySelectorAll("input,textarea,select,button,[data-tip]")).forEach(attach);
      Array.from(doc.querySelectorAll("input,textarea,select")).forEach((f) => {
        f.addEventListener("input", schedule);
        f.addEventListener("change", schedule);
      });
      Array.from(doc.querySelectorAll(".tab")).forEach((t) => t.addEventListener("click", schedule));
      renderHardware();
      const first = refreshHardware();
      setI(refreshHardware, HARDWARE_MS);
      return first;
    }

    return {
      start, attach, schedule, estimateVisible, refreshHardware, tips,
      hardware: () => hardware, estimates: () => estimates,
    };
  }

  const api = { create, PARAMS, DEBOUNCE_MS: Est.DEBOUNCE_MS, HARDWARE_MS };
  if (isNode) module.exports = api;
  else global.FerrumLive = api;
})(typeof window !== "undefined" ? window : globalThis);
