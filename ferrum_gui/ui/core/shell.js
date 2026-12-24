// The page frame: tab switching, the Browse buttons, the Stop buttons of the long jobs and the
// terminal dock. Everything it needs comes in through `env`.
"use strict";
(function (global) {
  function create(env) {
    const { $, doc, invoke, dialog, toast, settings, errText } = env;
    const bySel = (s) => Array.from(doc.querySelectorAll(s));

    // ── Tabs: a tablist with roving tabindex; arrows, Home and End move and activate ──
    const tabs = bySel(".tab");
    const isHidden = (t) => doc.body && doc.body.dataset && doc.body.dataset.mode === "beginner" && t.classList.contains("adv-only");
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        tabs.forEach((b) => {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", String(on));
          b.setAttribute("tabindex", on ? "0" : "-1");
        });
        bySel(".panel").forEach((p) => p.classList.remove("active"));
        $("panel-" + btn.dataset.tab).classList.add("active");
      });
      btn.addEventListener("keydown", (e) => {
        let i = global.FerrumA11y.nextTabIndex(e.key, tabs.indexOf(btn), tabs.length);
        if (i < 0) return;
        const step = e.key === "ArrowLeft" || e.key === "End" ? -1 : 1;
        for (let k = 0; k < tabs.length && isHidden(tabs[i]); k++) i = (i + step + tabs.length) % tabs.length;
        if (e.preventDefault) e.preventDefault();
        tabs[i].focus();
        tabs[i].click(); // so every click listener (pre-flight, estimates) sees the switch
      });
    });

    // ── File dialogs (Browse buttons) ──
    const asPath = (p) => (typeof p === "string" ? p : p.path || p);
    const fireInput = (el) => {
      if (typeof el.dispatchEvent === "function" && typeof Event === "function") el.dispatchEvent(new Event("input", { bubbles: true }));
      else if (typeof el.dispatch === "function") el.dispatch("input");
    };
    async function pick(kind, opts, folderKind, use) {
      if (!dialog) { toast("File dialog unavailable; type the path manually.", "info"); return; }
      try {
        const start = settings.folder(folderKind);
        const picked = await dialog[kind](start ? { ...opts, defaultPath: start } : opts);
        if (picked) {
          use(picked);
          const first = Array.isArray(picked) ? picked[0] : picked;
          if (first) settings.setFolder(folderKind, folderKind === "dir" ? asPath(first) : global.FerrumSettings.dirOf(asPath(first)));
        }
      } catch (e) { toast("dialog error: " + errText(e), "error"); }
    }
    const pickOne = (kind, opts, folderKind) => (targetId) => pick(kind, opts, folderKind, (f) => { const el = $(targetId); el.value = asPath(f); fireInput(el); });
    function pickAdd(targetId, directory) {
      return pick("open", { multiple: true, directory }, directory ? "dir" : "open", (picked) => {
        const paths = (Array.isArray(picked) ? picked : [picked]).map(asPath);
        if (!paths.length) return;
        const box = $(targetId);
        box.value = (box.value.trim() ? box.value.replace(/\n*$/, "\n") : "") + paths.join("\n");
        fireInput(box);
      });
    }
    const BROWSE = {
      ".browse": pickOne("open", { multiple: false, directory: false }, "open"),
      ".browse-save": pickOne("save", {}, "save"),
      ".browse-dir": pickOne("open", { multiple: false, directory: true }, "dir"),
      ".browse-add": (t) => pickAdd(t, false),
      ".browse-add-dir": (t) => pickAdd(t, true),
    };
    for (const [sel, fn] of Object.entries(BROWSE)) bySel(sel).forEach((b) => b.addEventListener("click", () => fn(b.dataset.target)));

    // ── Job control: a Stop button per long job, shown while it runs ──
    const stopAsked = {};
    function wireStop(btnId, kind) {
      $(btnId).addEventListener("click", async () => {
        stopAsked[kind] = true; $(btnId).disabled = true;
        try { await invoke("cancel_job", { kind }); } catch (e) { toast("Stop failed: " + errText(e), "error"); }
      });
    }
    function jobRunning(btnId, kind, on) { stopAsked[kind] = false; $(btnId).classList.toggle("hidden", !on); $(btnId).disabled = false; }
    const STOPS = { trCancel: "train", genCancel: "generate", ggCancel: "run", ftCancel: "finetune", exCancel: "export",
      dpCancel: "prepare", rxCancel: "runtime_export", tkCancel: "tokenize" };
    for (const [btnId, kind] of Object.entries(STOPS)) wireStop(btnId, kind);

    // ── Terminal (bottom dock) ──
    const termOut = $("termOut");
    function termLine(text, cls = "") {
      const div = doc.createElement("div");
      div.className = "line " + cls; div.textContent = text;
      termOut.appendChild(div);
      while (termOut.childElementCount > 2000) termOut.removeChild(termOut.firstChild);
      termOut.scrollTop = termOut.scrollHeight;
    }
    $("termClear").addEventListener("click", () => { termOut.textContent = ""; });
    return { jobRunning, stopAsked, termLine };
  }

  const api = { create };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumShell = api;
})(typeof window !== "undefined" ? window : globalThis);
