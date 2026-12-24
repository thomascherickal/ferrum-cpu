// The Datasets tab: download or load raw text, the HuggingFace / Kaggle catalog, clean, save.
// Everything it needs from the page comes in through `env`. Text from the backend only reaches
// the page through textContent, `esc` or the escaped builders in escape.js.
"use strict";
(function (global) {
  const isNode = typeof module !== "undefined" && module.exports;
  const Bar = isNode ? require("./datasets_bar.js") : global.FerrumDatasetsBar;
  const Catalog = isNode ? require("./datasets_catalog.js") : global.FerrumDatasetsCatalog;
  const { fmtMb, utf8Len } = Bar;
  function create(env) {
    const { $, invoke, hasTauri, toast, setErr, clearErr, setBar, int, reqStr } = env;
    const { esc } = global.FerrumEscape;
    let cleanedCorpus = "";
    // Shared with datasets_bar.js and datasets_catalog.js (cleanTotal: bytes being cleaned).
    const st = { catalogButtons: [], barBusy: false, cleanTotal: 0 };
    const bar = Bar.create({ $, setBar }, st);
    const { barStart, barEnd, onDownloadProgress, onCleanProgress } = bar;
    $("dsDownload").addEventListener("click", async () => {
      clearErr("errDsSource");
      let started = false;
      try {
        const url = reqStr("dsUrl", "Source URL");
        const maxBytes = Math.max(1, int("dsMaxMb") || 8) * 1024 * 1024;
        toast("Downloading…"); started = barStart("starting...");
        const text = await invoke("download_text", { url, maxBytes });
        $("dsRaw").value = text;
        barEnd(true, `downloaded ${fmtMb(utf8Len(text))}`);
        toast(`Downloaded ${text.length.toLocaleString()} chars`, "ok");
      } catch (e) { if (started) barEnd(false); setErr("errDsSource", e); }
    });

    $("dsLoadFile").addEventListener("click", async () => {
      clearErr("errDsSource");
      try {
        const path = reqStr("dsFile", "File path");
        const text = await invoke("read_text_file", { path, maxBytes: null });
        $("dsRaw").value = text;
        toast(`Loaded ${text.length.toLocaleString()} chars`, "ok");
      } catch (e) { setErr("errDsSource", e); }
    });

    // ── Dataset catalog (HuggingFace / Kaggle) ── datasets_catalog.js
    const { loadCatalog } = Catalog.create(env, bar, st);
    // Populate the catalog on startup (best-effort).
    if (hasTauri) loadCatalog();

    $("dsClean").addEventListener("click", async () => {
      clearErr("errDsClean");
      let started = false;
      try {
        const raw = $("dsRaw").value;
        if (!raw.trim()) throw new Error("No raw text — download, load, or paste first");
        const opts = {
          stripGutenberg: $("optGutenberg").checked,
          lowercase: $("optLower").checked,
          collapseWhitespace: $("optCollapse").checked,
          normalizePunctuation: $("optPunct").checked,
          stripControlChars: $("optControl").checked,
          maxChars: Math.max(0, int("optMaxChars") || 0),
        };
        st.cleanTotal = utf8Len(raw);
        started = barStart("starting...");
        const r = await invoke("clean_text", { raw, opts });
        barEnd(true, `cleaned ${fmtMb(st.cleanTotal)}`);
        cleanedCorpus = r.cleaned;
        $("dsPreview").value = r.preview;
        $("dsStats").innerHTML =
          `chars <b>${esc(r.chars.toLocaleString())}</b> · words <b>${esc(r.words.toLocaleString())}</b> · ` +
          `lines <b>${esc(r.lines.toLocaleString())}</b> · bytes <b>${esc(r.bytes.toLocaleString())}</b> · ` +
          `char-vocab <b>${esc(r.uniqueChars)}</b>`;
        toast("Cleaned. char-level vocab = " + r.uniqueChars, "ok");
      } catch (e) { if (started) barEnd(false); setErr("errDsClean", e); }
    });
    $("dsSave").addEventListener("click", async () => {
      clearErr("errDsSave");
      try {
        if (!cleanedCorpus) throw new Error("Clean a corpus first");
        const path = reqStr("dsOut", "Output path");
        const n = await invoke("save_corpus", { text: cleanedCorpus, path });
        toast(`Saved ${n.toLocaleString()} bytes → ${path}`, "ok");
        // Convenience: prefill the Train corpus field.
        if (!$("trCorpus").value) $("trCorpus").value = path;
      } catch (e) { setErr("errDsSave", e); }
    });

    if ($("btnGoTrain")) {
      $("btnGoTrain").addEventListener("click", () => {
        const path = $("dsOut").value.trim() || $("dsFile").value.trim();
        if (path) $("trCorpus").value = path;
        $("tab-train").click();
      });
    }

    return { onDownloadProgress, onCleanProgress };
  }

  const api = { create };
  if (isNode) module.exports = api;
  else global.FerrumDatasetsTab = api;
})(typeof window !== "undefined" ? window : globalThis);
