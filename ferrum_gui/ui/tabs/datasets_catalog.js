// The Datasets tab's catalog block: the HuggingFace / Kaggle dataset list with a Download button
// per entry, and the direct HuggingFace and Kaggle file downloads. `bar` is datasets_bar.js bound
// to the tab, `st` the tab's shared state ({ catalogButtons, barBusy }).
"use strict";
(function (global) {
  function create(env, bar, st) {
    const { $, doc, invoke, toast, setErr, clearErr, reqStr, getLive } = env;
    const { catalogMeta } = global.FerrumEscape;
    const { barStart, barEnd } = bar;

    function destDir() {
      const d = $("dsDestDir").value.trim();
      if (!d) throw new Error("Choose a download folder first");
      return d;
    }

    // After a dataset lands on disk, point the local-file loader at it so it flows
    // straight into the clean pipeline.
    function afterDownload(res) {
      const mb = (res.bytes / (1024 * 1024)).toFixed(2);
      $("dsFile").value = res.path;
      barEnd(true, `downloaded ${mb} MB from ${res.source}`);
      toast(`Downloaded ${mb} MB from ${res.source} → ${res.path}. Click “Load file”.`, "ok");
    }

    function renderCatalog(list) {
      const box = $("dsCatalog");
      box.textContent = "";
      st.catalogButtons = [];
      if (!list.length) { box.textContent = "No datasets listed."; return; }
      for (const d of list) {
        const card = doc.createElement("div");
        card.className = "catalog-item";
        const meta = doc.createElement("div");
        meta.innerHTML = catalogMeta(d);
        const btn = doc.createElement("button");
        btn.textContent = "Download";
        btn.dataset.help = "dsCatalogDownload";
        btn.disabled = st.barBusy;
        st.catalogButtons.push(btn);
        const live = getLive();
        if (live) live.attach(btn);
        btn.addEventListener("click", async () => {
          clearErr("errDsCatalog");
          let started = false;
          try {
            const dir = destDir();
            toast(`Downloading ${d.name}…`); started = barStart("starting...");
            const res = await invoke("download_dataset", { id: d.id, destDir: dir });
            afterDownload(res);
          } catch (e) { if (started) barEnd(false); setErr("errDsCatalog", e); }
        });
        card.appendChild(meta);
        card.appendChild(btn);
        box.appendChild(card);
      }
    }

    async function loadCatalog() {
      try {
        renderCatalog(await invoke("list_datasets"));
      } catch (e) { setErr("errDsCatalog", e); }
    }

    $("dsCatalogLoad").addEventListener("click", loadCatalog);

    $("dsHfDownload").addEventListener("click", async () => {
      clearErr("errDsCatalog");
      let started = false;
      try {
        const repo = reqStr("dsHfRepo", "HuggingFace repo");
        const file = reqStr("dsHfFile", "File");
        const hfToken = $("dsHfToken").value.trim() || null;
        const dir = destDir();
        toast("Downloading from HuggingFace…"); started = barStart("starting...");
        const res = await invoke("download_hf_file", { repo, file, revision: null, destDir: dir, hfToken });
        afterDownload(res);
      } catch (e) { if (started) barEnd(false); setErr("errDsCatalog", e); }
    });

    $("dsKgDownload").addEventListener("click", async () => {
      clearErr("errDsCatalog");
      let started = false;
      try {
        const ownerSlug = reqStr("dsKgRepo", "Kaggle owner/slug");
        const file = reqStr("dsKgFile", "File");
        const dir = destDir();
        toast("Downloading from Kaggle…"); started = barStart("starting...");
        const res = await invoke("download_kaggle_file", { ownerSlug, file, destDir: dir });
        afterDownload(res);
      } catch (e) { if (started) barEnd(false); setErr("errDsCatalog", e); }
    });

    return { loadCatalog };
  }

  const api = { create };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumDatasetsCatalog = api;
})(typeof window !== "undefined" ? window : globalThis);
