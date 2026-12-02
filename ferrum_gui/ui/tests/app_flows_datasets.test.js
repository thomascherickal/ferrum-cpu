// app.js flows: the Datasets tab: sources, Clean, the dataset catalog. Run with: node ui/tests/app_flows_datasets.test.js
"use strict";
const assert = require("node:assert");
const { EVIL, settle, start, part } = require("./app_flows_harness.js");

part(module, "app_flows_datasets.test.js", async (captured) => {
  // ── Datasets ────────────────────────────────────────────────────────────
  {
    const a = await start({
      clean_text: async () => ({ cleaned: "hello", preview: "hello", chars: 5, bytes: 5, lines: 1, words: 1, uniqueChars: 4 }),
      save_corpus: async () => 5,
      download_text: async () => "downloaded text",
      read_text_file: async () => "file text",
    });
    await a.click("dsClean");
    assert.ok(a.$("errDsClean").textContent.includes("No raw text"));
    await a.click("dsSave");
    assert.ok(a.$("errDsSave").textContent.includes("Clean a corpus first"));

    a.set("dsRaw", "Hello  there");
    a.$("optLower").checked = true;
    await a.click("dsClean");
    assert.deepStrictEqual(a.of("clean_text")[0].args, {
      raw: "Hello  there",
      opts: { stripGutenberg: true, lowercase: true, collapseWhitespace: true, normalizePunctuation: true, stripControlChars: true, maxChars: 0 },
    });
    captured.clean_text = a.of("clean_text")[0].args;
    assert.strictEqual(a.$("dsPreview").value, "hello");
    assert.ok(a.$("dsStats").innerHTML.includes("chars <b>5</b>"), a.$("dsStats").innerHTML);

    await a.click("dsSave");
    assert.ok(a.$("errDsSave").textContent.includes("Output path is required"));
    a.set("dsOut", "/out/c.txt");
    await a.click("dsSave");
    assert.deepStrictEqual(a.of("save_corpus")[0].args, { text: "hello", path: "/out/c.txt" });
    assert.strictEqual(a.$("trCorpus").value, "/out/c.txt", "Train corpus prefilled");

    await a.click("dsDownload");
    assert.ok(a.$("errDsSource").textContent.includes("Source URL is required"));
    a.set("dsUrl", "https://example.com/a.txt"); a.set("dsMaxMb", "2");
    await a.click("dsDownload");
    assert.deepStrictEqual(a.of("download_text")[0].args, { url: "https://example.com/a.txt", maxBytes: 2 * 1024 * 1024 });
    assert.strictEqual(a.$("dsRaw").value, "downloaded text");
    a.set("dsFile", "/x.txt");
    await a.click("dsLoadFile");
    assert.strictEqual(a.$("dsRaw").value, "file text");
    assert.strictEqual(a.$("dsDownload").disabled, false);
  }

  // Dataset catalog: untrusted names are escaped, downloads fill the file field.
  {
    const a = await start({
      list_datasets: async () => [{ id: "x", name: EVIL, source: "huggingface", approxMb: 5, format: "txt", description: EVIL }],
      download_dataset: async () => ({ path: "/d/x.txt", bytes: 2 * 1024 * 1024, source: "huggingface" }),
      download_hf_file: async () => ({ path: "/d/f.txt", bytes: 1024 * 1024, source: "huggingface" }),
      download_kaggle_file: async () => ({ path: "/d/k.csv", bytes: 1024 * 1024, source: "kaggle" }),
    });
    const item = a.$("dsCatalog").querySelector(".catalog-item");
    assert.ok(item, "catalog rendered");
    const meta = item.children[0].innerHTML;
    assert.ok(!meta.includes("<img") && meta.includes("&lt;img"), meta);
    const btn = item.querySelector("button");
    btn.dispatch("click"); await settle(6);
    assert.ok(a.$("errDsCatalog").textContent.includes("Choose a download folder"));
    a.set("dsDestDir", "/d");
    btn.dispatch("click"); await settle(6);
    assert.deepStrictEqual(a.of("download_dataset")[0].args, { id: "x", destDir: "/d" });
    assert.strictEqual(a.$("dsFile").value, "/d/x.txt");
    // HF / Kaggle forms.
    a.set("dsHfRepo", "o/n"); a.set("dsHfFile", "f.txt"); a.set("dsHfToken", "  ");
    await a.click("dsHfDownload");
    assert.deepStrictEqual(a.of("download_hf_file")[0].args, { repo: "o/n", file: "f.txt", revision: null, destDir: "/d", hfToken: null });
    assert.strictEqual(a.$("dsFile").value, "/d/f.txt");
    a.set("dsKgRepo", "o/d"); a.set("dsKgFile", "k.csv");
    await a.click("dsKgDownload");
    assert.deepStrictEqual(a.of("download_kaggle_file")[0].args, { ownerSlug: "o/d", file: "k.csv", destDir: "/d" });
    assert.strictEqual(a.$("dsFile").value, "/d/k.csv");
  }
});
