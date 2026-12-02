// How the real page uses settings.js: remembered fields, folders and the Evaluate table, and a
// page with blocked or absent storage. Run with: node ui/tests/settings_page.test.js
"use strict";
const assert = require("node:assert");
const { loadApp, settle } = require("./testapp.js");
const { S, memory, stored, EVAL, backend } = require("./settings_harness.js");

(async () => {
  // ── The real page ──
  {
    const m = memory();
    const a = loadApp({ backend, storage: m, dialogs: { open: "/home/me/corpora/a.txt", dir: "/home/me/out", save: "/home/me/o/x.json" } });
    await settle(8);
    const $ = (id) => a.doc.getElementById(id);
    // Editing a field is remembered.
    $("trEpochs").value = "12"; $("trEpochs").dispatch("input");
    $("evModel").value = "/m/x.gguf"; $("evText").value = "held out words"; $("evCtx").value = "0";
    $("evRun").dispatch("click"); await settle(6);
    assert.strictEqual($("evTable").querySelector("tbody").children.length, 1);
    $("dsFileBrowse").dispatch("click"); await settle(4);
    assert.strictEqual($("dsFile").value, "/home/me/corpora/a.txt");
    a.fireWindow("pagehide");
    const saved = stored(m);
    assert.strictEqual(saved.fields.trEpochs, "12");
    assert.strictEqual(saved.fields.evText, undefined);
    assert.strictEqual(saved.folders.open, "/home/me/corpora");
    assert.strictEqual(saved.evalRuns.length, 1);

    // A new start: fields, the table and the file dialog's starting folder come back.
    let dialogOpts = null;
    const b = loadApp({ backend, storage: m, dialogs: { open: "/home/me/corpora/b.txt" } });
    b.win.__TAURI__.dialog.open = async (o) => { dialogOpts = o; return "/home/me/corpora/b.txt"; };
    await settle(8);
    const $b = (id) => b.doc.getElementById(id);
    assert.strictEqual($b("trEpochs").value, "12");
    assert.strictEqual($b("evModel").value, "/m/x.gguf");
    assert.strictEqual($b("evText").value, "");
    assert.strictEqual($b("evTable").querySelector("tbody").children.length, 1);
    assert.ok($b("evTable").querySelector("tbody").children[0].innerHTML.includes("held-out"));
    // The estimates and pre-flight were asked with the restored values, not the defaults.
    const pf = b.calls.filter((c) => c.cmd === "preflight_train");
    assert.ok(pf.length && pf[0].args.params.epochs === 12, JSON.stringify(pf[0] && pf[0].args));
    $b("dsFileBrowse").dispatch("click"); await settle(4);
    assert.deepStrictEqual(JSON.parse(JSON.stringify(dialogOpts)), { multiple: false, directory: false, defaultPath: "/home/me/corpora" });

    // Save JSON after a restart works for the restored run.
    $b("evJsonPath").value = "/o/r.json";
    b.calls.length = 0;
    // (save_corpus has no fake: it must at least be attempted with the restored report)
    $b("evSaveJson").dispatch("click"); await settle(4);
    assert.ok(b.calls.some((c) => c.cmd === "save_corpus" && JSON.parse(c.args.text).x === 1));

    // Reset settings: link wipes the memory, the form and the table.
    $b("resetSettings").dispatch("click");
    assert.ok(Array.from($b("toasts").children).some((t) => /Settings reset/.test(t.textContent)));
    await settle(4);
    assert.strictEqual($b("trEpochs").value, "100");
    assert.strictEqual($b("evTable").querySelector("tbody").children.length, 0);
    assert.ok(!(S.KEY in m.data));
    // Clear table forgets the stored runs too.
    const mc = memory({ [S.KEY]: JSON.stringify({ version: 1, evalRuns: [EVAL] }) });
    const c = loadApp({ backend, storage: mc });
    await settle(8);
    assert.strictEqual(c.doc.getElementById("evTable").querySelector("tbody").children.length, 1);
    c.doc.getElementById("evClear").dispatch("click");
    assert.strictEqual(c.doc.getElementById("evTable").querySelector("tbody").children.length, 0);
    c.fireWindow("pagehide");
    assert.deepStrictEqual(stored(mc).evalRuns, []);
  }

  // A page with blocked or absent storage still starts and works.
  for (const storage of ["blocked", undefined]) {
    const a = loadApp({ backend, storage });
    await settle(8);
    const $ = (id) => a.doc.getElementById(id);
    assert.ok($("connDot").classList.contains("ok"));
    $("trEpochs").value = "3"; $("trEpochs").dispatch("input");
    a.fireWindow("pagehide");
    $("resetSettings").dispatch("click"); await settle(3);
    assert.strictEqual($("trEpochs").value, "100");
  }

  console.log("settings_page.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
