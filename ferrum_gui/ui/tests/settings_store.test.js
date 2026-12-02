// settings.js on a stub page: folders, bad stored values, corrupted JSON and storage that throws.
// Run with: node ui/tests/settings_store.test.js
"use strict";
const assert = require("node:assert");
const { S, html, memory, stored, page } = require("./settings_harness.js");
const { documentFromHtml } = require("./testdom.js");

(async () => {
  // Folders: kept per dialog kind, only well-formed ones, and saved.
  {
    const m = memory();
    const a = page(m);
    a.settings.restore();
    assert.strictEqual(a.settings.folder("open"), undefined);
    a.settings.setFolder("open", "/home/me/data");
    a.settings.setFolder("save", "");
    a.settings.setFolder("bogus", "/x");
    a.settings.setFolder("dir", 5);
    a.pagehide();
    assert.deepStrictEqual(stored(m).folders, { open: "/home/me/data" });
    assert.strictEqual(page(m).settings.folder("open"), "/home/me/data");
  }

  // Bad stored values are ignored field by field; a select keeps its default for an unknown option.
  {
    const m = memory({
      [S.KEY]: JSON.stringify({ version: 1, fields: { trEpochs: 5, trCosine: "yes", exQuant: "no-such-type", trCorpus: "/ok.txt", gone: "x" } }),
    });
    const a = page(m);
    const defQuant = a.$("exQuant").value, defEpochs = a.$("trEpochs").value, defCos = a.$("trCosine").checked;
    a.settings.restore();
    assert.strictEqual(a.$("trEpochs").value, defEpochs);
    assert.strictEqual(a.$("trCosine").checked, defCos);
    assert.strictEqual(a.$("exQuant").value, defQuant);
    assert.strictEqual(a.$("trCorpus").value, "/ok.txt");
  }

  // Corrupted JSON and storage that throws: no exception, defaults, and saving does not fail.
  {
    const bad = memory({ [S.KEY]: "{not json" });
    const a = page(bad);
    const def = a.$("trEpochs").value;
    a.settings.restore();
    assert.strictEqual(a.$("trEpochs").value, def);
    a.$("trEpochs").value = "3"; a.settings.save();
    assert.strictEqual(stored(bad).fields.trEpochs, "3", "a good save replaces the junk");

    const throws = { getItem() { throw new Error("denied"); }, setItem() { throw new Error("quota"); }, removeItem() { throw new Error("denied"); } };
    const b = page(throws);
    b.settings.restore();
    b.$("trEpochs").value = "4"; b.settings.save(); b.settings.setFolder("open", "/x"); b.settings.addEvalRun([{ label: "x" }]);
    b.settings.reset();
    assert.strictEqual(b.$("trEpochs").value, def);

    const none = page(null); // no storage at all
    none.settings.restore(); none.settings.save(); none.settings.reset();
    const blocked = page(undefined);
    blocked.settings.restore();
    const getter = S.create({ doc: documentFromHtml(html), getStorage() { throw new Error("SecurityError"); } });
    getter.restore(); getter.save(); getter.reset();
    assert.deepStrictEqual(getter.evalRuns(), []);
  }

  console.log("settings_store.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
