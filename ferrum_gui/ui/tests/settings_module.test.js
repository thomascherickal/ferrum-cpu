// settings.js on a stub page: the round trip and the flush on pagehide.
// Run with: node ui/tests/settings_module.test.js
"use strict";
const assert = require("node:assert");
const { S, memory, sleep, stored, page } = require("./settings_harness.js");

(async () => {
  // Round trip: change fields, save, a new page restores them.
  {
    const m = memory();
    const a = page(m);
    a.settings.restore();
    const defaultEpochs = a.$("trEpochs").value;
    a.$("trEpochs").value = "7";
    a.$("trCorpus").value = "/data/train.txt";
    a.$("trCosine").checked = !a.$("trCosine").checked;
    a.$("genStop").value = "END\n---";
    a.$("evText").value = "SECRET HELD-OUT TEXT";
    a.$("dsRaw").value = "WHOLE DOWNLOADED BOOK";
    a.$("dsHfToken").value = "hf_SECRET";
    a.$("trForce").checked = true;
    a.$("exQuant").value = "f16";
    a.$("trEpochs").dispatch("input");
    assert.strictEqual(m.sets, 0, "debounced: nothing written yet");
    await sleep(450);
    assert.strictEqual(m.sets, 1);
    const raw = m.data[S.KEY];
    for (const secret of ["SECRET", "WHOLE", "hf_"]) assert.ok(!raw.includes(secret), secret + " leaked into storage");
    assert.strictEqual(stored(m).version, 1);
    assert.strictEqual(stored(m).fields.trForce, undefined);

    const b = page(m);
    b.settings.restore();
    assert.strictEqual(b.$("trEpochs").value, "7");
    assert.strictEqual(b.$("trCorpus").value, "/data/train.txt");
    assert.strictEqual(b.$("trCosine").checked, a.$("trCosine").checked);
    assert.strictEqual(b.$("genStop").value, "END\n---");
    assert.strictEqual(b.$("exQuant").value, "f16");
    assert.strictEqual(b.$("evText").value, "");
    assert.strictEqual(b.$("dsRaw").value, "");
    assert.strictEqual(b.$("trForce").checked, false);

    // Reset: storage emptied, fields back at their defaults, no re-save of the defaults.
    const sets = m.sets;
    b.settings.reset();
    assert.ok(!(S.KEY in m.data));
    assert.strictEqual(b.$("trEpochs").value, defaultEpochs);
    assert.strictEqual(b.$("trCorpus").value, "");
    await sleep(450);
    assert.strictEqual(m.sets, sets, "reset must not write the defaults back");
    assert.ok(!(S.KEY in m.data));
  }

  // Flush on pagehide, without waiting for the debounce.
  {
    const m = memory();
    const a = page(m);
    a.settings.restore();
    a.$("trEpochs").value = "9";
    a.$("trEpochs").dispatch("change");
    a.pagehide();
    assert.strictEqual(stored(m).fields.trEpochs, "9");
  }

  console.log("settings_module.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
