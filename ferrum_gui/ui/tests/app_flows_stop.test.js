// app.js flows: the Stop buttons (G9) of Train and Generate. Run with: node ui/tests/app_flows_stop.test.js
"use strict";
const assert = require("node:assert");
const { TRAINED, settle, start, hidden, pending, part } = require("./app_flows_harness.js");

part(module, "app_flows_stop.test.js", async () => {
  // ── Stop buttons (G9): shown while a job runs, send cancel_job, report the stop ──
  {
    // Train: the Stop button appears, cancel_job("train") is sent, "stopped at step N" is shown.
    {
      const t = pending();
      const a = await start({ train_slm: () => t.p, cancel_job: async () => true });
      a.set("trCorpus", "/c.txt"); a.set("trModel", "/m.gguf");
      assert.ok(hidden(a, "trCancel"), "no Stop button before a job runs");
      a.$("trStart").dispatch("click"); await settle(4);
      assert.ok(!hidden(a, "trCancel"), "Stop button while training");
      await a.click("trCancel");
      assert.deepStrictEqual(a.of("cancel_job")[0].args, { kind: "train" });
      assert.strictEqual(a.$("trCancel").disabled, true, "asked once");
      t.release({ ...TRAINED, stopped: true, stoppedAtStep: 7 });
      await settle(6);
      assert.strictEqual(a.$("trStatus").textContent, "stopped at step 7");
      assert.ok(a.$("trResult").textContent.includes("Stopped at step 7"), a.$("trResult").textContent);
      assert.ok(a.$("trResult").textContent.includes("Saved 999 bytes"));
      assert.ok(hidden(a, "trCancel") && !a.$("trStart").disabled);
      assert.ok(a.$("toasts").children.some((x) => x.textContent.includes("stopped at step 7")));
      // A second start while one runs: the backend's message is shown as is.
      const b = await start({ train_slm: async () => { throw "a training job is already running"; } });
      b.set("trCorpus", "/c.txt"); b.set("trModel", "/m.gguf");
      await b.click("trStart");
      assert.strictEqual(b.$("errTrain").textContent, "a training job is already running");
      assert.ok(hidden(b, "trCancel"));
    }

    // Generate: Stop keeps the text so far and says "stopped".
    {
      const t = pending();
      const a = await start({ generate_slm: () => t.p, cancel_job: async () => true });
      a.set("genModel", "/m.gguf"); a.set("genSeed", "ab");
      a.$("genStart").dispatch("click"); await settle(3);
      assert.ok(!hidden(a, "genCancel"));
      await a.click("genCancel");
      assert.deepStrictEqual(a.of("cancel_job")[0].args, { kind: "generate" });
      t.release("abcd");
      await settle(6);
      assert.strictEqual(a.$("genStatus").textContent, "stopped (4 chars)");
      assert.strictEqual(a.$("genOut").textContent, "cd");
      assert.ok(hidden(a, "genCancel") && !a.$("genStart").disabled);
    }
  }
});
