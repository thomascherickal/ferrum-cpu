// app.js flows: the Stop buttons (G9) of the GGUF run, Fine-tune and Export. Run with: node ui/tests/app_flows_stop_gguf.test.js
"use strict";
const assert = require("node:assert");
const { settle, start, hidden, pending, part } = require("./app_flows_harness.js");

part(module, "app_flows_stop_gguf.test.js", async () => {
  // ── Stop buttons (G9), continued ──
  {
    // GGUF run: stopped result, and a cancel before any text is not an error.
    {
      const t = pending();
      const a = await start({ run_gguf: () => t.p, cancel_job: async () => true });
      a.set("ggPath", "/g.gguf"); a.set("ggPrompt", "hi");
      a.$("ggRun").dispatch("click"); await settle(3);
      await a.click("ggCancel");
      assert.deepStrictEqual(a.of("cancel_job")[0].args, { kind: "run" });
      t.release({ text: "hi the", promptTokens: 1, generated: 2, seconds: 1, tokensPerSec: 2, stopped: true });
      await settle(6);
      assert.ok(a.$("ggStatus").textContent.startsWith("stopped — 2 tokens"), a.$("ggStatus").textContent);
      assert.ok(hidden(a, "ggCancel"));
      const t2 = pending();
      const b = await start({ run_gguf: () => t2.p, cancel_job: async () => true });
      b.set("ggPath", "/g.gguf"); b.set("ggPrompt", "hi");
      b.$("ggRun").dispatch("click"); await settle(3);
      await b.click("ggCancel");
      t2.p.catch(() => {});
      t2.release(Promise.reject("cancelled before any text was produced"));
      await settle(6);
      assert.strictEqual(b.$("ggStatus").textContent, "stopped before any text was produced");
      assert.strictEqual(b.$("errGguf").textContent, "");
    }

    // Fine-tune: stopped result keeps the checkpoint.
    {
      const t = pending();
      const a = await start({ finetune_gguf: () => t.p, cancel_job: async () => true });
      a.set("ftPath", "/g.gguf"); a.set("ftCorpus", "/c.txt"); a.set("ftOut", "/o.flck");
      a.$("ftRun").dispatch("click"); await settle(3);
      assert.ok(!hidden(a, "ftCancel"));
      await a.click("ftCancel");
      assert.deepStrictEqual(a.of("cancel_job")[0].args, { kind: "finetune" });
      t.release({ outPath: "/o.flck", epochs: 1, firstLoss: 3, finalLoss: 2.5, seconds: 1, tokens: 99, steps: 12, bytes: 64, stopped: true });
      await settle(6);
      assert.strictEqual(a.$("ftStatus").textContent, "stopped at step 12");
      assert.ok(a.$("ftResult").textContent.includes("checkpoint so far was saved"));
      assert.strictEqual(a.$("ggResume").value, "/o.flck", "the stopped checkpoint is offered on the GGUF tab");
      assert.ok(hidden(a, "ftCancel"));
    }

    // Export: a cancel is reported as cancelled, not as a failure.
    {
      const t = pending();
      const a = await start({ export_gguf: () => t.p, cancel_job: async () => true });
      a.set("exPath", "/g.gguf"); a.set("exOut", "/out.gguf");
      a.$("exExport").dispatch("click"); await settle(3);
      assert.ok(!hidden(a, "exCancel"));
      await a.click("exCancel");
      assert.deepStrictEqual(a.of("cancel_job")[0].args, { kind: "export" });
      t.p.catch(() => {});
      t.release(Promise.reject("export cancelled; no file was written"));
      await settle(6);
      assert.strictEqual(a.$("exStatus").textContent, "cancelled; nothing was written");
      assert.strictEqual(a.$("errExport").textContent, "");
      assert.ok(hidden(a, "exCancel") && !a.$("exExport").disabled);
    }
  }
});
