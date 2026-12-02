// app.js flows: Run in Ollama / LM Studio (G4): a refusal, Stop, and the tokenizer each model uses. Run with: node ui/tests/app_flows_runtime.test.js
"use strict";
const assert = require("node:assert");
const { TRAINED, settle, start, hidden, part } = require("./app_flows_harness.js");

part(module, "app_flows_runtime.test.js", async () => {
  // ── Run in Ollama / LM Studio (G4), continued: errors, Stop ──
  {
    // The refusal text of the backend is shown as it is (the Manual pointer included).
    const refusal = "/m/l.gguf: architecture 'llama': Ferrum exports only its own gpt2 models; for a llama GGUF write a Modelfile by hand (Manual 9.5)";
    const a = await start({ export_to_runtime: async () => { throw refusal; }, preview_runtime_export: async () => { throw refusal; } });
    a.set("rxPath", "/m/l.gguf");
    await a.click("rxOllama");
    assert.strictEqual(a.$("errRuntime").textContent, refusal);
    assert.strictEqual(a.$("rxStatus").textContent, "error");
    assert.strictEqual(a.$("rxOllama").disabled, false);
    await a.click("rxPreview");
    assert.strictEqual(a.$("errRuntime").textContent, refusal);

    let release;
    const b = await start({ export_to_runtime: () => new Promise((_, rej) => { release = rej; }), cancel_job: async () => true });
    b.set("rxPath", "/m/m.gguf");
    assert.ok(b.$("rxCancel").classList.contains("hidden"));
    b.$("rxLms").dispatch("click"); await settle(4);
    assert.ok(!b.$("rxCancel").classList.contains("hidden") && b.$("rxLms").disabled);
    await b.click("rxCancel");
    assert.deepStrictEqual(b.of("cancel_job")[0].args, { kind: "runtime_export" });
    release("export cancelled; nothing was run");
    await settle(6);
    assert.strictEqual(b.$("rxStatus").textContent, "stopped");
    assert.strictEqual(b.$("errRuntime").textContent, "");
    assert.ok(b.$("rxCancel").classList.contains("hidden") && !b.$("rxLms").disabled);
  }
  {
    // Training a BPE model offers it to this tab; a character-level one is not offered.
    const bpe = await start({ train_slm: async () => TRAINED });
    bpe.set("trCorpus", "/c.txt"); bpe.set("trModel", "/m/out.gguf");
    await bpe.click("trStart");
    assert.strictEqual(bpe.$("rxPath").value, "/m/out.gguf");
    const chars = await start({ train_slm: async () => ({ ...TRAINED, tokenizer: "character-level" }) });
    chars.set("trCorpus", "/c.txt"); chars.set("trModel", "/m/out.gguf");
    await chars.click("trStart");
    assert.strictEqual(chars.$("rxPath").value, "");
  }
});
