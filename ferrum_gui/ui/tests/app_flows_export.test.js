// app.js flows: the Export tab and Run in Ollama / LM Studio (preview, the run buttons). Run with: node ui/tests/app_flows_export.test.js
"use strict";
const assert = require("node:assert");
const { start, hidden, part } = require("./app_flows_harness.js");

part(module, "app_flows_export.test.js", async (captured) => {
  // ── Export ──────────────────────────────────────────────────────────────
  {
    const a = await start({ export_gguf: async () => ({ outPath: "/out.gguf", bytes: 2048, seconds: 1.25, tensorSummary: "3× Q8_0, 2× F32" }) });
    await a.click("tab-export");
    a.set("exPath", "/g.gguf");
    await a.click("exExport");
    assert.ok(a.$("errExport").textContent.includes("Output file is required"));
    a.set("exOut", "/out.gguf"); a.set("exResume", "/t.flck");
    await a.click("exExport");
    captured.export_gguf = a.of("export_gguf")[0].args.params;
    assert.deepStrictEqual(a.of("export_gguf")[0].args.params, { modelPath: "/g.gguf", outPath: "/out.gguf", quant: "q8_0", resume: "/t.flck", force: false, verbose: false });
    a.$("exVerbose").checked = true;
    await a.click("exExport");
    assert.strictEqual(a.of("export_gguf")[1].args.params.verbose, true, "the Verbose box is sent");
    assert.ok(a.$("exResult").textContent.includes("tensors: 3× Q8_0, 2× F32"));
    a.emit("export-progress", "encoding + writing (q8_0)…");
    assert.strictEqual(a.$("exStatus").textContent, "encoding + writing (q8_0)…");
  }

  // ── Run in Ollama / LM Studio (G4): preview, the three run buttons, errors, Stop ──
  {
    const PV = (target) => ({ target, ran: false, modelfile: target === "ollama" ? "FROM \"/m/m.gguf\"\nPARAMETER num_ctx 64\n" : null,
      commands: target === "ollama" ? ["/bin/ollama create ferrum-model -f \"<temporary Modelfile>\""] : ["/bin/lms import -y -l --user-repo ferrum/m /m/m.gguf", "/bin/lms ls --json"],
      tool: target === "ollama" ? "/bin/ollama" : null, toolError: target === "ollama" ? null : "cannot find 'lms'", written: null, output: "", key: null, summary: "nothing was run" });
    const RAN = { ...PV("ollama"), ran: true, commands: ["/bin/ollama create ferrum-model -f /tmp/x.Modelfile"], output: "success\n", summary: "exported to Ollama as 'ferrum-model'  (try: ollama run ferrum-model)" };
    const a = await start({
      preview_runtime_export: async (args) => PV(args.params.target),
      export_to_runtime: async (args) => (args.params.target === "lmstudio"
        ? { ...PV("lmstudio"), ran: true, key: "ferrum/m", tool: "/bin/lms", toolError: null, summary: "imported into LM Studio as modelKey 'ferrum/m'  (try: lms load ferrum/m)" }
        : args.params.modelfileOut ? { ...PV("ollama"), written: args.params.modelfileOut, summary: "wrote " + args.params.modelfileOut + "; nothing was run" } : RAN),
    });
    await a.click("tab-export");
    for (const id of ["rxPreview", "rxOllama", "rxLms", "rxWriteModelfile"]) {
      await a.click(id);
      assert.strictEqual(a.$("errRuntime").textContent, "Ferrum model (.gguf) is required", id);
    }
    assert.strictEqual(a.of("export_to_runtime").length + a.of("preview_runtime_export").length, 0, "nothing is sent for an invalid form");
    a.set("rxPath", "/m/m.gguf");
    await a.click("rxWriteModelfile");
    assert.strictEqual(a.$("errRuntime").textContent, "Modelfile to write is required");
    a.set("rxName", "  "); await a.click("rxOllama");
    assert.strictEqual(a.$("errRuntime").textContent, "Ollama model name is required");
    a.set("rxName", "ferrum-model");

    // Preview: both targets, nothing run, the Modelfile shown verbatim.
    await a.click("rxPreview");
    const pv = a.of("preview_runtime_export");
    assert.deepStrictEqual(pv.map((c) => c.args.params.target), ["ollama", "lmstudio"]);
    captured.preview_runtime_export = pv[0].args.params;
    assert.strictEqual(a.$("rxModelfile").value, "FROM \"/m/m.gguf\"\nPARAMETER num_ctx 64\n");
    const text = a.$("rxResult").textContent;
    assert.ok(text.includes("Ollama: tool /bin/ollama") && text.includes("LM Studio: tool not found (cannot find 'lms')") && text.includes("/bin/lms ls --json") && text.endsWith("Nothing was run."), text);
    assert.strictEqual(a.of("export_to_runtime").length, 0);

    // Export to Ollama: the exact arguments, the result and the tool's output.
    a.set("rxOllamaBin", " /bin/ollama ");
    await a.click("rxOllama");
    const sent = a.of("export_to_runtime")[0].args.params;
    captured.export_to_runtime = sent;
    assert.deepStrictEqual(sent, { modelPath: "/m/m.gguf", target: "ollama", name: "ferrum-model", repo: "", bin: "/bin/ollama", modelfileOut: "" });
    assert.ok(a.$("rxResult").textContent.includes("exported to Ollama as 'ferrum-model'") && a.$("rxResult").textContent.includes("ran: /bin/ollama create") && a.$("rxResult").textContent.includes("output: success"), a.$("rxResult").textContent);
    assert.strictEqual(a.$("rxStatus").textContent, "done");
    assert.ok(a.$("rxOllama").disabled === false && a.$("rxCancel").classList.contains("hidden"));

    // LM Studio: its own tool field and repo, none of the Ollama fields.
    a.set("rxLmsBin", "/bin/lms"); a.set("rxRepo", "me/m");
    await a.click("rxLms");
    assert.deepStrictEqual(a.of("export_to_runtime")[1].args.params, { modelPath: "/m/m.gguf", target: "lmstudio", name: "", repo: "me/m", bin: "/bin/lms", modelfileOut: "" });
    assert.ok(a.$("rxResult").textContent.includes("modelKey 'ferrum/m'"));

    // Write the Modelfile only: no tool involved, and the result says nothing ran.
    a.set("rxModelfileOut", "/o/x.Modelfile");
    await a.click("rxWriteModelfile");
    const wm = a.of("export_to_runtime")[2].args.params;
    assert.strictEqual(wm.modelfileOut, "/o/x.Modelfile");
    assert.ok(a.$("rxResult").textContent.startsWith("wrote /o/x.Modelfile; nothing was run") && a.$("rxResult").textContent.includes("would run:"), a.$("rxResult").textContent);
  }
});
