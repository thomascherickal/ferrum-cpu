// Help data part 11 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    evClear: {
      title: "Clear table",
      does: "Removes all rows from the evaluation table. No file is touched.",
      how: "It also forgets the stored copy of the table that would otherwise come back after a restart. After clearing, Save JSON has nothing to save until the next evaluation.",
      kind: "instant",
    },
    miInspect: {
      title: "Inspect / reload",
      does: "Reads the model file and shows its format, task, sizes, tokenizer and number of layers.",
      how: "It reads the file named in Model file and shows the result as cards below; a file that is not a valid Ferrum model shows an error instead. The file itself is never changed.",
      kind: "model_info",
    },
    ggInspect: {
      title: "Inspect",
      does: "Reads only the GGUF header and shows the architecture, shape, tokenizer and the RAM needed at int4, int8 and f32. Warns when the model exceeds this machine's estimated limits.",
      how: "The warning appears only after the Capable tab has measured this machine; until then a notice suggests running that check.",
      kind: "gguf_info",
    },
    ggRun: {
      title: "Run",
      does: "Loads the GGUF model at the chosen precision and generates text from the prompt. If a Capable check was done and the model looks too big, it asks first.",
      kind: "gguf_run",
      beginner: "On a CPU this is slow: the model must read all its weights for every token. The estimate adds loading, reading the prompt and writing the new tokens.",
    },
    ftRun: {
      title: "Fine-tune",
      does: "Adapts the GGUF model to your corpus with the AdamW optimizer and saves a .flck checkpoint, with live loss updates.",
      kind: "gguf_finetune",
      beginner: "Fine-tuning a real model on a CPU can take hours or days even for small corpora; the estimate shows what to expect and warns when RAM is short.",
    },
    exInspect: {
      title: "Inspect",
      does: "Reads only the GGUF header and shows its architecture, shape and the memory an export would need.",
      how: "The cards show architecture, GGUF version and tensor count, shape, tokenizer, the f32 memory an export loads and the free RAM. After a Capable check, an oversized model also opens a warning.",
      kind: "gguf_info",
    },
    exExport: {
      title: "Export",
      does: "Converts the model (with the fine-tune checkpoint applied, if given) to the chosen output type and writes a new GGUF file, with progress for each phase.",
      how: "It is disabled while an export runs. Cancel export stops it between phases and then nothing is written, but the final encode-and-write phase runs to completion. After a Capable check, a model over the limits opens a warning that asks first.",
      kind: "gguf_export",
    },
    capCheck: {
      title: "Check this machine",
      does: "Runs a short benchmark of memory speed and matrix-multiplication speed and estimates which model sizes this machine can load, train, fine-tune and run. In the release app the result also makes every time estimate in this window more accurate.",
      kind: "capability",
      beginner: "The numbers are rough upper bounds, not promises. Close other heavy programs for a fair reading.",
    },
    resetSettings: {
      title: "Reset settings",
      does: "Forgets everything the Studio remembered between runs (the values in the forms, the folders the file pickers start in and the Evaluate table) and puts every field back to its starting value. No file on disk is touched.",
      kind: "instant",
      beginner: "The Studio saves what you type in this browser profile so the next start looks the way you left it. This button wipes that memory and starts fresh.",
    },
    termClear: {
      title: "Clear",
      does: "Empties the Engine log panel. It does not affect any running job.",
      how: "New lines keep arriving after it: engine logs and messages from the Studio. The panel keeps only the latest 2000 lines on its own anyway.",
      kind: "instant",
    },
    ggWarnCancel: {
      title: "Cancel",
      does: "Closes the warning and does not run the oversized model.",
      how: "Escape does the same. After Inspect, cancelling only closes the dialog; before Run or Export it keeps the job from starting, and the status line reads cancelled.",
      kind: "instant",
    },
    ggWarnProceed: {
      title: "Proceed anyway",
      does: "Continues despite the warning that the model exceeds this machine's estimated limits. The job may be very slow or fail.",
      how: "After Inspect it only closes the dialog. Before Run or Export, the job starts as if no limit were crossed. The dialog lists every limit the model crosses.",
      kind: "instant",
    },
    capDialogClose: {
      title: "Close",
      does: "Closes the machine capability report. The numbers stay on the Capable tab.",
      how: "Escape closes it too. The bounds it measured stay in use: the GGUF and Export tabs check model sizes against them.",
      kind: "instant",
    },

    // Tabs
    // ── Serve: buttons ────────────────────────────────────────────────────
    svGenToken: {
      title: "Generate token",
      does: "Fills the token field with a new random token of 48 letters and digits made by your system's secure random generator, and shows it so you can copy it. Nothing is saved or sent anywhere.",
      kind: "instant",
      beginner: "Handy when you want a strong password but do not want to invent one. Copy it somewhere safe before you start the server.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
