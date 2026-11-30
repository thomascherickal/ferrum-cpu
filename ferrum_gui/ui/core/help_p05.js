// Help data part 05 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    genStop: {
      title: "Stop strings (one per line)",
      what: "Text that ends generation as soon as the model writes it. The stop text itself is not part of the output. Empty lines are ignored.",
      how: "Type one stop string per line. Write \\n for a new line, \\t for a tab and \\\\ for a backslash, because a real new line would start the next stop string. Needs a BPE model (a vocabulary of 256 or more).",
      beginner: "Handy to cut the text at the end of a sentence or a paragraph instead of letting the model ramble on.",
    },
    genStream: {
      title: "Stream output live",
      what: "Shows the text piece by piece as it is produced instead of all at once at the end.",
      how: "The final text always matches the non-streaming result. Streaming only changes how it appears; it does not make generation faster.",
      beginner: "Like watching someone type rather than waiting for the finished letter.",
    },
    genVerbose: {
      title: "Verbose",
      what: "Sends extra diagnostic lines from the engine to the Engine log while generating.",
      how: "Mostly useful for debugging. It does not change the text that is generated.",
      beginner: "'Verbose' means the program explains what it is doing in more detail.",
    },

    // ── Evaluate ──────────────────────────────────────────────────────────
    evModel: {
      title: "Model",
      what: "The .gguf model to score. Each Evaluate press adds one row, so you can compare several models in one table.",
      how: "Works with models trained on the Train tab (the Train tab fills in the path after a run) and with imported Llama or Qwen .gguf files, which are scored like the eval-gguf command: the options in the box below apply to those only.",
      beginner: "Evaluating asks 'how surprised is the model by text it has never seen?'. Less surprise means a better model.",
    },
    evFile: {
      title: "Held-out text file",
      what: "A text file the model was not trained on, used to measure how well it generalises.",
      how: "If you also paste text in the box below, the pasted text is used and this file is ignored. The score is computed over every token with a sliding window; time is proportional to the text length.",
      beginner: "It is the exam paper. If the model saw these exact pages during training the score would be fake, so use text you set aside beforehand.",
    },
    evTestFile: {
      title: "Test text file (optional)",
      what: "A second text file, scored the same way and added to the table as its own 'test' row next to the held-out row.",
      how: "Use it when you split your data into three parts: training text, held-out text for choosing settings (the file above) and a final test file you only look at once. Leave it empty to score just one text.",
      beginner: "Think of the held-out file as practice exams and the test file as the final exam. Keeping them separate stops you from fooling yourself by tuning against the final one.",
    },
    evLossy: {
      title: "Decode invalid UTF-8 lossily",
      what: "When ticked, bytes in a text file that are not valid UTF-8 are replaced by a placeholder character instead of the file being refused.",
      how: "Off by default: a file with broken bytes is rejected with a clear message. The pasted-text box is always valid text. Replaced bytes change the text slightly, so the bits per byte differs a little from the original.",
      beginner: "Computers store text as bytes. If a file is damaged or in another encoding some bytes make no sense; lossy mode swaps those for a question-mark-like symbol so you can still get a score.",
    },
    evQuant: {
      title: "Precision (imported GGUF)",
      what: "How the weights of an imported Llama or Qwen model are held in memory while scoring: f32, int8 or int4. Ignored for Ferrum models. Default f32.",
      how: "f32 is exact and needs the most RAM. int8 and int4 use much less memory but round the weights, so the perplexity is slightly worse than the true value. Applying a fine-tune checkpoint always uses f32.",
      beginner: "Quantization stores each number with fewer bits, like saving a photo at lower quality: smaller and faster, slightly less exact. For a trustworthy score use f32 if it fits in your RAM.",
    },
    evCtx: {
      title: "Window tokens (0 = auto)",
      what: "How many tokens the imported model reads at once while scoring. 0 means the smaller of 512 and the model's own limit. Ignored for Ferrum models.",
      how: "Long texts are scored in overlapping windows so every token still gets history. A bigger window gives each token more context but takes more memory and time; it can never exceed the model's context length.",
      beginner: "The window is how much of the text the model can look at in one go, like the size of its short-term memory.",
    },
    evResume: {
      title: "Fine-tune checkpoint (imported GGUF)",
      what: "An optional .flck file from the Fine-tune tab. Its trained weights are applied to the imported model before scoring, so you can measure what fine-tuning changed. Ignored for Ferrum models.",
      how: "Score the same text once without and once with the checkpoint and compare the two rows. The model is loaded in f32 when a checkpoint is applied, which needs more RAM.",
      beginner: "A checkpoint is a save game of the fine-tuning. Loading it shows how well the tuned model does on text it has not seen.",
    },
    evForce: {
      title: "Load even if it may exceed available RAM",
      what: "Skips the safety check that refuses to load an imported model estimated to need more than 90 percent of your free RAM.",
      how: "Leave it off unless you know better: a model that does not fit makes the computer swap to disk and become very slow, or the load fails. A smaller precision is usually the better fix.",
      beginner: "The check protects you from freezing your computer. Ticking this box says 'I understand, try anyway'.",
    },
    evJsonPath: {
      title: "Save JSON to",
      what: "Where the Save JSON button writes the result of the latest evaluation.",
      how: "The file has the same keys as the command line's eval --json: perplexity, cross_entropy_nats, bits_per_token, bits_per_byte, tokens, bytes and seconds. If a test file was scored too, the file holds held_out and test objects with those keys.",
      beginner: "JSON is a plain-text format that other programs and spreadsheets can read, handy for keeping a record of your results.",
    },
    evText: {
      title: "Paste held-out text",
      what: "Text pasted here is scored instead of the file above (pasted text takes priority when both are given).",
      how: "Good for a quick test with a paragraph. For a meaningful number use at least a few thousand characters of unseen text, written in the same style as the training data.",
      beginner: "The result is perplexity: roughly 'how many words the model is torn between at each step'. 1 would be perfect; a model that learned nothing scores about its vocabulary size.",
    },

    // ── Models ────────────────────────────────────────────────────────────
    miPath: {
      title: "Model file",
      what: "The path of a Ferrum .gguf model to look inside.",
      how: "Inspect shows format, task, input and output sizes, tokenizer, number of BPE merges and layers. Nothing is changed. Use the GGUF tab for imported Llama or Qwen files.",
      beginner: "A quick way to check what a model file contains before using it, like looking at the label on a jar.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
