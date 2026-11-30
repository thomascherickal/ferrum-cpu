// Help data part 07 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({

    // ── Fine-tune ─────────────────────────────────────────────────────────
    ftPath: {
      title: "GGUF file",
      what: "The Llama or Qwen model (.gguf) that you want to adapt to your own text.",
      how: "The model is loaded at full 32-bit precision because training needs exact numbers. Training state takes about 4 times the weights, and saving the checkpoint peaks near 12 times the weights, so keep to small models (hundreds of millions of parameters at most on a laptop).",
      beginner: "Fine-tuning starts from a model that already knows a language and teaches it your style or topic. It is far cheaper than training from nothing, but still heavy on a CPU.",
    },
    ftCorpus: {
      title: "Training corpus (.txt)",
      what: "The plain text file the model is fine-tuned on.",
      how: "It is tokenized with the model's own tokenizer. Every epoch trains on every overlapping window of Sequence length tokens, so the work grows quickly with corpus size: keep the text small (tens of kilobytes) on a CPU.",
      beginner: "This text is what the model will start sounding like. A few hundred well-chosen lines in the style you want beat a huge messy file.",
    },
    ftOut: {
      title: "Output checkpoint (.flck)",
      what: "Where the fine-tuned weights and optimizer state are saved, as a .flck file.",
      how: "Use it on the GGUF tab (Fine-tune checkpoint field) to run the tuned model or on the Export tab to write a new GGUF. It must differ from the model and the corpus files.",
      beginner: "The original model is never modified. The checkpoint only stores the changes your fine-tuning made.",
    },
    ftEpochs: {
      title: "Epochs",
      what: "How many passes over the corpus. Default 3, at least 1.",
      how: "Time grows in direct proportion. Few epochs (1 to 5) are usually enough; many epochs on a small file make the model memorize it.",
      beginner: "One epoch is one full read of your text. Fine-tuning needs far fewer than training from scratch because the model already knows the language.",
    },
    ftLr: {
      title: "Learning rate",
      what: "The step size of the AdamW optimizer. Default 0.0001; must be above 0.",
      how: "Fine-tuning wants gentle steps, typically 0.00001 to 0.0003. Too high and the model forgets what it knew; too low and nothing changes.",
      beginner: "The model is already good. Big changes would damage it, so you adjust it with small careful nudges.",
    },
    ftBatch: {
      title: "Batch size",
      what: "How many windows go into each update. Default 8, at least 1.",
      how: "Bigger batches use more memory and give fewer updates per epoch. It also caps the number of useful threads.",
      beginner: "The model learns from several snippets at once and averages what it learned.",
    },
    ftSeq: {
      title: "Sequence length",
      what: "Tokens per training window. Default 64, at least 2; it is capped by the model's own maximum context length.",
      how: "Longer windows teach longer-range patterns but cost proportionally more time and memory. Each epoch trains on every overlapping window, so cost scales with this number twice (more windows to process and longer ones).",
      beginner: "How much text the model reads in one go while learning. Short windows are fine for style and vocabulary.",
    },
    ftWarmup: {
      title: "Warmup steps (0 = off)",
      what: "Number of steps over which the learning rate climbs from zero to its full value, followed by a cosine decay to zero. 0 keeps a constant rate.",
      how: "A schedule of a few dozen warmup steps makes fine-tuning smoother. The total step count is computed from epochs, corpus size and batch size.",
      beginner: "Start slowly, then speed up, then slow down again at the end: a gentle ramp makes training more stable.",
    },
    ftClip: {
      title: "Grad clip (0 = off)",
      what: "Limits the size of each update (the global gradient norm). Default 1.0; 0 turns it off.",
      how: "Protects the pretrained weights from a sudden large correction. Leave at 1.0 unless you have a reason.",
      beginner: "A safety limiter on how hard a single mistake can push the model around.",
    },
    ftWd: {
      title: "Weight decay",
      what: "A mild pull of all weights toward zero in every step (AdamW). Default 0.",
      how: "Small values such as 0.01 reduce overfitting to a small corpus. Leave at 0 for short fine-tunes.",
      beginner: "A gentle reminder not to rely too strongly on any single number the model has stored.",
    },
    ftDropout: {
      title: "Dropout",
      what: "The share of neurons randomly switched off while training, from 0 to 0.95. Default 0.",
      how: "Helps when a small corpus makes the model memorize it. Only active while training.",
      beginner: "Studying with part of your memory randomly muted makes what you learn more robust.",
    },
    ftThreads: {
      title: "Threads (0 = auto)",
      what: "Worker threads for training. 0 uses Ferrum's default (the number of CPU cores).",
      how: "Each extra thread holds its own copy of the gradients, which costs RAM about the size of the weights. Speed-up is sub-linear: one measurement on a small model gave 2.1 times with 3 threads and 3.4 times with 8.",
      beginner: "More threads use more CPU cores at once so the run finishes sooner, until memory or the number of cores gets in the way.",
    },
    ftSeed: {
      title: "Seed",
      what: "Starting value of the random generator that shuffles the training windows. Default 1337.",
      how: "The same seed and settings reproduce the same fine-tune. It is ignored when resuming, because the saved random state is restored instead.",
      beginner: "Fixing the seed makes the shuffle repeatable so experiments can be compared.",
    },
    ftResume: {
      title: "Resume checkpoint (optional)",
      what: "A .flck file from an earlier fine-tune to continue, including the optimizer's memory.",
      how: "The new run starts from those weights and counts steps cumulatively. Leave empty for a fresh fine-tune of the base model. Must be a different file from the output.",
      beginner: "Like loading a save game and training some more.",
    },
    ftQat: {
      title: "Quantization-aware (int8) fine-tuning",
      what: "Fine-tunes while simulating 8-bit rounding of the weights.",
      how: "Choose it if you will export the result as an int8 or similar quantized file, so the tuned model keeps its quality after rounding. It costs some speed.",
      beginner: "Prepares the model to survive being compressed afterwards.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
