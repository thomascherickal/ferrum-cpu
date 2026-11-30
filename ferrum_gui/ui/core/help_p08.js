// Help data part 08 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    ftMaxSeconds: {
      title: "Max seconds (empty = off)",
      what: "A time budget for the fine-tune, in seconds (fractions allowed). Training stops cleanly after the optimizer step that crosses it. Empty means no budget; 0 or a negative number is refused.",
      how: "The checkpoint so far is still written, so setting Resume checkpoint to it continues the run later. It is the same as the command-line --max-seconds flag, and the Stop button ends a run the same way.",
      beginner: "A kitchen timer for training: set 600 and the program stops after about ten minutes and keeps what it learned, instead of running for hours.",
    },
    ftSample: {
      title: "Generate a sample afterwards",
      what: "After the fine-tune finishes, the tuned model writes a short piece of text, shown in the result box, so you can see at once what training changed.",
      how: "It starts from the model's start token and uses the temperature and length below. It is skipped when you press Stop. It is the same as the command-line --sample flag and does not change the saved checkpoint.",
      beginner: "A quick taste test: the freshly trained model says a few words so you can judge whether it learned your style.",
    },
    ftTemp: {
      title: "Sample temperature",
      what: "How adventurous the sample text is. 0 always picks the most likely next token; higher numbers pick less likely tokens more often. It must be 0 or more and only matters with the sample box ticked.",
      how: "Around 0.8 is a balanced default; use 0 for a repeatable, greedy sample. It is the command-line --temp flag, and a negative or non-numeric value is refused before training starts.",
      beginner: "A creativity dial: low is safe and repetitive, high is surprising but sometimes nonsense.",
    },
    ftSampleTokens: {
      title: "Sample tokens",
      what: "The length of the sample text, counted in tokens (word pieces). The sample may end sooner if the model emits its end-of-text token. It only matters with the sample box ticked.",
      how: "48 is the default, the same as the command-line --max flag. Longer samples take proportionally longer to generate on the CPU, and the length never affects the checkpoint that is saved.",
      beginner: "How many word pieces the model may write in its sample; more tokens means a longer passage.",
    },
    ftVerbose: {
      title: "Verbose",
      what: "Streams the engine's internal diagnostic lines into the Engine log panel at the bottom of the window while this fine-tune runs.",
      how: "This is the engine's internal trace, so it can be chatty and slightly slows the run. The progress bar and result summary do not need it. It does not change the produced model or file.",
      beginner: "'Verbose' means chatty. Handy to see that the job is alive and what it is doing.",
    },
    ftForce: {
      title: "Train even if the estimate exceeds available RAM",
      what: "Skips the guard that refuses to start when the estimated training memory is above 90 percent of free RAM.",
      how: "The guard counts 4 times the f32 weights, but saving the checkpoint can peak near 12 times, so a forced run on a large model usually ends up swapping or failing. Use only on purpose.",
      beginner: "If training does not fit into RAM, the computer slows to a crawl or the program is killed.",
    },

    // ── Export ────────────────────────────────────────────────────────────
    exPath: {
      title: "Source GGUF",
      what: "The Llama or Qwen .gguf file to convert.",
      how: "Inspect shows its shape and the RAM an f32 load needs. The whole model is loaded at f32 for the export, then re-encoded.",
      beginner: "Export writes a new copy of the model, in the format you choose. The original file is left alone.",
    },
    exQuant: {
      title: "Output type",
      what: "The number format of the weights in the new file: q8_0, q4_k, q5_k, q6_k, q4_0, q4_1, q8_1, f16 or f32.",
      how: "Lower bit counts give smaller files and faster loading at some quality loss: q8_0 is high quality, q4_k small and modern, q6_k near-lossless. f16 and f32 are lossless when the source is exact (fine-tuned f32 weights). Re-quantizing an already quantized file is lossy. Rows that do not fit a block size fall back to f16, and the summary tells you.",
      beginner: "It is like choosing JPEG quality for a photo. More bits keep more detail; fewer bits make a smaller file.",
    },
    exResume: {
      title: "Fine-tune checkpoint (optional)",
      what: "A .flck file from the Fine-tune tab to apply before exporting, so the new GGUF contains the tuned weights.",
      how: "Applying a checkpoint needs about 4 times the f32 model in RAM temporarily (weights, gradients and optimizer memory). Leave empty to export the base model unchanged.",
      beginner: "This is how you turn the result of your fine-tuning into a normal model file that other programs like Ollama or LM Studio can open.",
    },
    exOut: {
      title: "Output file (.gguf)",
      what: "Where the exported model is written.",
      how: "The write is atomic: a temporary file is renamed at the end, so a failed export leaves no broken file. After writing, the file is re-opened to prove it is valid and the tensor types are listed.",
      beginner: "Pick a new file name; do not overwrite your source model.",
    },
    exVerbose: {
      title: "Verbose",
      what: "Streams the engine's internal diagnostic lines into the Engine log panel at the bottom of the window while this export runs.",
      how: "This is the engine's internal trace, so it can be chatty and slightly slows the run. The progress bar and result summary do not need it. It does not change the produced model or file.",
      beginner: "'Verbose' means chatty. Handy to see that the job is alive and what it is doing.",
    },
    exForce: {
      title: "Export even if the estimate exceeds available RAM",
      what: "Skips the guard that refuses to export when the estimated peak memory is above 90 percent of free RAM.",
      how: "The peak is the f32 model plus the output buffer, or 4 times the f32 model when a checkpoint is applied. Forcing a too-big export risks heavy swapping or a crash.",
      beginner: "A safety brake that you can override at your own risk.",
    },


    // ── Serve ─────────────────────────────────────────────────────────────
    svModel: {
      title: "Model to serve",
      what: "The Ferrum model file (a .gguf made on the Train tab) that the server loads and answers questions about.",
      how: "Type the path or press Browse. The whole file is read when you press Start server, and the model stays in memory until you press Stop server.",
      beginner: "A server is a program that waits for other programs to send it requests. Here the requests are 'continue this text' or 'how likely is this text'.",
    },
    svHost: {
      title: "Host",
      what: "Which network address the server listens on. 127.0.0.1 (also called localhost) means only programs on this computer can reach it. Default 127.0.0.1.",
      how: "Use 0.0.0.0 to let other computers on your network connect. Any host other than 127.0.0.1, ::1 or localhost needs a bearer token, and the server refuses to start without one.",
      beginner: "Think of it as which doors of the house are open. 127.0.0.1 opens only the door to your own room; 0.0.0.0 opens the front door to the whole network, so you then need a password (the token).",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
