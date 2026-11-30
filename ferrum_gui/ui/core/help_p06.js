// Help data part 06 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({

    // ── GGUF ──────────────────────────────────────────────────────────────
    ggPath: {
      title: "GGUF file",
      what: "The path of an external Llama or Qwen model in GGUF format that you want to inspect or run.",
      how: "Inspect reads only the file header, so it is quick even for huge files. Run then loads the weights (CPU only; a 1 billion parameter model decodes only a few tokens per second). Only the llama and qwen2 architectures can be run.",
      beginner: "People publish open models as .gguf files (for example on HuggingFace). A bigger model knows more but needs more memory and is slower on a CPU.",
    },
    ggPrompt: {
      title: "Prompt",
      what: "The text you give the model. For instruction-tuned models this is your question or request.",
      how: "With Chat format on, instruct models get their chat template applied automatically (single turn). Long prompts take time before the first new token appears, because every prompt token must be processed first.",
      beginner: "Unlike the small Ferrum models, these imported models can follow instructions, such as 'Write a haiku about rain'.",
    },
    ggQuant: {
      title: "Precision",
      what: "How the weights are stored in memory while the model runs: int8, int4 or f32.",
      how: "int4 needs the least RAM (about half of int8) and int8 is usually faster. f32 keeps the original precision but uses 4 times the memory of int8. Re-quantizing is lossy; f32 avoids that loss. Applying a fine-tune checkpoint forces f32.",
      beginner: "Quantization rounds each number to fewer bits, like saving a photo at lower quality: smaller and faster, slightly less accurate.",
    },
    ggMax: {
      title: "Max new tokens",
      what: "The most tokens the model will write. Default 64, at least 1.",
      how: "Generation stops earlier if the model emits its end-of-text token. Time grows linearly: each new token streams the whole model through memory once.",
      beginner: "A token is a piece of a word. 64 tokens is roughly 40 to 50 English words.",
    },
    ggTemp: {
      title: "Temperature",
      what: "How adventurous the word choice is. 0 means greedy: always the single most likely token. Default 0.8.",
      how: "With 0 the answer is the same every run. Lower is more predictable, higher is more varied. Combine with Top-k and Top-p to cut off unlikely tokens.",
      beginner: "A creativity dial: low for factual answers, higher for stories.",
    },
    ggTopK: {
      title: "Top-k (0 = off)",
      what: "Only the K most likely next tokens are considered. 0 disables the limit.",
      how: "A value like 40 prevents very unlikely tokens from ever being picked, even at a high temperature. 1 is the same as always taking the top choice.",
      beginner: "Imagine the model ranks every possible next word. Top-k says 'only choose among the best K'.",
    },
    ggTopP: {
      title: "Top-p (1.0 = off)",
      what: "Nucleus sampling: keep the smallest group of likely tokens whose probabilities add up to P, and ignore the rest. From above 0 up to 1; 1.0 is off.",
      how: "0.9 is a common value. The group size adapts: it is small when the model is confident and large when it is unsure, which is why many people prefer it to Top-k.",
      beginner: "Instead of a fixed number of candidates, it keeps just enough candidates to cover 90 percent of the model's belief.",
    },
    ggRep: {
      title: "Repetition penalty (1.0 = off)",
      what: "Makes tokens that were already used less likely. Must be above 0; 1.0 does nothing.",
      how: "Values around 1.1 to 1.2 reduce loops such as 'the the the'. Large values make the text avoid ordinary repetition and become strange.",
      beginner: "A nudge against saying the same thing again and again, a common habit of language models.",
    },
    ggStop: {
      title: "Stop strings (one per line)",
      what: "Text that ends generation as soon as the model writes it. The stop text itself is not part of the output. Empty lines are ignored. The end-of-text token and the chat template's end marker still stop the run as before.",
      how: "Type one stop string per line. Write \\n for a new line, \\t for a tab and \\\\ for a backslash, because a real new line would start the next stop string. The file needs a tokenizer; with only token IDs a stop string cannot be matched and the run is refused. The earliest match in the text wins.",
      beginner: "Handy to cut the text at the end of a sentence or a paragraph instead of letting the model ramble on.",
    },
    ggSeed: {
      title: "Gen seed (blank = random)",
      what: "Fixes the random choices of the sampler. Empty means a different result each time.",
      how: "With the same file, settings, prompt and seed the output is reproducible. At temperature near zero the seed barely matters.",
      beginner: "Fixing the seed makes the dice rolls repeat, so you can rerun and compare.",
    },
    ggIds: {
      title: "Token IDs (only if the file has no tokenizer)",
      what: "A list of numbers separated by spaces, for example 1 234 56, used as the prompt instead of text.",
      how: "If this field is filled, it is used instead of the Prompt, even when the file has a tokenizer. The output then also comes back as numbers when there is no tokenizer to turn them into text.",
      beginner: "Models do not read letters; they read numbers (token IDs) from a lookup table. Normally the tokenizer does the conversion for you. Leave this empty unless you know you need it.",
    },
    ggResume: {
      title: "Fine-tune checkpoint (optional)",
      what: "A .flck file made on the Fine-tune tab. Its trained weights are overlaid on the base model before running.",
      how: "Forces f32 precision (a checkpoint holds 32-bit weights) so it needs about four times the RAM of int8. Leave empty to run the base model.",
      beginner: "Fine-tuning teaches an existing model your own text. This field lets you try the result without exporting a new file.",
    },
    ggChatFmt: {
      title: "Chat format (auto)",
      what: "Wraps your prompt in the model's chat template, the special tags instruct models were trained with, and stops at the end-of-turn token.",
      how: "The template is detected from the file's metadata or architecture. It handles a single turn only. Turn it off for base (non-instruct) models, which just continue raw text.",
      beginner: "Chat models expect messages marked 'user' and 'assistant'. This option adds those markers automatically so the model knows it is being asked a question.",
    },
    ggForce: {
      title: "Load even if it may exceed available RAM",
      what: "Skips the safety check that refuses to load a model estimated to use more than 90 percent of your free RAM.",
      how: "If the estimate is right, the computer will start swapping to disk (very slow) or the load fails. Only tick it if you know the estimate is too pessimistic.",
      beginner: "RAM is the computer's fast working memory. A model that does not fit in RAM makes the whole machine crawl.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
