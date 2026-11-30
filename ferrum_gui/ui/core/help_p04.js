// Help data part 04 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    trTie: {
      title: "Tie embedding + head",
      what: "Makes the output layer reuse the token embedding table instead of having its own.",
      how: "Removes Vocab times Embed dim parameters and makes the file smaller by that much. It often helps small models. The saved file then has no output.weight tensor.",
      beginner: "The model uses a table to turn tokens into numbers on the way in and another to turn numbers back into tokens on the way out. Tying means using the same table both ways, saving space.",
    },
    trQat: {
      title: "Int8 QAT",
      what: "Quantization-aware training: trains while pretending weights are stored with 8-bit precision (the Q8_0 format).",
      how: "Costs a little speed. Keep it on if you will ship the int8 model, because the model learns to be accurate even after rounding. Turn it off for plain 32-bit float training. There is no int4 QAT.",
      beginner: "Quantization stores each number with fewer bits, shrinking the file by about four times. Training with the rounding in the loop makes the small version nearly as good as the big one.",
    },
    trQuant: {
      title: "Save precision",
      what: "How the trained weights are stored in the model file: f32 (full precision, the largest file), int8 (Q8_0, about a quarter of the size) or int4 (Q4_0, the smallest). Default int8.",
      how: "int8 and int4 files run in llama.cpp, Ollama and LM Studio. Training is unchanged by this choice: with Int8 QAT on, the model learns the int8 grid, so int8 reloads exactly, while int4 rounds more coarsely (there is no int4 QAT) and f32 keeps the unrounded weights.",
      beginner: "Like saving a photo at high, medium or low quality: lower precision gives a much smaller file that is slightly less exact. If unsure, keep int8.",
    },
    trResume: {
      title: "Resume from checkpoint",
      what: "Continue a previous run from the Checkpoint file instead of starting from scratch.",
      how: "Needs an existing checkpoint file (the Train button says so otherwise). The run keeps the epoch and step counts, the optimizer's memory and the random state, and keeps writing to that checkpoint. Keep the other settings the same.",
      beginner: "Loads your save game and carries on where you stopped, for example after an interruption or to train for more epochs.",
    },
    trForce: {
      title: "I know, try anyway",
      what: "Appears only when the pre-flight check says the run needs more memory than the engine allows. Ticking it lets Start run anyway and skips the engine's own refusal.",
      how: "The engine normally refuses a run that needs more than three quarters of your free RAM (and never more than 16 GB), because a run that does not fit makes the computer swap to disk and crawl, or the system kills the program. Ticking this removes that safety net. Lowering batch, context, embed dim or blocks is the better fix.",
      beginner: "RAM is the computer's working memory. If a job needs more than there is, everything slows to a crawl. The pre-flight check warns you before you start; this box says you accept the risk.",
    },
    trVerbose: {
      title: "Verbose",
      what: "Streams the engine's internal diagnostic lines into the Engine log panel at the bottom of the window.",
      how: "This is the engine's internal trace, so it can be very chatty and slightly slows a run. The loss chart and progress bar do not need it. It does not change the trained model.",
      beginner: "'Verbose' means chatty. Handy to see that training is alive and how long it will take.",
    },

    // ── Generate ──────────────────────────────────────────────────────────
    genModel: {
      title: "Model",
      what: "The trained .gguf model to generate text with, for example one you trained on the Train tab.",
      how: "The Train tab fills this in after a successful run. The model is loaded each time you press Generate, which is quick for small models.",
      beginner: "Generating means asking the model to keep writing from a starting text, one token at a time.",
    },
    genSeed: {
      title: "Seed text",
      what: "The beginning of the text the model should continue, for example 'Once upon a time'.",
      how: "The output starts with your seed. A character-level model (Vocab 0) needs a seed at least as long as its Context and only characters it saw in training. BPE models accept any text.",
      beginner: "The model never answers questions; it only predicts what comes next. A good seed sets the style and topic, just like the first sentence of a story.",
    },
    genChars: {
      title: "Chars",
      what: "How many new characters to generate after the seed (always characters, even for BPE models). Default 200.",
      how: "Time grows linearly with this number. The model may stop earlier if it emits its end-of-text token. Very long outputs from a tiny model tend to loop or ramble.",
      beginner: "200 characters is about two sentences. Small models stay coherent only for a short stretch.",
    },
    genTemp: {
      title: "Temperature",
      what: "How adventurous the word choice is. 0 means greedy: always the single most likely token, exactly as the command line does with --temp 0. Default 0.8.",
      how: "With 0 the text is fully repeatable and the gen seed has no effect. Low values (0.1 to 0.3) make the model pick the most likely token almost every time: safe and repetitive. Values around 0.7 to 1.0 give variety. High values (1.5 and up) give increasingly random text.",
      beginner: "Think of a dial between 'always say the obvious thing' and 'say something surprising'. For small models a middle setting is usually the best balance.",
    },
    genSeedNum: {
      title: "Gen seed (blank = random)",
      what: "A number that fixes the random choices during generation. Leave it empty for a different result each time.",
      how: "With the same model, seed text, temperature and gen seed, the output is exactly the same on every run and at any thread count. Use it to compare two settings fairly.",
      beginner: "Generation involves dice rolls. Fixing the seed fixes the dice, so you can repeat an experiment and get identical text.",
    },
    genMaxTokens: {
      title: "Max tokens (0 = use chars)",
      what: "A limit on the number of tokens to generate instead of characters. 0 keeps the Chars limit. Default 0.",
      how: "When set (or when a stop string is given) generation counts tokens, like --max-tokens on the command line; the seed text may be any length and the output never includes a stop string. Character-level models cannot use this mode.",
      beginner: "A token is a small piece of a word. 100 tokens is roughly 70 words of English.",
    },
    genTopK: {
      title: "Top-k (0 = off)",
      what: "Only the K most likely next tokens are considered. 0 disables the limit. Default 0.",
      how: "A value like 40 stops very unlikely tokens from ever being picked, even at a high temperature. 1 behaves like greedy decoding.",
      beginner: "The model ranks every possible next word. Top-k says 'only choose among the best K'.",
    },
    genTopP: {
      title: "Top-p (1.0 = off)",
      what: "Nucleus sampling: keep the smallest group of likely tokens whose probabilities add up to P and ignore the rest. From above 0 up to 1; 1.0 is off. Default 1.0.",
      how: "0.9 is a common value. The group shrinks when the model is confident and grows when it is unsure.",
      beginner: "Instead of a fixed number of candidates, keep just enough candidates to cover 90 percent of the model's belief.",
    },
    genRep: {
      title: "Repetition penalty (1.0 = off)",
      what: "Makes tokens that were already used less likely. Must be above 0; 1.0 does nothing. Default 1.0.",
      how: "Values around 1.1 to 1.2 reduce loops such as 'the the the'. Large values make the text avoid ordinary repetition and become strange.",
      beginner: "A nudge against repeating yourself, a common habit of small language models.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
