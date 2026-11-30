// Help data part 03 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    trSeed: {
      title: "Seed",
      what: "The starting number of the random generator that initialises the weights and shuffles the data. Default 1337.",
      how: "The same seed, settings, corpus and thread count give a byte-identical model every time. Change the seed to see how much results vary by luck.",
      beginner: "Computers make 'random' numbers by a fixed recipe starting from a seed. Keeping the seed makes experiments repeatable, which is how you compare two settings fairly.",
    },
    trStride: {
      title: "Stride (0 = context)",
      what: "The number of tokens between the starts of consecutive training windows. 0 means 'equal to Context', so every token is seen once per epoch.",
      how: "A stride of 1 is the legacy full overlap: about Context times more work per epoch for little gain. Values between 1 and Context overlap windows partially and multiply the epoch time accordingly.",
      beginner: "Training reads the text in chunks. Stride says how far to slide before cutting the next chunk. Sliding by a whole chunk covers the text once; sliding by one token covers it over and over.",
    },
    trTokens: {
      title: "Token budget (0 = off)",
      what: "Stop after this many training tokens, for example 5e7 for fifty million. 0 means use Epochs instead. Overrides Epochs when set.",
      how: "A rule of thumb for a well-trained model is about 20 tokens per parameter, so a 1.5 million parameter model wants about 3e7. Training can stop in the middle of an epoch. The progress bar is not filled in this mode because the epoch count is unknown.",
      beginner: "A token budget says how much reading to do rather than how many times to read the book. It is the fairer way to compare different corpora and sizes.",
    },
    trWd: {
      title: "Weight decay",
      what: "A gentle pull that shrinks all weights toward zero at every step (AdamW). Default 0 (off).",
      how: "Try 0.01 to 0.1 when the held-out perplexity is clearly worse than the training loss suggests, the sign of memorization. Too much stops the model from learning.",
      beginner: "Weights are the model's numbers. Keeping them small acts like a rule 'do not rely on any one fact too much', which makes the model generalise better to new text.",
    },
    trDropout: {
      title: "Dropout",
      what: "The fraction of the feed-forward neurons randomly switched off during each training step, from 0 to 0.95. Default 0 (off).",
      how: "0.1 is a common value when the model memorizes a small corpus. It only applies while training; the saved model uses all neurons. High values slow learning.",
      beginner: "Randomly muting parts of the brain while studying forces the rest to learn robustly, so no single neuron becomes a crutch. It is a common cure for memorizing.",
    },
    trClip: {
      title: "Grad clip (0 = off)",
      what: "Caps the overall size of each update (the gradient norm). 0 turns clipping off.",
      how: "A value of 1 is cheap insurance against rare exploding updates on longer runs; it rarely hurts. Updates smaller than the cap are untouched.",
      beginner: "Occasionally the model gets a huge correction signal that would wreck what it learned. Clipping limits the size of any single correction so training stays stable.",
    },
    trWarmup: {
      title: "Warmup steps",
      what: "The number of optimizer steps over which the learning rate rises linearly from zero to its full value. Default 0.",
      how: "Only used together with Cosine LR. For models above a few million parameters 100 to 500 steps help avoid early instability. One step handles one batch.",
      beginner: "Like warming up before a run: starting with tiny updates lets the model find its footing before it takes full-size steps.",
    },
    trVal: {
      title: "Val fraction (0 = off)",
      what: "The share of the corpus held out for validation, from 0 to 0.5. 0 means no hold-out.",
      how: "The last part of the text is held out; after every epoch the model is scored on it and the weights with the best validation loss are the ones saved. A tokenizer trained in the same run only sees the training part. A value like 0.05 costs 5 percent of your data.",
      beginner: "Validation means testing on pages the model did not study. It tells you whether the model really learned the language or just memorized the training text.",
    },
    trPatience: {
      title: "Patience",
      what: "With a Val fraction: stop training after this many epochs in a row without an improvement on the held-out text. 0 means never stop early.",
      how: "Saves time on long runs: a patience of 5 to 10 is typical. The best epoch's weights are kept either way. It does nothing without a validation fraction.",
      beginner: "'Early stopping' means quitting once more studying no longer helps. Patience is how many disappointing rounds you tolerate before you give up.",
    },
    trMaxSeconds: {
      title: "Max seconds (empty = off)",
      what: "A time budget for the run, in seconds (fractions allowed). Training stops cleanly after the optimizer step that crosses it. Empty means no budget; 0 or a negative number is refused.",
      how: "The model trained so far is saved, and the checkpoint is written if a Checkpoint file is set, so ticking Resume continues the run later. It is the same as the command-line --max-seconds flag. The Stop button ends a run the same way.",
      beginner: "A kitchen timer for training: set 600 and the program stops after about ten minutes and keeps what it learned, instead of running for hours.",
    },
    trMetricsCsv: {
      title: "Metrics CSV file",
      what: "Optional path of a spreadsheet-style CSV log with one row per optimizer step: step, epoch, loss, learning rate, gradient norm, tokens per second and elapsed seconds.",
      how: "Open it in any spreadsheet or plotting tool to see how training went. The path must be writable and must differ from the model, checkpoint, tokenizer and corpus files. A resumed run appends. Logging does not change the trained weights.",
      beginner: "A diary of the training run. Each line records how well the model was doing at that moment, so you can draw a graph of its progress afterwards.",
    },
    trTokenizer: {
      title: "Tokenizer file",
      what: "Optional path of a saved BPE tokenizer (a GGUF file) to reuse. If the file does not exist yet, the tokenizer is trained and saved there.",
      how: "Reusing one keeps the vocabulary stable between experiments and resumes and skips tokenizer training. Not used for character-level models (Vocab 0). It must not be the same file as the model output. Tokenize corpus below needs an existing one, and a token file only trains with the tokenizer it was made with.",
      beginner: "The tokenizer is the dictionary that converts text to numbers. If you train several models on the same text, sharing one tokenizer keeps them comparable.",
    },
    trCkpt: {
      title: "Checkpoint file",
      what: "Optional path where the full training state (weights, optimizer memory and random state) is saved so a run can be continued later.",
      how: "Written every 'Checkpoint every' steps and always at the end. Combine with the Resume box to continue after an interruption. It must be a different file from the model output.",
      beginner: "A checkpoint is a save game. If the power goes out after three hours of training, you restart from the last save instead of from scratch.",
    },
    trCkptEvery: {
      title: "Checkpoint every",
      what: "Save the checkpoint every N optimizer steps. 0 means only once at the end.",
      how: "One step processes one batch. Saving more often costs a little time per save but loses less work after a crash. A few hundred to a few thousand steps is typical for long runs. Needs a Checkpoint file.",
      beginner: "How often the game autosaves. Too often wastes time on saving, too rarely risks losing progress.",
    },
    trCosine: {
      title: "Cosine LR (with warmup)",
      what: "Uses a learning-rate schedule: a linear warmup, then a smooth cosine-shaped decay to zero over the whole run.",
      how: "The LR field becomes the peak rate. The schedule needs to know the total number of steps, which comes from Epochs or the Token budget. It usually gives a better final loss than a constant rate on longer runs.",
      beginner: "Big steps early, tiny steps at the end, like first sketching a drawing and then adding fine detail.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
