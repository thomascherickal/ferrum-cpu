// Help data part 02 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    optMaxChars: {
      title: "Max chars (0 = all)",
      what: "Keeps only the first N characters of the cleaned text. 0 keeps everything.",
      how: "Useful for a quick trial run: for example 200000 gives a corpus that trains in minutes. The cut happens last, after the other options.",
      beginner: "More data is better but slower. Start with a slice (say 200,000 characters) to check that everything works, then rerun with 0 to use all of it.",
    },
    dsPreview: {
      title: "Cleaned preview",
      what: "A read-only view of the first 4,000 characters of the cleaned text, so you can check the result by eye.",
      how: "It only shows the preview; Save corpus writes the whole cleaned text, not just what you see here. The statistics next to the Clean button show the full size.",
      beginner: "Always glance at this before training. If it still contains junk (menus, numbers, code you did not want), the model will learn it too: garbage in, garbage out.",
    },
    dsOut: {
      title: "Save to",
      what: "The file path where the cleaned corpus will be written, for example /home/you/data/clean_corpus.txt.",
      how: "Missing folders are created. An existing file at that path is overwritten. After saving, the Train tab's Corpus field is filled in for you if it was empty.",
      beginner: "Think of it as 'Save As'. The saved text file is what you point the Train tab at.",
    },

    // ── Train ─────────────────────────────────────────────────────────────
    trCorpus: {
      title: "Corpus",
      what: "The path of the training text file (the corpus), or of a token file made by Tokenize corpus below. The model learns to continue text like this.",
      how: "A text file must be non-empty and at least a little longer than the Context length in tokens, or training refuses to start. A token file is recognised by its content, needs the Tokenizer file field to name the tokenizer it was made with, and is read from disk window by window, so memory does not grow with its size. Use the Prepare tab to clean and split a corpus. The size drives the time estimate.",
      beginner: "A corpus is the collection of text the model studies. Everything the model will ever know comes from it, so its quality and size matter more than any setting below.",
    },
    trModel: {
      title: "Model output",
      what: "Where the trained model is saved, as a .gguf file, for example /home/you/models/story.gguf.",
      how: "Training writes the file atomically at the end (a temporary file, then a rename), so an old model at the same path stays intact if training fails. The same file runs in llama.cpp, Ollama and LM Studio.",
      beginner: "GGUF is a common file format for language models. One .gguf file contains the whole model: its numbers and its tokenizer.",
    },
    trContext: {
      title: "Context (tokens)",
      what: "The context window: how many previous tokens the model can look at when it predicts the next one. Default 16.",
      how: "Training chops the corpus into windows of this length. Longer context lets the model use more history but costs more memory (attention grows with context) and time. Typical small values are 64 to 256. The model cannot use more history than this when generating.",
      beginner: "A token is a small piece of text, roughly a short word or a part of a word. A context of 64 tokens is about 50 words. The model is like a reader who only remembers the last page.",
    },
    trEmbed: {
      title: "Embed dim",
      what: "The embedding width: how many numbers describe each token inside the model (the hidden size). Default 32.",
      how: "It must be divisible by Heads. Bigger means a more capable model but roughly four times the parameters when you double it, and slower, hungrier training. Examples: 64 for a toy, 128 to 256 for a small model.",
      beginner: "An embedding turns each token into a list of numbers that captures its meaning. A longer list can hold more nuance, like describing a person with ten facts rather than two.",
    },
    trHeads: {
      title: "Heads",
      what: "The number of attention heads in each block. Default 4.",
      how: "Each head looks at the context in its own way; the embedding is split evenly between them, so Embed dim must be divisible by Heads (the Train button checks this). 4 to 8 is typical for small models. It changes the structure, not the parameter count.",
      beginner: "Attention is how the model decides which earlier words matter for the next word. Multiple heads let it track several things at once, such as grammar and topic.",
    },
    trBlocks: {
      title: "Blocks",
      what: "The number of stacked Transformer blocks (layers). Default 2, at least 1.",
      how: "Each block adds about 12 times Embed dim squared parameters when Hidden is 4 times Embed dim. More blocks learn more abstract patterns but multiply training time and memory almost linearly. 2 to 6 suits CPU training.",
      beginner: "A block is one round of 'look at the context, then think about it'. Stacking blocks is like reading a sentence again and again, each pass understanding a bit more.",
    },
    trHidden: {
      title: "Hidden",
      what: "The width of the feed-forward layer inside each block. Default 64.",
      how: "The usual choice is 4 times Embed dim (so 128 for Embed 32). Wider hidden layers add parameters and compute in proportion. It must be at least 1.",
      beginner: "After attention, each block runs every token through a small neural network. This setting is how many neurons that network has: its 'thinking space'.",
    },
    trEpochs: {
      title: "Epochs",
      what: "How many full passes over the corpus training makes. Default 100, at least 1. Ignored when a Token budget is set.",
      how: "Time grows in direct proportion to epochs. With the default stride each epoch sees every token once. Watch the loss chart: when it stops falling, or when the held-out perplexity on the Evaluate tab gets worse, more epochs only memorize.",
      beginner: "One epoch means the model has read the whole text once. Like studying for an exam, several readings help, but too many just means memorizing the page instead of learning the language.",
    },
    trLr: {
      title: "LR (learning rate)",
      what: "How big a step the optimizer (Adam) takes when it corrects the model after each batch. Default 0.01; must be above 0.",
      how: "Small models tolerate 0.003 to 0.01. Above about 5 million parameters start nearer 0.001 to 0.003, with Cosine LR and some Warmup steps. Too high and the loss jumps around or the run aborts as diverged; too low and learning crawls.",
      beginner: "Imagine walking downhill in fog to find the lowest point. The learning rate is your stride length: huge strides overshoot the valley, tiny strides take forever.",
    },
    trBatch: {
      title: "Batch",
      what: "How many text windows are processed together for each update of the model. Default 16, at least 1.",
      how: "Bigger batches give smoother, more reliable updates and use the CPU better, but need more RAM (activations scale with batch times context) and make fewer updates per epoch. Also caps the number of useful training threads.",
      beginner: "Instead of learning from one sentence at a time, the model studies a stack of them and averages what it learned. It is like a teacher marking 16 essays before giving feedback.",
    },
    trVocab: {
      title: "Vocab (0 or 256 and up)",
      what: "The vocabulary size, the number of distinct tokens. 0 means character-level (one token per distinct character); 256 or more means byte-level BPE of that size. Default 512.",
      how: "Values from 1 to 255 are rejected. BPE packs more text into each context window and handles any language; try 512 to 4096. A small corpus may supply fewer merges than requested and the model then simply has a smaller vocabulary. A larger vocabulary adds Embed dim parameters per token.",
      beginner: "A tokenizer chops text into pieces. BPE (byte pair encoding) learns common pieces from your data, like 'ing' or ' the', so frequent words become one token and rare words are spelled out from smaller parts.",
    },
    trThreads: {
      title: "Threads (0 = auto)",
      what: "The number of data-parallel training workers. 0 picks Ferrum's thread count (the number of CPU cores, or FERRUM_NUM_THREADS).",
      how: "Each worker handles part of every batch, so it cannot help beyond the Batch size. Speed-up is real but sub-linear: on a 4-core laptop 8 threads gave 2.4 times, not 8. A different thread count trains slightly different weights, so fix it if you need to reproduce a run exactly.",
      beginner: "A thread is one worker the CPU can run at the same time. More workers finish sooner, up to the point where the cores are all busy.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
