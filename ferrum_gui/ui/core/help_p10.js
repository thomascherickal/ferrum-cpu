// Help data part 10 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    dsHfDownload: {
      title: "Fetch HF",
      does: "Downloads the named file from the named HuggingFace dataset into the download folder (up to 512 MiB, through a temporary .part file).",
      kind: "download",
      beginner: "Check the repo, file and folder fields first; a wrong name gives a clear error message.",
    },
    dsKgDownload: {
      title: "Fetch Kaggle",
      does: "Downloads the named file from the named Kaggle dataset into the download folder. Needs Kaggle credentials.",
      how: "It needs a download folder, the owner/slug and the file name. Credentials come from KAGGLE_USERNAME and KAGGLE_KEY or from ~/.kaggle/kaggle.json, and the saved file is put into the local file field.",
      kind: "download",
    },
    dsDownload: {
      title: "Download",
      does: "Downloads the text at the Source URL, up to the Max MB limit, and puts it in the Raw text box.",
      kind: "download",
      beginner: "The time depends on your internet connection and the size of the file.",
    },
    dsLoadFile: {
      title: "Load file",
      does: "Reads the local file (up to 16 MiB) into the Raw text box.",
      how: "The path comes from the local file field; invalid UTF-8 bytes are replaced instead of refused. Loading replaces whatever is in the Raw text box, and a notice reports how many characters arrived.",
      kind: "load_file",
    },
    dsClean: {
      title: "Clean and preview",
      does: "Applies the cleaning options to the Raw text, shows the first 4,000 characters and prints statistics: characters, words, lines, bytes and the number of distinct characters.",
      kind: "clean_text",
      beginner: "Nothing is saved yet. The distinct-character count is the vocabulary size a character-level model would need.",
    },
    dsSave: {
      title: "Save corpus",
      does: "Writes the cleaned text to the Save to path (creating folders as needed) and fills the Train tab's Corpus field.",
      how: "It saves the whole cleaned text, not only the 4000-character preview, and fails with a message when nothing was cleaned yet. The Train Corpus field is filled only when it is empty.",
      kind: "instant",
    },
    trStart: {
      title: "Train",
      does: "Trains a new transformer language model on the corpus with the settings above and saves it as a .gguf file. The loss chart and progress bar update live. The pre-flight check above shows the parameter count, the memory needed and whether llama.cpp can run the result; Start is disabled when the run would not fit in RAM.",
      kind: "train",
      beginner: "Training is the slow part: the model reads the text many times, adjusting its numbers to predict the next token better. The time estimate comes from your CPU cores, the model size and the corpus size; it can be off by a factor of two either way.",
    },
    genStart: {
      title: "Generate",
      does: "Loads the model and writes new text that continues the seed, showing it live when streaming is on.",
      how: "Chars or Max tokens set the length; Temperature, Top-k, Top-p and Repetition penalty shape the choice of each token; Stop strings end the text early. The button is disabled while a generation runs.",
      kind: "generate",
    },
    evRun: {
      title: "Evaluate and add row",
      does: "Scores the model on the held-out text (and the test file, if given) and adds a row for each with perplexity, cross-entropy, bits per token, bits per byte, the time taken and a verdict to the table.",
      kind: "evaluate",
      beginner: "Perplexity is the key number. Lower is better, and the uniform baseline column is what a model that learned nothing would score.",
    },
    trCancel: {
      title: "Stop training",
      does: "Ends the running training after the current step. The model trained so far is saved to the Model output path (and the checkpoint is written if you set one), so you keep what was learned and can resume.",
      kind: "instant",
      beginner: "Handy when the loss has stopped improving or you started with too many epochs. A stopped model is simply less trained, not broken.",
    },
    genCancel: {
      title: "Stop",
      does: "Ends the running generation after the current piece of text. What was produced so far stays in the output box.",
      how: "The button appears only while a generation runs. The status line then reads stopped, with the number of characters returned.",
      kind: "instant",
    },
    ggCancel: {
      title: "Stop",
      does: "Ends the running GGUF generation before the next token. The text produced so far is shown. While the model is still loading, it stops once loading finishes.",
      kind: "instant",
      beginner: "On a CPU a large model writes only a few tokens per second, so stopping early saves a lot of waiting.",
    },
    ftCancel: {
      title: "Stop fine-tuning",
      does: "Ends the running fine-tune after the current step and still writes the checkpoint, so you can continue later with the Resume checkpoint field or try the partly tuned model on the GGUF tab.",
      kind: "instant",
    },
    exCancel: {
      title: "Cancel export",
      does: "Cancels the export between its phases (opening, loading, applying the checkpoint). Nothing is written when it is cancelled. Once the final encode-and-write phase has started it cannot be interrupted and the file is finished.",
      kind: "instant",
    },
    evSaveJson: {
      title: "Save JSON",
      does: "Writes the latest evaluation (every number of the last run, including the test row if there was one) to the Save JSON path as a JSON file with the same keys as the command line's eval --json.",
      kind: "instant",
      beginner: "Run an evaluation first; this only saves what is already computed, nothing is scored again.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
