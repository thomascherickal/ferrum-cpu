// Help data part 14 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    dpMax: {
      title: "Maximum characters",
      what: "Documents longer than this many characters (after cleaning) are dropped. 0, the default, keeps documents of any length.",
      how: "Useful when a few giant documents (a whole book in one file) would dominate a small dataset. Dropped documents are counted as too long. Nothing is cut: a document is kept whole or dropped whole.",
      beginner: "If one file is a thousand times longer than the others, the model mostly learns that one file. A maximum keeps the mix balanced. Leave it at 0 if unsure.",
    },
    dpSep: {
      title: "Document separator",
      what: "The text that separates one document from the next inside a file. It starts as the standard end-of-text marker (see the default text of the field).",
      how: "A file with no separator in it is one single document, which is why a single book needs a separator or more files to be split into train, validation and test. Clearing the field makes every file exactly one document. The splits you get back are joined with the standard marker.",
      beginner: "A split by whole documents keeps stories or articles intact. If your file is one long text, you can use a blank line or a line of dashes between articles as the separator, if you type that here.",
    },
    dpDedup: {
      title: "Drop duplicate documents",
      what: "Keeps only the first copy of each document that appears more than once. Off by default.",
      how: "Compares a short fingerprint of each cleaned document, so only the fingerprints are held in memory. Dropped copies are counted as duplicates. Removing repeats stops the same text from landing in both train and test, which would flatter the score.",
      beginner: "If the same story appears twice, the model would see it twice and the test could contain something it already memorised. Dropping copies keeps the evaluation honest.",
    },
    dpNfkc: {
      title: "Unicode NFKC",
      what: "Rewrites look-alike characters into their plain forms, such as the single ligature character for fi into the two letters f and i. Off by default.",
      how: "Applied after invisible characters are removed and before punctuation is folded. It shrinks the number of distinct characters, which helps small vocabularies. It can change text that relies on special forms, such as superscripts.",
      beginner: "The same word can be typed with different hidden codes that look identical on screen. NFKC makes them the same, so the model does not treat one word as several.",
    },
    dpLower: {
      title: "Lowercase",
      what: "Converts every document to lowercase. Off by default.",
      how: "Shrinks the vocabulary, which helps tiny models, but generated text will be all lowercase. Applied together with the other cleaning steps, before the length filters.",
      beginner: "Capital letters double the number of letters a model must learn. For a first small model, lowercase text is easier to learn and still readable.",
    },
    dpGutenberg: {
      title: "Strip Project Gutenberg boilerplate",
      what: "Removes the license header and footer that Project Gutenberg puts around each book, and makes each book in a file its own document. Off by default.",
      how: "Looks for the START and END markers of Gutenberg texts. A file may hold several books; each becomes one document. Text without the markers passes through unchanged.",
      beginner: "Gutenberg books start with pages of legal text. Left in, a small model would learn to write legal text, so it is better removed.",
    },
    dpLossy: {
      title: "Replace invalid UTF-8 bytes",
      what: "Instead of stopping at the first byte that is not valid text, replaces such bytes with the replacement character and carries on. Off by default.",
      how: "Without it the run stops with an error naming the file and the byte position, so you can fix the file. With it, documents that needed repairs are still kept and the number of repaired documents is shown in the result.",
      beginner: "Some old files use a different character encoding and contain bytes that are not valid text. Strict mode tells you about them; this switch papers over them, at the price of a few odd characters.",
    },
    dpRun: {
      title: "Prepare",
      does: "Reads the inputs from disk, cleans and filters every document, splits them into train, validation and test files by a fingerprint of the text, and writes the files plus manifest.json with checksums. Shows progress and a summary of what was kept and rejected.",
      kind: "prepare",
      how: "It does exactly what the train_transformer prepare command does, so you can repeat a run on the command line from the arguments recorded in the manifest.",
      beginner: "Nothing in your inputs is changed. New files are written to the output folder, and only when everything worked.",
    },
    dpCancel: {
      title: "Stop preparing",
      does: "Stops the preparation between documents. No output file is changed: files from an earlier run in the same folder stay as they were and no partial files are left behind.",
      kind: "instant",
    },
    dpUse: {
      title: "Use the splits in Train and Evaluate",
      does: "Fills the Train tab's corpus with train.txt and the Evaluate tab's held-out and test files with val.txt and test.txt from the run that just finished (empty splits are skipped).",
      how: "It appears after a run that put at least one document into train.txt.",
      kind: "instant",
    },
    "tab-datasets": tab("Datasets", "download, load, clean and save the text your model learns from.",
      "It holds the dataset catalog, the HuggingFace and Kaggle fetchers, the URL download, the local file loader, the cleaning options and the save box. Nothing here trains a model; it produces a plain text corpus file."),
    "tab-prepare": tab("Prepare", "clean, deduplicate and split text files into train, validation and test sets with a manifest.",
      "It runs the same code as the train_transformer prepare command on files and folders read straight from disk, and writes train.txt, val.txt, test.txt and manifest.json into the output folder."),
    "tab-train": tab("Train", "train a new small transformer language model from scratch on your corpus.",
      "It holds the model shape, the optimizer settings, the optional tokenize step and a pre-flight check of parameters and peak RAM. The model is saved as a GGUF file when training ends or is stopped."),
    "tab-generate": tab("Generate", "write new text with a trained model, optionally streamed live.",
      "Point it at a Ferrum model file, type a seed text and choose the sampling settings; Stop ends a run early and keeps the text produced so far. Imported Llama or Qwen models run on the GGUF tab."),
    "tab-evaluate": tab("Evaluate", "score models on text they have not seen, using perplexity.",
      "Each run adds a row with cross-entropy, bits per token and per byte, perplexity and the uniform baseline, for a held-out text and an optional test file. The table is remembered across restarts and can be saved as JSON."),
    "tab-models": tab("Models", "inspect a model file.",
      "Point it at a Ferrum model file and press Inspect to see its size, format, name, task, input and output dimensions, tokenizer, BPE merge count and number of layers. Nothing is changed on disk."),
    "tab-gguf": tab("GGUF", "inspect and run an external Llama or Qwen model.",
      "It reads the GGUF header for architecture, shape, tokenizer and RAM needs, then generates from a prompt at int8, int4 or f32 precision, optionally with a fine-tune checkpoint laid over the weights. Everything runs on the CPU."),
    "tab-finetune": tab("Fine-tune", "adapt an external GGUF model to your own text.",
      "AdamW trains the imported model on a plain text corpus and writes a .flck checkpoint, with a loss chart and a Stop button. The GGUF, Evaluate and Export tabs can then load that checkpoint on top of the original file."),
    "tab-export": tab("Export", "write a (fine-tuned) GGUF model to a new file in another number format.",
      "Choose one of nine output types from q8_0 to f32 and an optional fine-tune checkpoint; the new file runs in llama.cpp, Ollama and LM Studio. The block at the bottom hands a Ferrum model to Ollama or LM Studio."),
    "tab-serve": tab("Serve", "run an HTTP server for one model so other programs can use it.",
      "It starts the same server as the ferrum-serve command inside this window, with limits per request, an optional bearer token, a request counter, a copyable curl example and a log of every request."),
    "tab-system": tab("System", "live CPU, memory and thread load.",
      "It polls the backend every 1.5 seconds by default, at an interval you can change, and shows total CPU load, memory in use, the Ferrum worker thread count and one bar per CPU core. Monitoring can be switched off."),
    "tab-capable": tab("Capable", "benchmark this machine and see which model sizes it can handle.",
      "Check this machine runs a micro-benchmark of about one to two seconds and estimates the model sizes this machine can load, train, fine-tune and run. The GGUF and Export tabs use the result to warn about oversized models."),

    // Browse buttons
    dsDestDirBrowse: browse("download folder", "dir"),
    dsFileBrowse: browse("local text file"),
    dsOutBrowse: browse("output corpus file", "save"),
    trCorpusBrowse: browse("training corpus"),
    trModelBrowse: browse("model output file", "save"),
    genModelBrowse: browse("model"),
  });
})(typeof window !== "undefined" ? window : globalThis);
