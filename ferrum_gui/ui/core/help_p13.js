// Help data part 13 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    rxWriteModelfile: {
      title: "Write Modelfile only",
      does: "Saves the Modelfile to the file you chose and stops: no program is started and Ollama is not contacted. The same text is shown in the Modelfile box.",
      kind: "runtime_export",
      how: "Same as export-ollama with the modelfile-only option.",
      beginner: "Useful when Ollama is on another computer: copy the model and the recipe there and run ollama create yourself.",
    },
    rxCancel: {
      title: "Stop export",
      does: "Stops the export before the next program starts, or while waiting for LM Studio's listing. A program that is already running (ollama create) cannot be interrupted and finishes.",
      how: "It appears only while an export runs; the status line then reads stopped.",
      kind: "instant",
    },
    // ── Train: tokenize a corpus ──────────────────────────────────────────
    tkInput: {
      title: "Text file or folder to tokenize",
      what: "The text to turn into a token file: one file, or a folder (every file inside it, in sorted order, hidden files skipped).",
      how: "Documents inside a file are separated by the separator below. The text is read in small pieces and the ids are written as they are produced, so the corpus may be larger than your memory. Invalid UTF-8 stops the run with the file and byte position; the Prepare tab can repair it.",
      beginner: "Tokenizing means converting text into the numbers the model actually reads. Doing it once and saving the result lets you train repeatedly on a huge text without ever loading the text again.",
    },
    tkInputBrowse: browse("text file"),
    tkInputDirBrowse: browse("text folder", "dir"),
    tkOut: {
      title: "Token file to write",
      what: "Where the token file is saved. It is a GGUF file of numbers, about 2 bytes per token, usually well under the size of the text.",
      how: "It is written to a temporary file and renamed when complete, so a stopped or failed run leaves nothing behind. Afterwards the Corpus field above is set to it. Use only with the tokenizer named in the Tokenizer file field.",
      beginner: "This is the numbers version of your text. Keep it together with the tokenizer file it was made with; the pair is what training needs.",
    },
    tkOutBrowse: browse("token file", "save"),
    tkSep: {
      title: "Document separator (tokenize)",
      what: "The text that separates one document from the next inside a file, so an end-of-text marker can be placed between them. It starts as the standard end-of-text marker (see the default text of the field).",
      how: "Use the same separator as when you prepared the data. The marker between documents is added by the tokenizer, including between files, exactly as the command line does.",
      beginner: "The end-of-text marker tells the model where one story ends and the next begins, so it does not learn to blend them.",
    },
    tkRun: {
      title: "Tokenize corpus",
      does: "Reads the text from disk, converts it to token numbers with the tokenizer named in the Tokenizer file field, and writes the token file with progress. Then the Corpus field is set to it so Train can use it.",
      kind: "tokenize",
      how: "The same as the train_transformer tokenize command, so the numbers are the ones the command line gives. Training from the token file gives the same model as training from the text.",
      beginner: "Run it once per corpus and tokenizer. It needs a tokenizer file that already exists, which a first training run with the Tokenizer file field filled in creates.",
    },
    tkCancel: {
      title: "Stop tokenizing",
      does: "Stops the tokenizing between documents. No token file is written and the text is untouched.",
      how: "It appears only while tokenizing runs; the status line then reads stopped, and the Train Corpus field keeps its value.",
      kind: "instant",
    },
    // ── Prepare ───────────────────────────────────────────────────────────
    dpInputs: {
      title: "Input files and folders",
      what: "The text files to prepare, one path per line. A folder means every file inside it, including sub-folders (hidden files and the output folder are skipped).",
      how: "Type or paste paths, or use Add file and Add folder. Every file is read as it is, whatever its extension, so a stray picture or archive in a folder counts as invalid text. Files are read in sorted order in small pieces straight from disk, so a corpus larger than your memory is fine.",
      beginner: "This is your raw material. If you have one big book as a text file, add just that file. If you have a folder of many small texts, add the folder and every text in it becomes part of the dataset.",
    },
    dpAddFile: browse("input file", "add"),
    dpAddDir: browse("input folder", "adddir"),
    dpOut: {
      title: "Output folder",
      what: "The folder where train.txt, val.txt, test.txt and manifest.json are written. It is created if it does not exist.",
      how: "Files are first written next to their final names with a .part ending and renamed only when the whole run succeeded, so a failed or stopped run leaves any earlier files in this folder exactly as they were. The folder must not be one of the inputs' files, but it may be inside an input folder (it is skipped).",
      beginner: "Pick an empty or new folder, for example prepared inside your project. You will point the Train tab at train.txt in this folder afterwards.",
    },
    dpOutBrowse: browse("output folder", "dir"),
    dpVal: {
      title: "Validation share",
      what: "The fraction of documents kept aside as the validation set, between 0 and just under 1. Default 0.05, which is 5 percent.",
      how: "Each document goes to train, validation or test by a fingerprint of its own text and the split seed, so the same document always lands in the same set and adding documents later does not move the old ones. With few documents a set can end up empty. Validation and test shares together must stay below 1.",
      beginner: "Like keeping a few exam questions hidden from a student. Training never sees the validation text, so the Evaluate tab can tell you how the model does on text it has not memorised.",
    },
    dpTest: {
      title: "Test share",
      what: "The fraction of documents kept aside as the final test set. Default 0.05, which is 5 percent.",
      how: "Chosen the same way as the validation share. Use the validation set while you tune a model and the test set once at the end, so your final score is not tuned to it. Set it to 0 if you do not want a test file (it is then empty).",
      beginner: "The test set is the final exam. You only look at it when you are done experimenting, so the score is an honest one.",
    },
    dpSeed: {
      title: "Split seed",
      what: "A number mixed into the fingerprint that decides which set each document goes to. Default 42.",
      how: "The same seed and the same documents always give the same split. Change it to get a different random-looking split of the same data. It is written in the manifest, so a run can be repeated exactly.",
      beginner: "Think of it as the shuffle number. Keep it the same when you want to compare experiments fairly, change it when you want a different shuffle.",
    },
    dpMin: {
      title: "Minimum characters",
      what: "Documents shorter than this many characters (after cleaning) are dropped. Default 1, which only removes empty ones.",
      how: "Counts characters, not bytes. Dropped documents are counted as too short in the result. Raising it removes fragments such as headings and page numbers that teach a model little.",
      beginner: "A document with five letters cannot teach a model how sentences work. A minimum of 50 or so throws away scraps and keeps real text.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
