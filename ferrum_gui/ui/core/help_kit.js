// Help texts for every field and button of the UI. This file is DATA: edit the
// strings freely, no logic depends on their wording. help.test.js checks that
// every id in index.html has an entry and that the texts are long enough.
//
//   field entry : { title, what, how, beginner }    (input / textarea / select)
//   button entry: { title, does, kind, how?, beginner? }
//
// `kind` is the estimate job kind (the snake_case names of JobKind in
// src/sizing/estimate.rs); the tooltip adds a live time/RAM estimate for it.
// Plain text only: the tooltip sets textContent, so "<" and "&" are safe but
// are kept out of the data anyway.
"use strict";
"use strict";
(function (global) {
  const KINDS = [
    "instant", "download", "load_file", "clean_text", "train", "generate", "evaluate",
    "model_info", "gguf_info", "gguf_run", "gguf_finetune", "gguf_export", "capability", "prepare", "runtime_export", "tokenize", "serve",
  ];

  // A "Browse..." button next to a path field.
  const browse = (what, mode) => ({
    title: "Browse for " + what,
    does: mode === "save"
      ? "Opens the system 'save as' dialog and puts the file path you pick into the " + what + " field, so you do not have to type it."
      : mode === "add" || mode === "adddir"
        ? "Opens the system " + (mode === "add" ? "file" : "folder") + " picker and adds the path you choose as a new line in the input list, so you can build up several inputs without typing."
      : mode === "dir"
        ? "Opens the system folder picker and puts the folder you choose into the " + what + " field, so you do not have to type it."
        : "Opens the system file picker and puts the path of the file you choose into the " + what + " field, so you do not have to type it.",
    kind: "instant",
    beginner: "A path is the address of a file on your computer, like /home/you/data/story.txt. Browsing just fills in that address for you; nothing is read or written until you press the action button.",
  });
  const tab = (name, what, how) => ({
    title: name + " tab",
    does: "Shows the " + name + " page: " + what,
    how,
    kind: "instant",
  });

  // Every help_pNN.js part calls add(); help.js merges them. A key defined twice is a bug.
  const parts = [];
  const add = (entries) => parts.push(entries);
  const api = { KINDS, browse, tab, add, parts };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.FerrumHelpKit = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
