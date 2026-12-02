// Help texts for every field and button of the UI. This file is DATA: edit the
// strings freely, no logic depends on their wording. help.test.js checks that
// every id in index.html has an entry and that the texts are long enough.
//
//   field entry : { title, what, how, beginner }    (input / textarea / select)
//   button entry: { title, does, kind, how?, beginner? }
//
// `kind` is the estimate job kind (the snake_case names of JobKind in
// src/sizing/estimate/part_c.rs); the tooltip adds a live time/RAM estimate for it.
// Plain text only: the tooltip sets textContent, so "<" and "&" are safe but
// are kept out of the data anyway.
"use strict";
//
// The table itself lives in help_pNN.js (data parts of at most 100 lines each, AGENTS.md
// rule 22); help_kit.js holds the shared builders. In the browser the parts are loaded by
// <script> tags before this file; under Node this file requires them itself.
"use strict";
(function (global) {
  const node = typeof module !== "undefined" && module.exports;
  let kit;
  if (node) {
    const fs = require("node:fs");
    kit = require("./help_kit.js");
    for (const f of fs.readdirSync(__dirname).filter((f) => /^help_p\d+\.js$/.test(f)).sort()) {
      require("./" + f);
    }
  } else {
    kit = global.FerrumHelpKit;
  }
  const HELP = {};
  for (const part of kit.parts) {
    for (const [id, entry] of Object.entries(part)) {
      if (id in HELP) throw new Error("help entry defined twice: " + id);
      HELP[id] = entry;
    }
  }
  const KINDS = kit.KINDS;
  const helpFor = (id) => HELP[id] || null;
  const isButton = (entry) => !!entry && typeof entry.does === "string";

  const api = { HELP, KINDS, helpFor, isButton };
  if (node) {
    module.exports = api;
  } else {
    global.FerrumHelp = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
