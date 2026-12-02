// Shared stub environment for the mode.js tests (mode.test.js, mode_presets.test.js).
"use strict";
const { Document } = require("./testdom.js");
const Mode = require("../core/mode.js");

function makeEnv(initialStore = {}) {
  const doc = new Document();
  const store = { ...initialStore };
  const storage = {
    getItem: (k) => (k in store ? store[k] : null),
    setItem: (k, v) => { store[k] = String(v); },
  };

  const sel = doc.createElement("select");
  sel.id = "uiMode";
  for (const v of ["beginner", "expert"]) {
    const opt = doc.createElement("option");
    opt.setAttribute("value", v);
    sel.appendChild(opt);
  }
  doc.body.appendChild(sel);

  const tabDs = doc.createElement("button");
  tabDs.id = "tab-datasets";
  tabDs.className = "tab active";
  tabDs.addEventListener("click", () => {
    doc.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tabDs.classList.add("active");
  });
  doc.body.appendChild(tabDs);

  const tabFt = doc.createElement("button");
  tabFt.id = "tab-finetune";
  tabFt.className = "tab adv-only";
  tabFt.addEventListener("click", () => {
    doc.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tabFt.classList.add("active");
  });
  doc.body.appendChild(tabFt);

  const term = doc.createElement("section");
  term.id = "terminal";
  const btnLog = doc.createElement("button");
  btnLog.id = "btnToggleLog";
  term.appendChild(btnLog);
  doc.body.appendChild(term);

  for (const id of ["trContext", "trEmbed", "trHeads", "trBlocks", "trHidden", "trVocab", "trBatch", "trEpochs", "trLr"]) {
    const inp = doc.createElement("input");
    inp.id = id;
    doc.body.appendChild(inp);
  }

  const $ = (id) => doc.getElementById(id);
  const mode = Mode.create({ $, doc, getStorage: () => storage });
  return { doc, $, store, mode };
}

module.exports = { Document, Mode, makeEnv };
