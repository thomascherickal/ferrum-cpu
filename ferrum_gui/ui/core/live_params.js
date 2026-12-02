// The `estimate_job` parameters live.js sends for each button, read from the form values.
// Unparsable numbers become 0 (never NaN/null: the backend expects numbers). No state.
"use strict";
(function (global) {
  const num = (doc, id) => { const e = doc.getElementById(id); const v = e ? parseFloat(e.value) : NaN; return Number.isFinite(v) ? v : 0; };
  const int = (doc, id) => Math.min(Number.MAX_SAFE_INTEGER, Math.max(0, Math.floor(num(doc, id))));
  const str = (doc, id) => { const e = doc.getElementById(id); return e && e.value ? String(e.value).trim() : ""; };
  const lines = (doc, id) => { const e = doc.getElementById(id); return e && e.value ? String(e.value).split("\n").map((s) => s.trim()).filter(Boolean) : []; };
  const len = (doc, id) => { const e = doc.getElementById(id); return e && e.value ? e.value.length : 0; };

  const PARAMS = {
    dsDownload: (d) => ({ maxMb: num(d, "dsMaxMb") }),
    dsLoadFile: (d) => ({ textPath: str(d, "dsFile") }),
    dsClean: (d) => ({ textChars: len(d, "dsRaw") }),
    dpRun: (d) => ({ inputPaths: lines(d, "dpInputs"), outDir: str(d, "dpOut") }),
    tkRun: (d) => ({ inputPaths: lines(d, "tkInput"), outDir: str(d, "tkOut") }),
    trStart: (d) => ({
      corpusPath: str(d, "trCorpus"), tokenizerPath: str(d, "trTokenizer"), contextLen: int(d, "trContext"), embedDim: int(d, "trEmbed"),
      numHeads: int(d, "trHeads"), numBlocks: int(d, "trBlocks"), hiddenDim: int(d, "trHidden"),
      epochs: int(d, "trEpochs"), batchSize: int(d, "trBatch"), vocabSize: int(d, "trVocab"),
      threads: int(d, "trThreads"), windowStride: int(d, "trStride"), maxTokens: int(d, "trTokens"),
      valFraction: num(d, "trVal"),
    }),
    genStart: (d) => ({ modelPath: str(d, "genModel"), numChars: int(d, "genChars"), maxNew: int(d, "genMaxTokens") }),
    evRun: (d) => ({
      modelPath: str(d, "evModel"), textPath: str(d, "evFile"), textChars: len(d, "evText"),
      testPath: str(d, "evTestFile"), quant: str(d, "evQuant"), resumePath: str(d, "evResume"),
    }),
    miInspect: (d) => ({ modelPath: str(d, "miPath") }),
    ggInspect: (d) => ({ modelPath: str(d, "ggPath") }),
    ggRun: (d) => ({
      modelPath: str(d, "ggPath"), quant: str(d, "ggQuant"), maxNew: int(d, "ggMax"),
      promptChars: len(d, "ggPrompt"), resumePath: str(d, "ggResume"),
    }),
    ftRun: (d) => ({
      modelPath: str(d, "ftPath"), corpusPath: str(d, "ftCorpus"), epochs: int(d, "ftEpochs"),
      batchSize: int(d, "ftBatch"), seqLen: int(d, "ftSeq"), threads: int(d, "ftThreads"), resumePath: str(d, "ftResume"),
    }),
    exInspect: (d) => ({ modelPath: str(d, "exPath") }),
    rxPreview: (d) => ({ modelPath: str(d, "rxPath") }),
    rxOllama: (d) => ({ modelPath: str(d, "rxPath"), target: "ollama" }),
    rxLms: (d) => ({ modelPath: str(d, "rxPath"), target: "lmstudio" }),
    rxWriteModelfile: (d) => ({ modelPath: str(d, "rxPath"), target: "modelfile" }),
    svStart: (d) => ({ modelPath: str(d, "svModel") }),
    exExport: (d) => ({ modelPath: str(d, "exPath"), quant: str(d, "exQuant"), resumePath: str(d, "exResume") }),
  };

  const api = { PARAMS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumLiveParams = api;
})(typeof window !== "undefined" ? window : globalThis);
