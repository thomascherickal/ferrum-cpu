// The Train tab's form as `train_slm` parameters, with the client-side guards that mirror the
// backend for instant feedback. Throws an Error naming the first bad field.
"use strict";
(function (global) {
  function read({ $, num, int, reqInt, reqNum, reqStr }) {
    const params = {
      method: "transformer",
      corpusPath: reqStr("trCorpus", "Corpus"),
      modelPath: reqStr("trModel", "Model output"),
      contextLen: reqInt("trContext", "Context"),
      embedDim: reqInt("trEmbed", "Embed dim"),
      numHeads: reqInt("trHeads", "Heads"),
      numBlocks: reqInt("trBlocks", "Blocks"),
      hiddenDim: reqInt("trHidden", "Hidden"),
      epochs: reqInt("trEpochs", "Epochs"),
      lr: reqNum("trLr", "Learning rate", 0),
      batchSize: reqInt("trBatch", "Batch"),
      vocabSize: Math.max(0, int("trVocab") || 0),
      seed: Math.max(0, int("trSeed") || 0),
      threads: Math.max(0, int("trThreads") || 0),
      verbose: $("trVerbose").checked,
      windowStride: Math.max(0, int("trStride") || 0),
      maxTokens: Math.max(0, Math.floor(Number($("trTokens").value) || 0)),
      weightDecay: Math.max(0, num("trWd") || 0),
      dropout: Math.max(0, num("trDropout") || 0),
      gradClip: Math.max(0, num("trClip") || 0),
      warmupSteps: Math.max(0, int("trWarmup") || 0),
      cosineLr: $("trCosine").checked,
      weightTying: $("trTie").checked,
      qat: $("trQat").checked,
      tokenizerPath: $("trTokenizer").value.trim(),
      checkpointPath: $("trCkpt").value.trim(),
      checkpointEvery: Math.max(0, int("trCkptEvery") || 0),
      resume: $("trResume").checked,
      valFraction: Math.max(0, num("trVal") || 0),
      patience: Math.max(0, int("trPatience") || 0),
      force: $("trForce").checked,
      quant: $("trQuant").value,
      maxSeconds: null,
      metricsCsv: $("trMetricsCsv").value.trim(),
    };
    // Empty = no budget; anything else goes to the backend, which refuses what the CLI refuses.
    const secs = $("trMaxSeconds").value.trim();
    if (secs !== "") params.maxSeconds = Number(secs);
    if (params.resume && !params.checkpointPath)
      throw new Error("Resume needs a checkpoint file");
    // Client-side guards mirroring the backend, for instant feedback.
    if (params.embedDim % params.numHeads !== 0)
      throw new Error(`Embed dim (${params.embedDim}) must be divisible by heads (${params.numHeads})`);
    if (params.vocabSize !== 0 && params.vocabSize < 256)
      throw new Error("Vocab must be 0 (char-level) or ≥ 256 (BPE)");
    return params;
  }

  const api = { read };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumTrainParams = api;
})(typeof window !== "undefined" ? window : globalThis);
