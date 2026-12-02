// The Train tab's run: Start (checked against the pre-flight, then `train_slm`), the result text
// and the loss chart fed by the progress events. `gate` is train_tab.js's pre-flight:
// { preflight() -> the last answer, setRunning(on) -> re-gates Start }.
"use strict";
(function (global) {
  const TrainParams = typeof module !== "undefined" && module.exports ? require("./train_params.js") : global.FerrumTrainParams;

  function create(env, gate) {
    const { $, invoke, setBar, toast, setErr, clearErr, errText, jobRunning } = env;
    const { preflightWhy } = global.FerrumEscape;
    const { drawLoss } = global.FerrumCommon;

    let lossHistory = [];
    const drawChart = () => drawLoss($, "trChart", lossHistory);

    $("trStart").addEventListener("click", async () => {
      clearErr("errTrain");
      const preflight = gate.preflight();
      if (preflight && preflightWhy(preflight) && !$("trForce").checked) {
        setErr("errTrain", preflightWhy(preflight));
        return;
      }
      let params;
      try {
        params = TrainParams.read(env);
      } catch (e) { setErr("errTrain", e); return; }

      lossHistory = []; drawChart();
      setBar("trBar", 0);
      $("trResult").textContent = "";
      $("trStatus").textContent = "training…";
      gate.setRunning(true);
      jobRunning("trCancel", "train", true);
      try {
        const r = await invoke("train_slm", { params });
        $("trStatus").textContent = r.stopped ? `stopped at step ${r.stoppedAtStep}` : "done";
        $("trResult").textContent = (r.stopped
          ? `Stopped at step ${r.stoppedAtStep}; the model trained so far was saved` +
            (params.checkpointPath ? ` and the checkpoint written (tick Resume to continue).\n` : ".\n")
          : "") +
          `Saved ${r.bytes.toLocaleString()} bytes → ${r.modelPath}\n` +
          `method=${r.method}  final loss=${r.finalLoss.toFixed(6)}  time=${r.seconds.toFixed(2)}s\n` +
          `input_dim=${r.inputDim}  output_dim=${r.outputDim}  tokenizer=${r.tokenizer}  layers=${r.layers}`;
        toast(r.stopped ? `Training stopped at step ${r.stoppedAtStep}; model saved` : "Training complete", "ok");
        if (!$("genModel").value) $("genModel").value = r.modelPath;
        if (!$("evModel").value) $("evModel").value = r.modelPath;
        if (!$("miPath").value) $("miPath").value = r.modelPath;
        if (!$("rxPath").value && r.tokenizer === "byte-level BPE") $("rxPath").value = r.modelPath;
      } catch (e) {
        $("trStatus").textContent = "error";
        setErr("errTrain", e);
        toast("Training failed: " + errText(e), "error");
      } finally { gate.setRunning(false); jobRunning("trCancel", "train", false); }
    });

    function onProgress(p) {
      // total is null under a token budget (epoch count unknown up front).
      if (p.total) setBar("trBar", Math.round((p.epoch / p.total) * 100));
      $("trStatus").textContent = `epoch ${p.epoch}${p.total ? "/" + p.total : ""} — loss ${p.loss.toFixed(6)}`;
      lossHistory.push(p.loss);
      if (lossHistory.length > 1000) lossHistory.shift();
      drawChart();
    }

    return { onProgress };
  }

  const api = { create };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumTrainRun = api;
})(typeof window !== "undefined" ? window : globalThis);
