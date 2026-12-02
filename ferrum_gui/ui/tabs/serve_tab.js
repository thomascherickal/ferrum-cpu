// The Serve tab: start and stop the HTTP server for one model, show where it listens, a request
// counter, a copyable curl example and the server's log (serve_output.js). The token is read when
// Start is pressed (serve_form.js) and goes nowhere else: it is not stored, logged or shown back.
"use strict";
(function (global) {
  const isNode = typeof module !== "undefined" && module.exports;
  const Form = isNode ? require("./serve_form.js") : global.FerrumServeForm;
  const Out = isNode ? require("./serve_output.js") : global.FerrumServeOutput;
  const POLL_MS = 1000;
  // Every control that only matters before the server starts; locked while it runs.
  const FORM_IDS = ["svModel", "svModelBrowse", "svHost", "svPort", "svMaxBatch", "svMaxChars", "svMaxBody", "svMaxTokens", "svQuant", "svRepPenalty", "svForce", "svToken", "svGenToken"];

  function create(env) {
    const { $, doc, invoke, toast, setErr, clearErr, errText, busy } = env;
    let running = false;
    let timer = null;

    // Show a status answer: the form is locked and the address, counter and example appear while
    // the server runs.
    function render(st) {
      running = !!st.running;
      $("svStart").disabled = running;
      $("svStop").classList.toggle("hidden", !running);
      $("svRunning").classList.toggle("hidden", !running);
      for (const id of FORM_IDS) $(id).disabled = running;
      $("svUrl").textContent = running ? st.url : "";
      $("svRequests").textContent = String(st.requests || 0);
      $("svCurl").textContent = running ? Out.curlFor(st.url, st.auth) : "";
    }

    function stopPolling() { if (timer !== null) { clearInterval(timer); timer = null; } }
    async function poll() {
      let st;
      try { st = await invoke("serve_status"); } catch (_) { return; }
      const was = running;
      render(st);
      if (was && !running) {
        stopPolling();
        $("svStatus").textContent = "stopped";
        toast("The server stopped on its own; the log says why", "error");
      }
    }
    function startPolling() { stopPolling(); timer = setInterval(poll, POLL_MS); }

    Form.wireToken(env);

    $("svStart").addEventListener("click", async () => {
      clearErr("errServe");
      let params;
      try { params = Form.readParams(env); } catch (e) { setErr("errServe", e); return; }
      $("svStatus").textContent = "loading the model…";
      busy("svSpin", true);
      $("svStart").disabled = true;
      try {
        const st = await invoke("serve_start", { params });
        render(st);
        startPolling();
        $("svStatus").textContent = "running";
        toast("Server started at " + st.url, "ok");
      } catch (e) {
        $("svStatus").textContent = "error";
        setErr("errServe", e);
        toast("Could not start the server: " + errText(e), "error");
      } finally { busy("svSpin", false); $("svStart").disabled = running; }
    });

    $("svStop").addEventListener("click", async () => {
      $("svStop").disabled = true;
      $("svStatus").textContent = "stopping…";
      busy("svSpin", true);
      try {
        const st = await invoke("serve_stop");
        stopPolling();
        render(st);
        $("svStatus").textContent = "stopped (" + st.requests + " requests answered)";
      } catch (e) {
        $("svStatus").textContent = "error";
        setErr("errServe", e);
        toast("Stop failed: " + errText(e), "error");
        await poll();
      } finally { busy("svSpin", false); $("svStop").disabled = false; }
    });

    Out.wireCopy(env);

    // On start-up: show a server that is already running (the page was reloaded under it).
    async function restore() {
      try {
        const st = await invoke("serve_status");
        if (st.running) { render(st); startPolling(); $("svStatus").textContent = "running"; }
      } catch (_) { /* no backend, or nothing to show */ }
    }

    return { onLog: (text) => Out.logLine($, doc, text), restore };
  }

  const api = { create, curlFor: Out.curlFor, newToken: Form.newToken, MAX_LOG_LINES: Out.MAX_LOG_LINES };
  if (isNode) module.exports = api;
  else global.FerrumServeTab = api;
})(typeof window !== "undefined" ? window : globalThis);
