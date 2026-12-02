// The Serve tab's form: the `serve_start` parameters read from the fields, and the access token
// (show it, or generate one). The token goes nowhere but the parameters: it is not stored,
// logged or shown back.
"use strict";
(function (global) {
  // 24 random bytes from the system's secure generator, as 48 hex digits.
  function newToken(cryptoApi) {
    if (!cryptoApi || typeof cryptoApi.getRandomValues !== "function") throw new Error("this window has no secure random generator");
    const bytes = new Uint8Array(24);
    cryptoApi.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }

  // The form as `serve_start` parameters; throws an Error naming the first bad field.
  function readParams({ $, reqInt, reqNum, reqStr }) {
    const port = reqInt("svPort", "Port", 0);
    if (port > 65535) throw new Error("Port must be at most 65535");
    const token = $("svToken").value;
    return {
      modelPath: reqStr("svModel", "Model"),
      host: reqStr("svHost", "Host"),
      port,
      maxBatch: reqInt("svMaxBatch", "Max batch"),
      maxChars: reqInt("svMaxChars", "Max characters"),
      maxBody: reqInt("svMaxBody", "Max request body"),
      maxTokens: reqInt("svMaxTokens", "Max tokens"),
      token: token === "" ? null : token,
      quant: $("svQuant").value,
      repetitionPenalty: reqNum("svRepPenalty", "Repetition penalty"),
      force: $("svForce").checked,
    };
  }

  // The Show box and the Generate button of the token field.
  function wireToken({ $, toast, errText }) {
    $("svShowToken").addEventListener("change", () => {
      $("svToken").setAttribute("type", $("svShowToken").checked ? "text" : "password");
    });
    $("svGenToken").addEventListener("click", () => {
      try {
        $("svToken").value = newToken(global.crypto);
        $("svShowToken").checked = true;
        $("svToken").setAttribute("type", "text");
        toast("Token generated. Copy it now: the Studio does not save it.", "ok");
      } catch (e) { toast("Could not generate a token: " + errText(e), "error"); }
    });
  }

  const api = { newToken, readParams, wireToken };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumServeForm = api;
})(typeof window !== "undefined" ? window : globalThis);
