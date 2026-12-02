// The Serve tab's output: the server log box, the copyable curl example and the two Copy
// buttons (address and example).
"use strict";
(function (global) {
  const MAX_LOG_LINES = 500;

  // A curl command that asks the server for a few tokens. A token is never written into it: the
  // command reads $FERRUM_TOKEN, so the copied text can be pasted or shared safely.
  function curlFor(url, auth) {
    return "curl -s -H 'Content-Type: application/json'" + (auth ? ' -H "Authorization: Bearer $FERRUM_TOKEN"' : "") +
      " " + url + "/v1/generate -d '{\"requests\":[{\"prompt\":\"Once upon a time\",\"max_tokens\":32}]}'";
  }

  // One line of the server's log, keeping the last MAX_LOG_LINES.
  function logLine($, doc, text) {
    const box = $("svLog");
    const div = doc.createElement("div");
    div.className = "line";
    div.textContent = String(text);
    box.appendChild(div);
    while (box.childElementCount > MAX_LOG_LINES) box.removeChild(box.firstChild);
    box.scrollTop = box.scrollHeight;
  }

  function wireCopy(env) {
    const { $, doc, toast } = env;
    const E = global.FerrumErrors;
    async function copyText(text, what) {
      const ok = await E.copy(text, { navigator: env.navigator, document: doc });
      toast(ok ? what + " copied" : "Could not copy; select the text and copy it by hand", ok ? "ok" : "error");
    }
    $("svCopyUrl").addEventListener("click", () => copyText($("svUrl").textContent, "URL"));
    $("svCopyCurl").addEventListener("click", () => copyText($("svCurl").textContent, "curl example"));
  }

  const api = { curlFor, logLine, wireCopy, MAX_LOG_LINES };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumServeOutput = api;
})(typeof window !== "undefined" ? window : globalThis);
