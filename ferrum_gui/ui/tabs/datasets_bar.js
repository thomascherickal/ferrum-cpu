// The Datasets tab's one progress bar, shared by downloads and Clean. The backend's
// `download-progress` and `clean-progress` events (wired in app.js) move it, and the command
// finishing settles it. One job at a time: while one runs, every button that would start another
// is disabled, so two runs never write over each other's progress. `st` is the tab's shared
// state: { catalogButtons, barBusy, cleanTotal }.
"use strict";
(function (global) {
  const fmtMb = (b) => (b / 1e6).toFixed(1) + " MB";
  function utf8Len(str) { // the backend counts bytes, not characters
    let n = 0;
    for (const ch of str) { const c = ch.codePointAt(0); n += c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; }
    return n;
  }

  const BAR_BUTTONS = ["dsDownload", "dsHfDownload", "dsKgDownload", "dsClean"];

  function create({ $, setBar }, st) {
    function lockBar(on) {
      st.barBusy = on;
      for (const id of BAR_BUTTONS) $(id).disabled = on;
      for (const b of st.catalogButtons) b.disabled = on;
    }
    // Returns true so a handler can remember that it owns the bar.
    function barStart(text) { lockBar(true); setBar("dsBar", 0); $("dsProgress").textContent = text; return true; }
    function barEnd(ok, text) { lockBar(false); if (ok) setBar("dsBar", 100); $("dsProgress").textContent = ok ? text : "idle"; }
    function onDownloadProgress(p) {
      if (p.total > 0) setBar("dsBar", Math.min(100, Math.round((p.bytes / p.total) * 100)));
      $("dsProgress").textContent = `${p.id}: ${fmtMb(p.bytes)}` + (p.total > 0 ? ` of ${fmtMb(p.total)}` : "");
    }
    function onCleanProgress(p) {
      if (st.cleanTotal > 0) setBar("dsBar", Math.min(100, Math.round((p.bytes / st.cleanTotal) * 100)));
      $("dsProgress").textContent = `cleaning: ${fmtMb(p.bytes)} - ${Number(p.documents).toLocaleString("en-US")} documents`;
    }
    return { barStart, barEnd, onDownloadProgress, onCleanProgress };
  }

  const api = { create, fmtMb, utf8Len };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumDatasetsBar = api;
})(typeof window !== "undefined" ? window : globalThis);
