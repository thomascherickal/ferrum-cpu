// The pure formatters and drawing helpers of common.js: byte and parameter counts, a progress
// bar's fill and the loss chart.
"use strict";
(function (global) {
  function fmtBytes(b) {
    const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; let n = b;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return n.toFixed(1) + " " + u[i];
  }

  function fmtParams(n) {
    if (!Number.isFinite(n) || n <= 0) return "—";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(0) + " K";
    return n.toFixed(0);
  }

  // Set a progress bar's fill (`pct` 0-100) and the aria-valuenow of its progressbar host.
  function setBar($, id, pct) {
    const bar = $(id);
    bar.style.width = pct + "%";
    if (bar.parentNode && bar.parentNode.setAttribute) bar.parentNode.setAttribute("aria-valuenow", String(Math.round(pct)));
  }

  // Redraw a loss curve on the canvas `id` from `history` (an array of numbers).
  function drawLoss($, id, history) {
    const c = $(id), ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    const cs = (typeof getComputedStyle === "function" && typeof document !== "undefined")
      ? getComputedStyle(document.documentElement) : null;
    const bg = (cs && cs.getPropertyValue("--bg2").trim()) || "#1e293b";
    const accent = (cs && cs.getPropertyValue("--accent").trim()) || "#ea580c";
    const muted = (cs && cs.getPropertyValue("--muted").trim()) || "#94a3b8";
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
    if (history.length < 2) return;
    const max = Math.max(...history), min = Math.min(...history);
    const pad = 8, span = (max - min) || 1;
    ctx.strokeStyle = accent; ctx.lineWidth = 2; ctx.beginPath();
    history.forEach((v, i) => {
      const x = pad + (i / (history.length - 1)) * (w - 2 * pad);
      const y = pad + (1 - (v - min) / span) * (h - 2 * pad);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = muted; ctx.font = "11px monospace";
    ctx.fillText("loss " + max.toFixed(4), pad, 14);
    ctx.fillText(min.toFixed(4), pad, h - 4);
  }

  const api = { fmtBytes, fmtParams, drawLoss, setBar };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumCommonFormat = api;
})(typeof window !== "undefined" ? window : globalThis);
