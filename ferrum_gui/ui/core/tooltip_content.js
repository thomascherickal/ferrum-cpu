// Pure tooltip content and placement for tooltip.js (no DOM; unit-tested).
// - Content comes from a help.js entry (`contentFromHelp`) or from a plain
//   `data-tip` attribute (`contentFromTip`, no title). Every tip has at least
//   MIN_WORDS words (`wordCount`); tooltips_guard.test.js enforces it.
// - `placeTooltip` is pure and unit-tested.
"use strict";
(function (global) {
  const HOVER_MS = 350;
  const GAP = 8;
  const MARGIN = 8;
  const MIN_WORDS = 30;

  // Words in `text`: its whitespace-separated pieces. The one counter the guard test uses.
  const wordCount = (text) => String(text == null ? "" : text).split(/\s+/).filter(Boolean).length;

  // A `data-tip` attribute value -> renderable content (null when empty). `current`, when
  // given and not empty, is the element's live text, appended as a "Now" section.
  function contentFromTip(text, current) {
    const t = String(text == null ? "" : text).trim();
    if (!t) return null;
    const now = String(current == null ? "" : current).trim();
    return { title: "", sections: now ? [{ label: null, text: t }, { label: "Now", text: now }] : [{ label: null, text: t }] };
  }

  // Where to put a tooltip of size `tip` next to `anchor`, inside `vp`.
  // Prefers below the anchor, then above, then the side with more room; always
  // clamped so the bubble stays inside the viewport (never negative).
  function placeTooltip(anchor, tip, vp, gap = GAP, margin = MARGIN) {
    const maxLeft = Math.max(margin, vp.width - tip.width - margin);
    const left = Math.min(Math.max(anchor.left, margin), maxLeft);
    const below = vp.height - anchor.bottom - gap - margin;
    const above = anchor.top - gap - margin;
    let placement = "below";
    if (tip.height > below && (tip.height <= above || above > below)) placement = "above";
    let top = placement === "below" ? anchor.bottom + gap : anchor.top - gap - tip.height;
    const maxTop = Math.max(margin, vp.height - tip.height - margin);
    top = Math.min(Math.max(top, margin), maxTop);
    return { left, top, placement };
  }

  // Help entry (field or button) -> renderable content, tailored to the UI mode.
  // Beginner: `New to AI?` then `What it is`/`What it does` (no `How it works`).
  // Any other mode (expert, unset): `What it is`/`What it does` then `How it works` (no `New to AI?`).
  // An entry without `beginner` text keeps its `How it works` in Beginner mode, so the card is never thinner than the entry.
  function contentFromHelp(entry, mode) {
    if (!entry) return null;
    const isBeginner = mode === "beginner";
    const button = typeof entry.does === "string";
    const sections = [];
    if (isBeginner && entry.beginner) sections.push({ label: "New to AI?", text: entry.beginner });
    sections.push({ label: button ? "What it does" : "What it is", text: button ? entry.does : entry.what });
    if (entry.how && (!isBeginner || !entry.beginner)) sections.push({ label: "How it works", text: entry.how });
    return { title: entry.title, sections };
  }

  // Plain-text rendering for screen readers (and tests): one sentence per part.
  function plainText(content) {
    if (!content) return "";
    const stop = (t) => (/[.!?]$/.test(t) ? t : t + ".");
    const parts = content.title ? [stop(content.title)] : [];
    for (const s of content.sections) parts.push(stop(s.label ? `${s.label}: ${s.text}` : s.text));
    return parts.join(" ");
  }

  const api = { placeTooltip, contentFromHelp, contentFromTip, plainText, wordCount, HOVER_MS, MIN_WORDS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumTooltipContent = api;
})(typeof window !== "undefined" ? window : globalThis);
