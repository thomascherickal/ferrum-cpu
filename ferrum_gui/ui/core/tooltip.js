// Accessible tooltips for the Ferrum UI: a plain <script> in the browser, `require`d by Node tests.
// - Shows on hover (after a short delay) and immediately on keyboard focus; hides on mouse-leave,
//   blur, scrolling, resizing, and Escape (WCAG 1.4.13).
// - One shared bubble (tooltip_bubble.js); every target also gets a hidden description node and
//   `aria-describedby`, so screen readers always have the (live-updated) text.
// - The pure content and placement functions live in tooltip_content.js (re-exported here).
"use strict";
(function (global) {
  const isNode = typeof module !== "undefined" && module.exports;
  const C = isNode ? require("./tooltip_content.js") : global.FerrumTooltipContent;
  const B = isNode ? require("./tooltip_bubble.js") : global.FerrumTooltipBubble;
  const { plainText, HOVER_MS } = C;

  function createTooltips(env = {}) {
    const doc = env.document || document;
    const setT = env.setTimeout || setTimeout;
    const clearT = env.clearTimeout || clearTimeout;
    const viewport = env.viewport || (() => ({ width: window.innerWidth, height: window.innerHeight }));
    const win = env.window || (typeof window !== "undefined" ? window : null);
    const { bubble, store, render, position, placeInTopLayer } = B.createBubble(doc, viewport);

    const targets = new Map(); // element -> { getContent, descNode }
    let current = null; // element whose tooltip is visible
    let dismissed = null; // element dismissed with Esc until the pointer/focus leaves
    let timer = null;
    let seq = 0;
    function show(el) {
      const t = targets.get(el);
      if (!t || dismissed === el) return;
      const content = t.getContent();
      if (!content) return;
      render(content);
      placeInTopLayer(el);
      bubble.classList.remove("hidden");
      current = el;
      position(el);
    }
    function hide() {
      clearT(timer);
      timer = null;
      current = null;
      bubble.classList.add("hidden");
    }
    function leave(el) {
      if (dismissed === el) dismissed = null;
      if (current === el || timer) hide();
    }

    // Update one target's screen-reader description (and the bubble if visible).
    function refreshTarget(el) {
      const t = targets.get(el);
      if (!t) return;
      const content = t.getContent();
      t.descNode.textContent = plainText(content);
      if (current === el && content) {
        render(content);
        position(el);
      }
    }

    function attach(el, getContent) {
      if (targets.has(el)) { targets.get(el).getContent = getContent; refreshTarget(el); return; }
      const descNode = doc.createElement("span");
      descNode.id = "ferrum-desc-" + (++seq);
      store.appendChild(descNode);
      targets.set(el, { getContent, descNode });
      el.setAttribute("aria-describedby", descNode.id);
      descNode.textContent = plainText(getContent());
      const label = el.closest ? el.closest("label") : null;
      for (const node of label && label !== el ? [el, label] : [el]) {
        node.addEventListener("mouseenter", () => {
          clearT(timer);
          timer = setT(() => show(el), HOVER_MS);
        });
        node.addEventListener("mouseleave", () => leave(el));
      }
      el.addEventListener("focus", () => show(el));
      el.addEventListener("blur", () => leave(el));
    }

    function refreshAll() { for (const el of targets.keys()) refreshTarget(el); }

    doc.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && current) {
        dismissed = current;
        hide();
      }
    });
    if (win && win.addEventListener) {
      win.addEventListener("resize", hide);
      win.addEventListener("scroll", hide, true);
    }

    return { attach, refreshTarget, refreshAll, show, hide, isVisible: () => current !== null, current: () => current, bubble, store };
  }

  const api = { ...C, createTooltips };
  if (isNode) module.exports = api;
  else global.FerrumTooltip = api;
})(typeof window !== "undefined" ? window : globalThis);
