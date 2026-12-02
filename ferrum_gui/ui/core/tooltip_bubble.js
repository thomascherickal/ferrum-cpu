// The one shared tooltip bubble of tooltip.js and its hidden description store: building them,
// rendering content into the bubble, positioning it and keeping it in the top layer.
// - All text is set with textContent, never innerHTML.
// - CSP: the page forbids inline styles. Only CSSOM (`element.style.left = ...`)
//   is used for positioning; it is allowed, unlike a style="" attribute.
"use strict";
(function (global) {
  const C = typeof module !== "undefined" && module.exports ? require("./tooltip_content.js") : global.FerrumTooltipContent;

  function createBubble(doc, viewport) {
    const bubble = doc.createElement("div");
    bubble.id = "ferrum-tooltip";
    bubble.className = "tip hidden";
    bubble.setAttribute("role", "tooltip");
    bubble.setAttribute("aria-hidden", "true"); // the sr-only description carries the text
    const store = doc.createElement("div"); // visually hidden descriptions
    store.className = "sr-only";
    store.id = "ferrum-descriptions";
    doc.body.appendChild(bubble);
    doc.body.appendChild(store);

    function render(content) {
      bubble.textContent = "";
      if (content.title) {
        const h = doc.createElement("div");
        h.className = "tip-title";
        h.textContent = content.title;
        bubble.appendChild(h);
      }
      for (const s of content.sections) {
        const p = doc.createElement("p");
        p.className = "tip-sec" + (s.tone ? " tip-" + s.tone : "");
        if (s.label) {
          const b = doc.createElement("b");
          b.textContent = s.label + ": ";
          p.appendChild(b);
        }
        p.appendChild(doc.createTextNode(s.text));
        bubble.appendChild(p);
      }
    }

    function position(el) {
      const r = el.getBoundingClientRect();
      const t = bubble.getBoundingClientRect();
      const pos = C.placeTooltip(r, { width: t.width, height: t.height }, viewport());
      bubble.style.left = pos.left + "px";
      bubble.style.top = pos.top + "px";
      bubble.setAttribute("data-placement", pos.placement);
    }

    // A modal <dialog> lives in the browser's top layer, above everything outside it whatever the
    // z-index, so a bubble kept in <body> would render behind it. Inside an open dialog the
    // bubble is moved into that dialog (position: fixed still places it by viewport
    // coordinates); everywhere else it lives in <body>.
    function placeInTopLayer(el) {
      const dlg = el.closest ? el.closest("dialog") : null;
      const host = dlg && dlg.open ? dlg : doc.body;
      if (bubble.parentNode !== host) host.appendChild(bubble);
    }

    return { bubble, store, render, position, placeInTopLayer };
  }

  const api = { createBubble };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumTooltipBubble = api;
})(typeof window !== "undefined" ? window : globalThis);
