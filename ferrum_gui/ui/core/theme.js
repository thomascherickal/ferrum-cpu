// The header's Light Mode / Dark Mode switch. It was an inline onclick, which the page's
// Content-Security-Policy forbids (csp.test.js), so it is wired here instead.
"use strict";
(function (global) {
  // Flip html[data-theme] between "light" and the default dark theme and relabel the button
  // with the theme a second click would switch to.
  const toggle = (doc, button) => {
    const root = doc.documentElement;
    const toLight = root.getAttribute("data-theme") !== "light";
    if (toLight) {
      root.setAttribute("data-theme", "light");
    } else {
      root.removeAttribute("data-theme");
    }
    button.textContent = toLight ? "Dark Mode" : "Light Mode";
  };
  const wire = (doc) => {
    const button = doc.getElementById("themeSwitch");
    if (button) button.addEventListener("click", () => toggle(doc, button));
  };

  const api = { toggle, wire };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.FerrumTheme = api;
    if (global.document) wire(global.document);
  }
})(typeof window !== "undefined" ? window : globalThis);
