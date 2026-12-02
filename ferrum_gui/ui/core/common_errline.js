// The inline error lines of common.js: the message (cut when long, with a button for the rest),
// the hint beneath it and a "Copy details" button. The line itself holds only the message; the
// rest sits in a companion block right after it, built on first use. `err` is anything a catch
// block received (errors.js reads it).
"use strict";
(function (global) {
  // The tool-tips of the two buttons each error line gets (built at runtime, so not in index.html).
  const ERR_TIPS = {
    expand: "Shows the whole error message when it is longer than 300 characters and was cut short with an ellipsis. Press it again, it then reads Show less, to shorten the line back. It changes only this line, not the job or any file.",
    copy: "Copies this error to the clipboard as plain text: its code, the full message, the hint and the time it happened, ready to paste into a bug report. If the clipboard is blocked, a notice asks you to select the message and copy it by hand.",
  };

  // `getLive()` answers live.js once it exists (it gives the error buttons their tool-tips).
  function create({ $, doc, env, getLive, toast }) {
    const E = global.FerrumErrors;
    const mores = new Map(); // error line id -> { box, hint, expand, copy, state }
    function moreFor(el) {
      if (mores.has(el.id)) return mores.get(el.id);
      const mk = (tag, cls, label) => {
        const x = doc.createElement(tag);
        x.className = cls;
        if (label) x.textContent = label;
        return x;
      };
      const m = {
        box: mk("div", "errmore hidden"),
        hint: mk("span", "hint-line"),
        expand: mk("button", "ghost small hidden", "Show full message"),
        copy: mk("button", "ghost small", "Copy details"),
        state: null,
      };
      m.hint.setAttribute("aria-live", "polite");
      for (const b of [m.expand, m.copy]) b.setAttribute("type", "button");
      m.expand.setAttribute("data-tip", ERR_TIPS.expand);
      m.copy.setAttribute("data-tip", ERR_TIPS.copy);
      const live = getLive ? getLive() : null;
      if (live) { live.attach(m.expand); live.attach(m.copy); }
      m.expand.addEventListener("click", () => {
        m.state.open = !m.state.open;
        paint(el, m);
      });
      m.copy.addEventListener("click", async () => {
        const ok = await E.copy(E.details(m.state.err), { navigator: env.navigator, document: doc });
        toast(ok ? "Error details copied" : "Could not copy; select the message and copy it by hand", ok ? "ok" : "error");
      });
      m.box.append(m.hint, m.expand, m.copy);
      if (el.parentNode && el.parentNode.insertBefore) el.parentNode.insertBefore(m.box, el.nextSibling);
      mores.set(el.id, m);
      return m;
    }
    function paint(el, m) {
      const n = E.normalize(m.state.err);
      const cut = E.truncate(n.message);
      el.textContent = m.state.open ? n.message : cut.shown;
      m.hint.textContent = n.hint;
      m.expand.classList.toggle("hidden", !cut.truncated);
      m.expand.textContent = m.state.open ? "Show less" : "Show full message";
    }
    function setErr(id, err) {
      const el = $(id);
      if (!el) return;
      const m = moreFor(el);
      if (err === "" || err == null) {
        m.state = null;
        el.textContent = "";
        m.hint.textContent = "";
        m.box.classList.add("hidden");
        return;
      }
      m.state = { err, open: false };
      paint(el, m);
      m.box.classList.remove("hidden");
    }
    function clearErr(id) { setErr(id, ""); }
    return { setErr, clearErr };
  }

  const api = { create, ERR_TIPS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.FerrumCommonErrline = api;
})(typeof window !== "undefined" ? window : globalThis);
