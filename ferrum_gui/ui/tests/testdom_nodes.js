// testdom.js pieces: the class list, text nodes and the selector matcher of the stub DOM.
"use strict";

class ClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  add(...c) { c.forEach((x) => this.set.add(x)); }
  remove(...c) { c.forEach((x) => this.set.delete(x)); }
  contains(c) { return this.set.has(c); }
  toggle(c, on) { (on === undefined ? !this.set.has(c) : on) ? this.set.add(c) : this.set.delete(c); }
}

class TextNode {
  constructor(t) { this.data = String(t); this.parentNode = null; }
  get textContent() { return this.data; }
  walk() {}
}

function matchOne(el, sel) {
  if (!sel) return false;
  const m = sel.match(/^([a-zA-Z][\w-]*)?(#[\w-]+)?((?:\.[\w-]+)*)(\[[\w-]+(?:="[^"]*")?\])?$/);
  if (!m) throw new Error("testdom: unsupported selector " + sel);
  const [, tag, id, classes, attr] = m;
  if (tag && el.tagName !== tag.toUpperCase()) return false;
  if (id && el.id !== id.slice(1)) return false;
  for (const c of (classes || "").split(".").filter(Boolean)) if (!el.classList.contains(c)) return false;
  if (attr) {
    const [, k, v] = attr.match(/^\[([\w-]+)(?:="([^"]*)")?\]$/);
    if (!el.hasAttribute(k) || (v !== undefined && el.getAttribute(k) !== v)) return false;
  }
  return true;
}

module.exports = { ClassList, TextNode, matchOne };
