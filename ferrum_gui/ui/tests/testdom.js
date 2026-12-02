// A tiny DOM stand-in for the Node tests (no jsdom, no dependencies). It
// implements only what tooltip.js, live.js and app.js use: elements with
// attributes, classes, children, text, events, simple selectors and layout
// rectangles that a test can set.
"use strict";

const { TextNode } = require("./testdom_nodes.js");
const { Element } = require("./testdom_element.js");

class Document {
  constructor() {
    this.listeners = {};
    this.activeElement = null;
    this.body = new Element("body", this);
    this.documentElement = new Element("html", this);
    this.documentElement.appendChild(this.body);
  }
  createElement(t) { return new Element(t, this); }
  createTextNode(t) { return new TextNode(t); }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  dispatch(type, extra = {}) { (this.listeners[type] || []).forEach((f) => f({ type, ...extra })); }
  getElementById(id) {
    let found = null;
    this.body.walk((n) => { if (!found && n.id === id) found = n; });
    return found;
  }
  querySelectorAll(sel) {
    const out = [];
    this.body.walk((n) => { if (n !== this.body && n.matches && n.matches(sel)) out.push(n); });
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

// Build a Document from the real index.html: every element becomes an Element
// with its attributes (so ids, classes and data-* work), nested as in the
// markup. Text nodes, comments and <head>/<script> contents are skipped.
// The entities a browser decodes inside an attribute value (the page uses these four and &#10;).
const unescapeAttr = (s) => s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#10;/g, "\n").replace(/&amp;/g, "&");
const VOID = new Set(["input", "img", "br", "hr", "meta", "link"]);
function documentFromHtml(html) {
  const doc = new Document();
  const body = html.replace(/<!--[\s\S]*?-->/g, "").replace(/^[\s\S]*?<body[^>]*>/i, "").replace(/<script[\s\S]*?<\/script>/gi, "");
  const stack = [doc.body];
  for (const m of body.matchAll(/<(\/?)([a-zA-Z][\w-]*)\b([^>]*?)(\/?)>/g)) {
    const [, close, tag, attrs] = m;
    if (close) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === tag.toUpperCase()) { stack.length = i; break; }
      }
      continue;
    }
    const el = doc.createElement(tag);
    for (const a of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) {
      el.setAttribute(a[1], a[2] === undefined ? "" : unescapeAttr(a[2]));
    }
    if (tag === "input") {
      el.value = el.getAttribute("value") || "";
      el.checked = el.hasAttribute("checked");
    }
    stack[stack.length - 1].appendChild(el);
    if (!VOID.has(tag) && !m[4]) stack.push(el);
  }
  // <select> value = the `selected` option, else the first; textarea/others start empty.
  doc.querySelectorAll("select").forEach((sel) => {
    const first = sel.querySelector("option[selected]") || sel.querySelector("option");
    sel.value = first ? first.getAttribute("value") || "" : "";
  });
  return doc;
}

module.exports = { Document, Element, documentFromHtml };
