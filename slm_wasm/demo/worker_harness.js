// Test harness for worker.test.js: runs the real worker.js in a vm against a fake `Slm`.
"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const file = path.join(__dirname, "worker.js");
// Blank the import line (keeping the exact same byte length!) and run the rest under worker.js's
// own absolute filename, so V8's byte-offset coverage maps every line of the real file accurately.
const src = fs.readFileSync(file, "utf8").replace(/^import .*$/m, (m) => " ".repeat(m.length));
assert(!/^import /m.test(src), "the import line was not removed");

const busy = (ms) => { for (const t = Date.now(); Date.now() - t < ms; ); };

// Chunks "a0".."a{n-1}", each taking `ms` to produce, like a slow model.
function fakeSlm(n, ms) {
  return class {
    constructor(bytes) { assert(bytes instanceof Uint8Array); this.i = 0; this.n = 0; }
    info() { return '{"params":1}'; }
    start() { this.i = 0; this.n = 0; this.live = true; }
    next_chunk() {
      if (!this.live || this.i >= n) return undefined;
      busy(ms);
      this.n += 1;
      return "a" + this.i++;
    }
    cancel() { this.live = false; }
    tokens_generated() { return this.n; }
  };
}

// Boot a worker with `Slm`; resolves with { post(msg), out: [messages], wait(pred) }.
function boot(Slm) {
  const out = [];
  const self = { postMessage: (m) => out.push(m) };
  vm.runInNewContext(src, { self, init: async () => {}, Slm, setTimeout, performance, Uint8Array, Error, String }, { filename: file });
  const waiters = [];
  const poll = () => { for (const w of [...waiters]) if (out.some(w.pred)) { waiters.splice(waiters.indexOf(w), 1); w.ok(); } };
  const push = out.push.bind(out);
  out.push = (m) => { push(m); poll(); return out.length; };
  return {
    out,
    post: (m) => self.onmessage({ data: m }),
    wait: (pred) => new Promise((ok) => { waiters.push({ pred, ok }); poll(); }),
  };
}

module.exports = { fakeSlm, boot };
