// live.js on the real page: backend text is never markup; dynamically created buttons attach.
// Run with: node ui/tests/live_safety.test.js
"use strict";
const assert = require("node:assert");
const { HW, build, bubbleOf, show } = require("./live_harness.js");

(async () => {
  // 7. Backend text is never parsed as markup.
  {
    const evil = "<img src=x onerror=alert(1)>";
    const { doc, live, state, flushTimers } = build();
    state.hw = { ...HW, gpus: [{ name: evil, memoryMb: 1, cores: 1 }] };
    state.estimate = (a) => ({ kind: a.kind, seconds: null, notes: [evil] });
    doc.getElementById("panel-datasets").classList.remove("active");
    doc.getElementById("panel-train").classList.add("active");
    await live.start();
    show(doc, live, "trStart");
    let imgs = 0;
    for (const root of [bubbleOf(doc), doc.getElementById("hwLine"), doc.getElementById("ferrum-descriptions")]) {
      root.walk((n) => { if (n.tagName === "IMG") imgs++; });
    }
    assert.strictEqual(imgs, 0);
    assert.ok(doc.getElementById("hwLine").textContent.includes(evil));
    assert.ok(bubbleOf(doc).textContent.includes(evil));
    assert.ok(!doc.getElementById("hwLine").innerHTML);
    assert.ok(flushTimers);
  }

  // 8. Dynamically created buttons (dataset catalog) can be attached.
  {
    const { doc, live } = build();
    await live.start();
    const btn = doc.createElement("button");
    btn.dataset.help = "dsCatalogDownload";
    doc.getElementById("panel-datasets").appendChild(btn);
    btn.rect = { left: 10, top: 10, right: 90, bottom: 40, width: 80, height: 30 };
    live.attach(btn);
    assert.ok(btn.getAttribute("aria-describedby"));
    btn.dispatch("focus");
    assert.ok(bubbleOf(doc).textContent.includes("Download (catalog item)"));
    // An element without a help entry is left alone.
    const plain = doc.createElement("button");
    live.attach(plain);
    assert.strictEqual(plain.getAttribute("aria-describedby"), null);
  }

  console.log("live.test.js: all assertions passed");
  console.log("live_safety.test.js: all assertions passed");
})().catch((e) => { console.error(e); process.exit(1); });
