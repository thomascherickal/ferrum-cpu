// Help data part 09 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    svPort: {
      title: "Port",
      what: "The number that, together with the host, forms the address programs connect to, for example 127.0.0.1:8080. Default 8080; 0 means pick any free port.",
      how: "If another program already uses the port, Start server fails and says so; choose another number or 0. The address that was chosen is shown after the start.",
      beginner: "If the host is a building, the port is the door number. Use 0 when you do not care which door; the Studio tells you which one it got.",
    },
    svMaxBatch: {
      title: "Max batch",
      what: "The most texts one request may contain. A request with more is refused with an error before any work is done. Default 64.",
      how: "Raise it for a harness that sends big batches, lower it to keep requests small. Each text is still processed one after the other.",
      beginner: "A limit that protects the server from one huge request taking all your computer's time.",
    },
    svMaxChars: {
      title: "Max characters per text",
      what: "The longest single text (prompt, context or continuation) the server accepts, counted in characters. Default 65536.",
      how: "Longer texts are refused with an error. Models only look at their context window anyway, so a very high value rarely helps.",
      beginner: "Another safety limit: a text longer than this is turned away instead of being worked on for ages.",
    },
    svMaxBody: {
      title: "Max request body (bytes)",
      what: "The biggest request the server will even read, in bytes. Default 8388608, which is 8 MiB.",
      how: "A bigger request is refused with error 413 before it is read. Keep it above max batch times max characters if you use both near their limits.",
      beginner: "A byte is one character of plain English text, so 8 MiB is roughly an 8 million letter message.",
    },
    svMaxTokens: {
      title: "Max tokens per generation",
      what: "The most new tokens a single generate request may ask for. Default 4096.",
      how: "A request that asks for more is refused. Generating is slow on a CPU, so a lower value keeps each answer quick.",
      beginner: "A token is a small piece of a word. 4096 tokens is several pages of text; small models rarely stay sensible that long.",
    },
    svQuant: {
      title: "Precision (imported GGUF)",
      what: "How the weights of an imported Llama or Qwen GGUF are held in memory while the server runs: int8 (the default), int4 or f32. Ferrum's own models load as saved and ignore it.",
      how: "int4 needs the least RAM, about half of int8, and f32 keeps the original precision at four times the memory of int8. It is the same as the --quant flag of ferrum-serve and is locked while the server runs.",
      beginner: "Quantization rounds each number to fewer bits, like saving a photo at lower quality: smaller and faster, slightly less accurate.",
    },
    svRepPenalty: {
      title: "Repetition penalty",
      what: "The default repetition penalty of generate requests: a number above 0 that makes tokens already used less likely. 1 means off; a request may still send its own value.",
      how: "Values a little above 1, such as 1.1 to 1.3, reduce loops in generated text; much higher values make the text erratic. It is the same as --repetition-penalty of ferrum-serve.",
      beginner: "A small model can get stuck repeating itself. This setting nudges it to pick new words, like a friend who says you already said that.",
    },
    svForce: {
      title: "Load even if it may exceed available RAM",
      what: "Skips the safety check that refuses to load an imported GGUF estimated to use more than 90 percent of your free RAM. It is the same as --force of ferrum-serve.",
      how: "If the estimate is right, the computer will start swapping to disk (very slow) or the load fails. Only tick it if you know the estimate is too pessimistic.",
      beginner: "RAM is the computer's fast working memory. A model that does not fit in RAM makes the whole machine crawl.",
    },
    svToken: {
      title: "Bearer token",
      what: "A secret word that clients must send in an Authorization header (Bearer, then the token) with every request except GET /health. Leave it empty to turn the check off, which is only allowed on this machine.",
      how: "Type your own or press Generate. It is kept in memory while the server runs and is never saved by the Studio, not even in the remembered settings, so it is empty again after a restart. There is no HTTPS, so on a shared network the token keeps honest users out but does not hide traffic from someone who can watch it.",
      beginner: "A token is a password for programs. Clients must send it with each request, like showing a membership card at the door.",
    },
    svShowToken: {
      title: "Show token",
      what: "Shows the token in the field instead of dots, so you can read or copy it.",
      how: "Tick it right after pressing Generate to copy the new token before you start the server. Untick it when others can see your screen.",
      beginner: "Normally a password is hidden as dots while you type. This switch lets you look at it.",
    },
    // ── System ────────────────────────────────────────────────────────────
    sysOn: {
      title: "Monitoring on",
      what: "Turns the live CPU and memory readout on or off (also the small gauges in the top bar).",
      how: "While on, the app asks the system for the numbers every Interval seconds. The cost is negligible, but you can turn it off while a long run needs every cycle.",
      beginner: "It shows how busy your computer is, which tells you whether training is really using all your CPU cores.",
    },
    sysInterval: {
      title: "Interval (s)",
      what: "Seconds between refreshes of the monitor. Default 1.5, minimum 0.5.",
      how: "Changing it restarts the timer. Shorter intervals look smoother but use slightly more CPU, and anything below 0.5 is raised to 0.5. The value is in seconds and may have a decimal part.",
      beginner: "How often the numbers update. One to two seconds is plenty for watching a long training run; you do not need it faster.",
    },

    // ── Buttons ───────────────────────────────────────────────────────────
    dsCatalogLoad: {
      title: "Refresh list",
      does: "Reloads the built-in list of small, CPU-friendly datasets (HuggingFace and Kaggle) shown below.",
      how: "The list is built into the app, not fetched from the internet, and keeps only entries of at most 200 MB. It is also loaded once when the window opens; a failure is shown under the catalog.",
      kind: "instant",
    },
    dsCatalogDownload: {
      title: "Download (catalog item)",
      does: "Downloads this dataset file into the download folder, with a size cap of 512 MiB, and then fills in the local file field.",
      kind: "download",
      beginner: "How long it takes depends on your internet connection and the file size shown on the card.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
