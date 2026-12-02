<p align="center"><img src="docs/assets/logo.png" width="96" alt="Ferrum logo"></p>

# The Ferrum Manual

This manual covers everything about *using* Ferrum. It starts from first
principles for readers who have never trained a model. It then walks through
preparing data, training, generating, evaluating, running external models, the
GUI, and deployment. It ends with the complete reference.

For a one-page overview and installation, see [README.md](README.md). For
executed walk-throughs with real output, see [SAMPLES.md](SAMPLES.md). For what
is implemented, tested, and planned, see [STATUS.md](STATUS.md).

**How to read it.**

- New to all of this? Read Part I in order, then §6.10, a complete worked
  walkthrough, and try [SAMPLES.md](SAMPLES.md).
- Know the basics already? Go to Part II and read only the chapter for the
  task in front of you.
- Integrating the library? Part III is the reference.

The manual separates *excitement* from *honesty* on purpose. Several chapters
explain what Ferrum and small models can do. [§17](#17-limits-an-honest-critique)
is about what they cannot do, and never will. [§3](#3-data-decides-garbage-in-garbage-out)
argues the point beginners miss most often: the **data**, not the model,
usually decides whether a project succeeds.

---

## Contents

**Part I — Foundations**
1. [Generative AI, SLMs, and Transformers from zero](#1-generative-ai-slms-and-transformers-from-zero)
2. [Why Rust, and what few dependencies buy](#2-why-rust-and-what-few-dependencies-buy)
3. [Data decides: garbage in, garbage out](#3-data-decides-garbage-in-garbage-out)

**Part II — Using Ferrum**

4. [How Ferrum is built](#4-how-ferrum-is-built)
5. [Preparing a corpus](#5-preparing-a-corpus)
6. [Training an SLM](#6-training-an-slm)
7. [Generating text](#7-generating-text)
8. [Evaluating a model](#8-evaluating-a-model)
9. [GGUF: Ferrum models, other runtimes, serving, and external models](#9-gguf-ferrum-models-other-runtimes-serving-and-external-models)
10. [The GUI (Ferrum SLM Studio)](#10-the-gui-ferrum-slm-studio)
11. [Deploying models](#11-deploying-models)

**Part III — Reference**

12. [Library API reference](#12-library-api-reference)
13. [Performance and benchmarks](#13-performance-and-benchmarks)
14. [Working with any language](#14-working-with-any-language)
15. [Use cases and applications](#15-use-cases-and-applications)
16. [FAQ](#16-faq)
17. [Limits: an honest critique](#17-limits-an-honest-critique)

[Sources](#sources)

---

# Part I — Foundations

## 1. Generative AI, SLMs, and Transformers from zero

> **Who this is for:** someone who has heard "AI", "language model", or
> "transformer" but could not confidently explain them. No maths required.

### 1.1 The single idea: guess the next piece

Shown *"The cat sat on the ____"*, you think "mat". You are not remembering
that sentence. You are predicting what is likely to come next. A **language
model** is a program trained on large amounts of text to do exactly this: given
some text, predict the next small piece. Append the prediction, predict again,
and repeat, and the machine *generates* new text one piece at a time. This loop
is **autoregressive generation**.

Because each piece depends on the one before, generation is *inherently
sequential*. That one fact explains why text generation is hard to speed up
with more CPU cores ([§13](#13-performance-and-benchmarks)).

**Generative AI** is the umbrella term for systems that *produce* content, as
opposed to systems that *classify* it.

### 1.2 Training

A fresh model's internal numbers (**parameters**, or **weights**) are random,
so its guesses are gibberish. **Training** repeatedly does the following:

1. Show the model real text and hide what comes next.
2. Let it guess.
3. Score how wrong it was. This score is the **loss**.
4. Nudge every weight slightly in the direction that would have reduced the
   loss (**backpropagation** and **gradient descent**, which Ferrum writes out
   by hand).

One pass over the training text is an **epoch**. Falling loss means the model
is getting less wrong.

> **Key intuition:** a model is not a database that looks up answers. It is a
> large adjustable function tuned so that plausible text comes out. That is
> also why it can be confidently wrong ([§17](#17-limits-an-honest-critique)).

### 1.3 Tokens and byte-level BPE

Computers see numbers, not letters. A **tokenizer** chops text into
**tokens** and gives each one an ID. A token can be a word, part of a word, a
character, or a byte.

- One token per character is simple but wasteful: the model takes many tiny
  steps to produce one word.
- One token per word is compact but breaks on words it has never seen.
- **Byte-Pair Encoding (BPE)** is the compromise used by GPT-2, GPT-4, and
  most modern models. It starts from a small alphabet and *learns* to merge the
  most frequent adjacent pairs into new tokens.

Ferrum uses **byte-level BPE**, which starts from the 256 possible byte values.
Every file in every language is made of those 256 values, so **any text can be
tokenized** (English, emoji, Chinese, Arabic, code) and there is no "unknown
character" error.

### 1.4 The Transformer

The 2017 paper *Attention Is All You Need* introduced the **Transformer**, the
architecture behind nearly every modern language model. Its key mechanism is
**self-attention**: while processing one token, the model looks at every other
token in its context and weights the relevant ones. In *"The animal didn't
cross the street because **it** was too tired"*, attention lets "it" draw on
"animal".

| Term | Plain-language meaning |
|---|---|
| Self-attention | Every token looks at every other token and decides what is relevant |
| Multi-head attention | Several attention "viewpoints" in parallel, each catching a different relationship |
| Embedding | A lookup table that turns token IDs into lists of numbers |
| Positional encoding | Tells the model the *order* of tokens, since attention sees them all at once |
| Feed-forward network (FFN) | A small neural network applied after attention |
| Layer normalization | Keeps numbers in a healthy range so training stays stable |
| Block / layer | One round of attention + FFN + normalization; stacking blocks learns deeper patterns |
| Context window | How many tokens the model can see at once |

Ferrum implements two Transformer flavours by hand. One is its own design,
which you train from your text. The other is the Llama/Qwen design it imports
from downloaded files ([§4](#4-how-ferrum-is-built)).

### 1.5 LLMs and SLMs

**Large language models** (ChatGPT, Claude, Gemini, Llama) have billions to
trillions of parameters, cost millions to train, and usually run in the cloud.
**Small language models** use the same architecture kept deliberately small:
generally under about 10 billion parameters, often far smaller. That lets them
run on laptops, phones, and microcontrollers. Recent industry research argues
SLMs are "sufficiently powerful, inherently more suitable, and necessarily more
economical" for the many narrow, repetitive jobs that make up most real AI
pipelines. The advantages: lower latency, less memory, lower cost, easier
deployment, and private offline operation.

> **Where Ferrum sits:** at the *very small* end. Ferrum trains models from
> about 0.1M to about 30M parameters on a laptop CPU, and runs or fine-tunes
> small open models that others trained. That makes it excellent for learning,
> experimentation, and narrow tasks, and unsuitable as a ChatGPT replacement.

### 1.6 Training and inference

**Training** teaches the model: slow, done once, compute-heavy. **Inference**
uses the trained model to generate or predict: fast and repeated. Ferrum does
both on the CPU in one tool. It can also run and fine-tune models someone else
trained.

### 1.7 The journey of one sentence

```text
"the quick brown fox"
   │ (1) TOKENIZER  → [412, 88, 1290, 77]
   │ (2) EMBEDDING  → a vector of numbers per token
   │ (3) TRANSFORMER BLOCKS → attention + FFN, several times
   │ (4) OUTPUT     → a probability for every possible next token
   │                  " jumps" 71%, " ran" 9%, " sat" 4%, …
   │ (5) SAMPLING   → pick one (temperature = how adventurous)
   └──► append " jumps" and repeat from (1)
```

**Temperature** controls how adventurous sampling is. Low values (0.1–0.3)
play it safe and repeat learned patterns. High values (0.8 and up) give more
variety and more risk.

---

## 2. Why Rust, and what few dependencies buy

### 2.1 Rust in one minute

**Rust** compiles to native machine code like C and C++, but its compiler
enforces ownership rules that make whole categories of memory bugs impossible
to compile. You get C-level speed with guarantees C cannot offer, and no
garbage collector pausing the program.

### 2.2 The three guarantees

- **Memory safety without a garbage collector.** There are no surprise pauses
  while tokens are streaming.
- **`#![forbid(unsafe_code)]` in every crate.** The compiler rejects the code if
  it uses Rust's `unsafe` escape hatch, and a repo-wide test (`test_no_unsafe`)
  scans every source file for `unsafe` and checks that every crate root
  forbids it. The cost is concrete: reading a downloaded model cannot use
  memory-mapping (which needs `unsafe`), so Ferrum streams files with ordinary
  safe reads instead. Dependencies may use `unsafe` inside themselves; Ferrum
  calls only their safe APIs, which rules out `unsafe fn` entry points such as
  `matrixmultiply::sgemm`.
- **Few dependencies, each with a reason.** `ferrum_core`, the engine, depends
  on two pure-Rust Unicode-table crates and nothing else. It stays `std`-only
  for threading, linear algebra, parsing, and file formats. The other crates add
  what their job needs (§2.2.1). The rule for a new crate:
  1. a benchmark shows a gain (or the crate replaces more code than it adds),
  2. results stay bit-for-bit identical at 1 thread and at N threads (a test
     enforces this), and
  3. `ferrum_core` and `slm_wasm` still build and run on
     `wasm32-unknown-unknown`.

  A crate that fails any of the three is rejected. `deny.toml` lists the
  allowed licences, and `cargo deny check` runs in CI.

### 2.2.1 What is used, and what was tried and not kept

The dependencies as they are in each `Cargo.toml`:

| Crate(s) | Used by | Used for |
|---|---|---|
| `unicode-general-category`, `unicode-normalization` | `ferrum_core` | The GPT-2 pre-tokenizer's `\p{L}`/`\p{N}` classes, and NFKC for `prepare --nfkc`. Both are pure Rust tables and build for `wasm32`. |
| `sha2`, `serde_json` | `slm_cli`, `slm_server` | sha256 in `prepare` manifests and the server's `model_sha256`; `manifest.json`, `eval --json`, and the server's JSON. Hashes are correctness-critical, and a hand-written one is more code to audit. |
| `ctrlc` | `slm_cli` binary only | Catching Ctrl-C (SIGINT) so `train` and `finetune-gguf` save a checkpoint before exiting. Safe std cannot catch a signal and the repo forbids `unsafe`; `ctrlc` 3.5.2 (MSRV 1.69) runs the handler on its own thread. Not in `ferrum_core`, `slm_server`, `slm_wasm` or `ferrum_gui`. |
| `axum`, `tokio`, `serde` | `slm_server` only | The HTTP server. The engine does not depend on them. |
| `wasm-bindgen` | `slm_wasm` only | Browser bindings. |
| `tauri` and friends | `ferrum_gui` only | The desktop GUI, outside the workspace. |

Three matmul or threading crates were benchmarked against the hand-written
kernel and worker pool on the 507,552-parameter reference model. None is in
the tree. All rows are the median of three runs of `scripts/bench_slm.sh` and
`cargo bench --bench gemm` at 8 threads on the machine in
[Samples §9](SAMPLES.md#9-benchmarking), measured on 2026-10-24 with the low-memory
build settings (`CARGO_PROFILE_RELEASE_LTO=off`, 16 codegen units).

| Candidate | Train tokens/s | Eval s | Generate ms/token | GEMM 2048³ GFLOP/s | Outcome |
|---|---:|---:|---:|---:|---|
| Starting point: previous kernel, hand-written pool | 6,726 | 1.63 | 0.292 | 35.2 | |
| `rayon` pool instead of the hand-written pool | 6,836 (+1.6%) | 1.49 | 0.293 | 33.0 | Rejected: no gain. |
| `ndarray` (`matrixmultiply` backend) | 9,429 (+40%) | 1.44 | 0.459 | 176.9 | Not adopted: it clears the 10% bar but makes generation 57% slower, and it would be the engine's first dependency on the hot path. A hybrid (`ndarray` for large matmuls, own kernel for single-token decode) gave 9,036 (+34%) at 0.301 ms/token. Whether to take it is an open decision ([Status §6](STATUS.md#6-roadmap)). |
| `faer` | 8,368 (+24%) | 1.50 | 0.235 | 158.2 | Rejected: it failed the thread-count determinism rule. |
| **A 4×8 register tile in the existing kernel (kept)** | **8,056 (+20%)** | 1.48 | 0.304 | 49.8 | Kept. Safe `std` Rust, and bit-identical results to the kernel it replaced. |

**Copying the operands (P2a, 2026-10-27).** The persistent pool needs owned
inputs, so every pooled matmul copies `A` and `B` into `Arc<[f32]>` and each
worker returns an owned block that the caller copies into the output. A
counter around the copies measured about 9% of the wall time of a reference
training run (941 ms of 10.9 s over 20,000 calls, on a loaded machine; 5 to 14 µs per call
in a quiet loop). Three ways to avoid them were tried, all in safe `std` Rust:

| Option | Result |
|---|---|
| Recycle the operand buffers between calls (a per-thread free list; the pool hands the operands back) | No effect: interleaved per-call A/B on six model shapes, median -2.6% to +1.6%. The cost is the memory traffic, not the allocation. Not kept. |
| Hold `Linear` weights in an `Arc` and clone it per call | Not done. `Linear.weight`, the training `Param`s and `Tensor.data` are public `Vec<f32>` fields mutated in place (the optimizer, fine-tuning, tying), and the training matmuls do not go through `Linear` at all. An upper bound, from caching both operands by pointer for a fixed `A` and `B`, was 6% to 14% of a call's time. |
| Borrow with `std::thread::scope` and write straight into the output (**kept above 20 M multiply-adds**) | Faster once the multiply dominates the 7 thread spawns, slower below that. Pooled against scoped, alternating per call, four runs, difference of the medians of the calls: 2.4 M multiply-adds +15% to +47%, 7.9 M -9% to +7%, 25 M -4% to -23%, 33 M -8% to -27%, 57 M -26% to -28%, 134 M -13% to -27%, 1,074 M -7% to -13%. `ops` uses the pool below `parallel::SCOPED_MIN_COST` (20 M) and scoped threads from there. |

Rows are split as before, so the results are bit-identical at any thread count
(a new test compares the serial, pooled and scoped paths with a reference for
odd shapes at 1 to 8 row blocks, with and without a bias, and the trained
model's sha256 matches the previous build at 1, 3 and 8 threads).
End to end the effect on the 507,552-parameter model is not measurable (its
matmuls are mostly below the threshold): train 7,725 against 7,703 tokens/s,
eval 1.43 against 1.57 s, generate 0.292 against 0.308 ms/token (new against
previous build, medians of 7 interleaved `bench_slm.sh` rounds; single train
runs spread from 6,533 to 8,569 tokens/s). The gemm benchmark's 512² matmul
went from 4.95 to 4.20 ms (-15%, median of 3 interleaved runs). 256² is
unchanged by construction (below the threshold; +0.4%), and 1024² and 2048² show
no consistent change (+1% and +18% in the three full runs, +2% and +3% in four
more runs of those two sizes, against a run-to-run spread of 10% to 20%).
Machine: 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, 8 CPUs, with a
browser and an IDE open (load average 5 to 14), 2026-10-27.

| Benefit | Why it matters |
|---|---|
| Small, readable engine | The forward and backward pass, the tokenizer, and the GGUF codecs are all in the repo |
| Few crates to vet | `cargo deny check` covers the whole tree; the engine crate has a two-line dependency list |
| Runs anywhere Rust runs | Servers, laptops, Raspberry Pi, browsers |
| Reproducibility | A determinism test blocks any change that makes results depend on the thread count |

### 2.3 Why Rust fits CPU inference

Rust has no global interpreter lock, so it can safely spread work across every
core, which Ferrum does for every matrix multiply. Its efficiency suits edge
and resource-constrained systems. The wider industry is moving the same way:
Burn, Candle, mistral.rs, and MicroFlow all serve or run models in Rust.

### 2.4 One codebase, many destinations

Because the engine is pure Rust, it compiles to **WebAssembly**. A model
trained on your laptop can run entirely in a visitor's browser, with no server,
no API key, and no data leaving their machine ([§11.3](#113-in-the-browser-webassembly)).

### 2.5 The trade-offs, honestly

- Rust is harder to learn than Python. *Using* Ferrum requires no Rust.
- Admitting a crate costs something: more code you did not write, a larger
  build, and a licence and advisory list to watch. The rule above keeps that
  cost to crates that pay for themselves, and for the engine that is two
  Unicode tables.
- Ferrum does not call OpenBLAS or MKL, so it is **not the fastest possible CPU
  engine**. It trades peak speed for transparency, safety, and portability.
- The AI ecosystem still lives mostly in Python, so ready-made Rust resources
  are fewer. (Ferrum's LightEval module and DVC pipeline use Python tools from
  outside the engine.)
- A few deliberate simplifications carry a known ceiling (each is marked `ponytail:`
  in the code; the server job queue is in [§9.7](#97-serving-ferrum-serve)):
  loading a tokenizer file caps the vocabulary it builds at 64 bytes per byte of the
  stored merge state plus 64 MiB, so a tokenizer whose tokens really exceed that (one
  trained on a single giant word) is refused until a lazier vocabulary representation
  exists; the legacy family without transformer blocks re-decodes the
  whole stream on every step (O(n²)), so long generations from it slow down; training
  an imported tied-head Llama/Qwen model allocates a vocabulary-by-width scratch
  buffer on every backward call; and the GUI's Prepare estimate walks the input
  folders on every (debounced) form change, so a huge tree makes its tooltip slow.

---

## 3. Data decides: garbage in, garbage out

> If you read only one chapter before training anything, read this one.

### 3.1 The model is a mirror

A language model sees nothing but its training text. It cannot learn what is
not there, and it cannot un-learn what is. **Garbage In, Garbage Out (GIGO)**
was first recorded in 1957 and is usually credited to IBM's George Fuechsel.
Machine learning amplifies it. A buggy program fails predictably. A model
trained on bad data fails in ways baked invisibly into millions of numbers, and
it fails confidently.

### 3.2 Why data matters even more for small models

A giant LLM can average away noise across trillions of tokens. A small model
cannot. Every token must earn its place, and junk consumes scarce capacity.
Microsoft's *Textbooks Are All You Need* showed a 1.3B model trained on curated
"textbook-quality" data beating models about 10× larger trained on about 100×
more data. **Quality beats volume**, and with Ferrum's tiny models quality is
the only lever you have.

### 3.3 What good data is

| Quality | What goes wrong without it |
|---|---|
| **Relevant** to your task and domain | Train on Shakespeare, get Shakespeare |
| **Representative**, including the right *language* | An English corpus cannot speak French |
| **Clean**: no boilerplate, markup, OCR errors | The model learns `<div>` tags and page numbers |
| **Correct** | Errors are learned and repeated confidently |
| **Consistent** in format | Capacity is wasted on pointless variation |
| **Sufficient and diverse** | The model memorizes instead of generalizing |
| **De-duplicated** | Repeats are over-weighted and encourage memorization |
| **Balanced** | Biased data in, biased output out |
| **Valid UTF-8** | Mojibake in, mojibake out |
| **Legally and ethically yours** | Legal and privacy risk |

A useful test: *if a careful human read this corpus, would they learn the right
thing from it?*

### 3.4 The asymmetry

Good data cannot turn a tiny model into a genius. But bad data guarantees
failure at *any* size. Great data is necessary but not sufficient, and bad data
is sufficient on its own to ruin a model. Spend your effort accordingly.
[§5](#5-preparing-a-corpus) shows the tools Ferrum gives you.

---

# Part II — Using Ferrum

## 4. How Ferrum is built

### 4.1 The workspace

| Part | What it is |
|---|---|
| `ferrum_core` | The engine library. Everything else calls into it. |
| `slm_cli` | The `train_transformer` command-line tool: train, run, generate, eval, eval-gguf, info, prepare, run-gguf, finetune-gguf, export-gguf, export-ollama, export-lmstudio |
| `slm_server` | The `ferrum-serve` HTTP server: log-likelihood, rolling log-likelihood, and generation routes ([§9.7](#97-serving-ferrum-serve)) |
| `slm_wasm` | Browser bindings for trained SLMs |
| `eval/lighteval/` | Python: a LightEval 0.13.0 model class and custom tasks that evaluate a Ferrum model through the server ([§9.8](#98-evaluating-with-lighteval)) |
| `dvc.yaml`, `params.yaml` | The fetch → prepare → train → eval pipeline ([§9.9](#99-dvc-pipeline)) |
| `ferrum_gui` | **Ferrum SLM Studio**, a point-and-click desktop app ([§10](#10-the-gui-ferrum-slm-studio)) |
| `tests` | Integration and regression tests |

### 4.2 Two Transformer stacks

The single most common source of over-claiming is mixing these two up:

| | Ferrum's own (`train_transformer`) | Imported (`llm`) |
|---|---|---|
| Positions | learned absolute embedding | RoPE (rotary) |
| Norm | LayerNorm | RMSNorm |
| FFN | GELU MLP (tanh approximation, as GPT-2) | SwiGLU |
| Attention | dense multi-head | grouped-query (GQA) |
| Training | full backprop, Adam/AdamW, QAT, from scratch | gradient-checked backprop, AdamW fine-tuning (f32) |
| Source | trained from your text | imported from a GGUF file |
| Tokenizer | Ferrum byte-level BPE (stored in the model) | the checkpoint's own (BPE exact, SPM approximate) |
| Ships as | `gpt2`-architecture GGUF (runs in llama.cpp, Ollama, LM Studio, and in Ferrum natively and in WASM) | GGUF |

They share the low-level kernels, worker pool, and quantization grid, and
nothing above that.

### 4.3 Architecture at a glance

```text
Tensor ──► ops (matmul, qlinear, softmax, layernorm)  ──► parallel (persistent worker pool)
   │
   └──► Layer trait: Linear[+packed QWeight] · ActivationLayer · LayerNorm · Embedding
                     · Flatten · TransformerBlock (causal MHA + FFN) · KvCache
Sequential ──► ordered pipeline of layers

tokenizer          ByteBpeTokenizer (byte-level BPE with the GPT-2 pre-tokenizer; char-level fallback)
quant              int8/int4 fake-quant for QAT; packed in-memory QWeight
train_transformer  TransformerNet: backprop, data-parallel epochs, stride, step budgets
slm                GenerativeSLM: config-driven training pipeline, generate, evaluate
meta / loader      ModelMetadata + the GGUF codecs for Ferrum models (GPT-2 layout, generic layout)
dataset            clean_corpus, corpus_stats, validate_for_training, prepare's cleaning steps

── imported architecture ──
gguf / gguf_tokenizer   std-only GGUF v2/v3 reader + the checkpoint's own tokenizer
llm                     LlamaModel: RMSNorm, RoPE, GQA, SwiGLU, KV-cached decode
llm_train               LlamaTrainer: gradient-checked backprop, AdamW, .flck checkpoints
gguf_write              GgufBuilder + block encoders → GGUF v3 export
chat_format             chat-template detection and rendering for instruct models
```

---

## 5. Preparing a corpus

Any UTF-8 text file is a corpus. For a good one, use `prepare`: a repeatable,
streaming cleaner and splitter that records exactly what it did
([Samples §3](SAMPLES.md#3-cleaning-your-own-corpus) runs it on a deliberately messy input).
The same cleaning steps are available as library functions, in the GUI's
**Datasets** tab for a quick single-file clean, and in its **Prepare** tab, which
runs this command's code ([§10.3](#103-the-tabs)).

### 5.1 `train_transformer prepare`

```text
train_transformer prepare --input <file|dir> [--input ...] --out <dir>
    [--doc-sep S] [--lossy] [--nfkc] [--lowercase]
    [--strip-gutenberg] [--min-chars N] [--max-chars N] [--dedup]
    [--val-frac F] [--test-frac F] [--seed N]
```

| Flag | Default | Meaning |
|---|---|---|
| `--input PATH` | required, repeatable | A file or a directory. Directories are walked in sorted order and **every** file in them is read, whatever its extension (hidden files and anything under `--out` are skipped), so a stray `.bin` counts as an invalid-UTF-8 document. A file is one document unless it contains the separator. |
| `--out DIR` | required | Output directory. An input that is one of this run's own outputs is refused. Splits and manifest are written to `*.part` files and renamed into place only after every input was read and validated, so a failed run leaves the previous outputs untouched and a fresh directory empty. |
| `--doc-sep S` | `<\|endoftext\|>` | The string that separates documents inside a file. |
| `--lossy` | off | Replace invalid UTF-8 bytes with U+FFFD. Without it, invalid UTF-8 is an error that names the file and byte offset. |
| `--nfkc` | off | Unicode NFKC normalization. |
| `--lowercase` | off | Lowercase every document. |
| `--strip-gutenberg` | off | Remove the Project Gutenberg header and footer of each book. Handles several books in one file; each book becomes its own document. |
| `--min-chars N` | 1 | Drop documents shorter than `N` characters. |
| `--max-chars N` | 0 (off) | Drop documents longer than `N` characters. |
| `--dedup` | off | Drop exact duplicate documents (a 128-bit content hash; only the hashes are held in memory). |
| `--val-frac F` | 0.05 | Share of documents for the validation split. |
| `--test-frac F` | 0.05 | Share of documents for the test split. |
| `--seed N` | 42 | Seed for the split. |

What it does to each document, in order:

1. Decode UTF-8 (an error, or replacement with `--lossy`). Every line ending
   (CRLF, and the lone CR of old Mac files) becomes `\n`.
2. Split out Gutenberg books if asked.
3. Strip the byte-order mark, zero-width characters (U+200B to U+200D, U+2060,
   U+FEFF), and control characters (NUL included) except newline and tab. They
   are removed, not replaced by a space, so the surrounding text is joined:
   `hello\0world` becomes `helloworld`.
4. Apply NFKC if asked.
5. Fold curly quotes, dashes, and the ellipsis to ASCII, collapse runs of three
   or more newlines, and lowercase if asked.
6. Collapse runs of spaces and trim the document.
7. Apply the length filter, then the duplicate filter.

Each input is read in fixed 1 MiB chunks, so a large file is not loaded whole.

**The split is by document, not by line.** A document goes to `val`, `test`, or
`train` by `H(seed, document) mod 10,000` against the fractions. Three
consequences: the same document always lands in the same split, no document
appears in two splits, and appending new documents later does not move the old
ones. With very few documents a split can be empty. An empty **train** split is an
error (exit 1, nothing written): `train split is empty: N documents found, need at
least 3 (one file is one document unless it contains the separator ...; use
--doc-sep or add more files)`. A single file without `<|endoftext|>` separators is
one document, so split it with `--doc-sep` or give `prepare` more files.

**Outputs.** `out/train.txt`, `out/val.txt`, `out/test.txt` (documents joined by
`\n<|endoftext|>\n`) and `out/manifest.json`.

### 5.2 The manifest

`manifest.json` makes a run auditable.

| Field | Content |
|---|---|
| `ferrum_version` | The version that ran `prepare` |
| `args` | The full argument list |
| `inputs` | For each input: `path`, `bytes`, `sha256` |
| `outputs` | For `train`, `val`, `test`: `path`, `bytes`, `sha256`, `documents`, `chars` |
| `rejected` | Counts by reason: `empty`, `too_short`, `too_long`, `duplicate`, `invalid_utf8`. `invalid_utf8` is always 0 (kept so the manifest layout does not change): invalid bytes are an error, or with `--lossy` the document is kept and counted under `lossy_repaired`. |
| `lossy_repaired` | Only present when non-zero: with `--lossy`, the number of kept documents that had invalid bytes replaced by U+FFFD. Also printed in the summary line. |
| `train_stats` | `corpus_stats` of the train split (`bytes`, `chars`, `lines`, `unique_chars`, `words`) |

The manifest is the commit marker. `prepare` writes everything to `*.part`
files, then removes any old `manifest.json`, renames the splits into place and
renames the new manifest last, so a `manifest.json` in the output folder always
describes a complete set. A crash or a failed rename between the renames can
leave a mix of old and new split files, but then there is no manifest: treat an
output folder without one as unfinished and run `prepare` again.

Tutorial: [docs/RESUME-CANCEL-AND-PREPARE.md](docs/RESUME-CANCEL-AND-PREPARE.md).

If the hashes in two manifests match, the inputs and outputs are byte-identical.
DVC tracks `manifest.json` in git (not in the DVC cache), so a change in the
data shows up in a `git diff`.

### 5.3 Library helpers

The cleaning steps live in `ferrum_core::dataset` as small functions you can
combine: `strip_invisible`, `gutenberg_bodies`, `squeeze_spaces`,
`normalize_nfkc`, `clean_corpus`, `corpus_stats`, and `validate_for_training`.

1. **`clean_corpus(raw, &CleanOptions)`**: strip Gutenberg boilerplate, fold
   punctuation, drop control characters, collapse whitespace, optionally
   lowercase, optionally cap the size. `CleanOptions::default()` strips
   Gutenberg, folds punctuation, drops control characters, and collapses
   whitespace, and does **not** lowercase and does not cap. `prepare` calls it
   with Gutenberg stripping handled separately and adds the other steps above.
2. **`corpus_stats`**: characters, bytes, lines, words, and unique characters.
   A suspiciously low unique-character count points to a corrupt or one-note
   file.
3. **`validate_for_training`**: fails fast, with a reason, if the corpus cannot
   train (for example, it is shorter than the context window).

The GUI **Datasets** tab can also download corpora directly from a URL, from
Hugging Face (including gated files with a token), or from Kaggle. It ships a
small catalog: TinyStories, TinyStories V2 (GPT-4), WikiText-2, Shakespeare,
and Poetry Foundation. A download is written to `<file>.part` and renamed only when
complete; a file over the 512 MiB cap fails with an error instead of being
truncated, and a failed download leaves no partial file.

### 5.4 The default corpus

The DVC pipeline uses the TinyStories V2 (GPT-4) validation file, about 22 MB.
Stories are already separated by `<|endoftext|>`.

| | |
|---|---|
| URL | `https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt` |
| Size | 22,502,601 bytes |
| sha256 | `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` |
| Licence | CDLA-Sharing-1.0 (downloaded, never committed) |

`scripts/fetch.sh <url> <sha256> <out>` downloads with `curl` and fails, leaving
nothing behind, if the checksum does not match. On success it prints only
`curl`'s progress meter.

**Hold text back.** Keep a separate held-out file in the same style that the
model never trains on. `prepare` makes `test.txt` for this. Alternatively,
`--val F` on `train` splits off the last fraction automatically
([§6.6](#66-validation-checkpoints-and-resuming)).

**Checklist before you train**

- [ ] The right content, in the domain and language you want
- [ ] Cleaned of boilerplate, markup, and control characters
- [ ] No large passages repeated many times
- [ ] Comfortably longer than the context window, with real variety
- [ ] Inspected: you looked at `corpus_stats` or `manifest.json` and *read a sample*
- [ ] Held-out text set aside

---

### 5.5 Pre-tokenizing a large corpus

`prepare` streams, but `train` on a text file reads the whole file and holds every
token id in memory (4 bytes each). For a corpus that does not fit, tokenize it
once into a token file and train from that:
[§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files).

## 6. Training an SLM

### 6.1 How training works

Ferrum trains a causal Transformer by cutting the token stream into
**windows** of `context_len` tokens. In each window the model predicts the next
token at *every* position, so one window yields `context_len` training targets.
Minibatches of windows are drawn from a fresh random shuffle each epoch.

- **Window stride** is the distance between window starts. The default is
  `stride = context_len`: windows do not overlap, and **one epoch sees each
  token once**. With `--stride 1` every token starts a window (the legacy
  behaviour), so an epoch trains on each token about `context_len` times and
  costs that much more. With a stride above 1, the window grid gets a random
  offset each epoch, so boundaries differ between epochs.
- **Epochs or a token budget.** Train for `--epochs N` passes, or set
  `--tokens N` (for example `5e7`) to stop after exactly that many training
  tokens (`steps × batch × context`), even partway through an epoch. A budget
  is the right unit for real runs. "Compute-optimal" training is about 20
  tokens per parameter.
- **Quantization-aware training (QAT)** is on by default. Each step runs
  forward and backward against int8-snapped weights while Adam updates
  full-precision masters (a straight-through estimator), so the int8 file you
  ship behaves like the model you trained.

Training is int8 QAT, multi-threaded, and deterministic for a fixed seed,
configuration, and `--threads`. The model is saved as an int8 `gpt2`-architecture
GGUF file (`--quant` picks f32 or int4 instead). If the model file already
exists, `train` loads it instead of retraining; pass `--force` to retrain.

### 6.2 Command-line reference

```text
train_transformer train <corpus.txt | tokens.gguf> <model.gguf> [options]
train_transformer run   <corpus.txt> <model.gguf> <seed text> [options]   # train if needed, then generate
train_transformer tokenize <corpus.txt | dir> --tokenizer <tok.gguf> --out <tokens.gguf> [--doc-sep S]
```

`train` takes a token file (the output of `tokenize`) wherever it takes a text
corpus; it tells them apart by content, not by extension
([§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files)).

`train_transformer --help` prints the same flags, `train_transformer <command> --help`
prints one command's usage and its exact flag list, and `train_transformer --version`
(or `-V`) prints `train_transformer <version>`. Every subcommand uses a strict
parser with its own allow-list of flags:

| Mistake | What happens |
|---|---|
| Unknown flag | Error naming the subcommand and listing the valid flags, for example `unknown flag --contxt for 'train' (valid: --context --embed ...)` |
| Extra positional argument (`info m.gguf extra`) | Error naming the extra token. Only `run`, `generate` and `run-gguf` take free text, which they join into the prompt |
| Value that does not parse (`--context 12x`) | Error naming the flag and the value; never a silent default |
| Flag with no value (`--temp` at the end) | `--temp needs a value` |
| `--checkpoint`, `--tokenizer` or `--resume` naming the same file as the model output (also spelled differently, through `..` or a symlink); `finetune-gguf` output equal to the base model or corpus | Error `X and Y are the same file`, before any work |
| `--epochs 0` (without `--tokens`), `--batch 0`, `--threads` above 1024 (`finetune-gguf` too) | Error naming the flag, before anything trains; `--threads 0` still means auto |
| `--resume` path that does not exist | Error before anything trains; use `--checkpoint` to start a new run |
| Output path that cannot be written (model, `--checkpoint`, `--tokenizer`, `finetune-gguf` `.flck`, `export-gguf` output, `eval --json`) | Error `cannot write <path>: <reason>` in well under a second, before any training or evaluation. Missing parent directories are created first, the same for all of these commands. |

A flag given twice takes its last value, except the repeatable `--stop` and
`--input`. A negative number is read as a value (`--temp -1`, which is then
rejected by the range check). `--verbose` and `-v` are accepted everywhere.
When stdout is closed early (`train_transformer info m.gguf | head -1`) the command
exits 0 quietly instead of printing a panic.

**Model file name.** Model files are GGUF. Use `.gguf`: `model.gguf`. `train` writes the
model and a new tokenizer file atomically (a temporary `<name>.tmp` in the same directory, then a
rename), so an interrupted or failed save leaves any previous file intact and no truncated model.

**Architecture**

| Flag | Default | Meaning |
|---|---|---|
| `--preset tiny\|small\|medium` | none | Starting sizes from [§6.7](#67-sizing-a-run-for-your-machine) for `--context --embed --heads --blocks --hidden --vocab --lr`. An explicit flag overrides the preset's value, in any order; an unknown name is an error that lists the valid ones. Without `--preset` the defaults below are unchanged. |
| `--context N` | 16 | Context window in tokens |
| `--embed N` | 32 | Embedding width (must be divisible by `--heads`) |
| `--heads N` | 4 | Attention heads per block |
| `--blocks N` | 2 | Transformer blocks |
| `--hidden N` | 64 | FFN hidden width (typically 4× `--embed`) |
| `--vocab N` | 512 | `0` = character-level; `≥ 256` = byte-level BPE of that size (the end-of-text token counts toward it). A small corpus can supply fewer merges than that: `train` then prints `vocab: 408 (requested 512, limited by the corpus)` and the model has the smaller vocabulary |

**Schedule and data**

| Flag | Default | Meaning |
|---|---|---|
| `--epochs N` | 100 | Training epochs (ignored when `--tokens` is set) |
| `--tokens N` | 0 (off) | Token budget, e.g. `5e7`; stops mid-epoch if need be. The banner then shows `Epochs  : budget`. |
| `--stride N` | 0 (= context) | Window stride; `1` = legacy full overlap |
| `--batch N` | 16 | Sequences per optimizer step |
| `--tokenizer PATH` | none | Reuse a saved BPE tokenizer (a GGUF file); trained and saved there if missing |
| `--val F` | none | Hold out the last fraction `F` for validation; keep the best epoch. A tokenizer trained in the same run sees only the train portion. |
| `--patience N` | 0 | With `--val`: stop after `N` epochs without improvement (0 = never) |

**Optimization and output**

| Flag | Default | Meaning |
|---|---|---|
| `--lr F` | 0.01 | Adam learning rate (peak rate when `--cosine` is on) |
| `--cosine` | off | Linear warmup, then cosine decay to 0 over the whole run |
| `--warmup N` | 0 | Warmup steps for `--cosine` |
| `--clip F` | 0 (off) | Global gradient-norm clipping threshold |
| `--weight_decay F` | 0 | AdamW decoupled weight decay |
| `--dropout F` | 0 | FFN-hidden dropout during training |
| `--tie` | off | Tie the LM head to the token embedding. The parameter count drops by `vocab × embed`, and the file shrinks by the same amount, because a tied model has no `output.weight` tensor. |
| `--no-qat` | off | Plain f32 training. **QAT is int8 only** (Q8_0). There is no int4 QAT. |
| `--quant f32\|int8\|int4` | `int8` | Precision of the saved file. `int8` is GGUF Q8_0, `int4` is Q4_0 (converted after training, so lossy). |

**Run control**

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint PATH` | none | Write training state (weights + Adam moments + RNG) to a GGUF checkpoint |
| `--checkpoint-every N` | 0 | Checkpoint every `N` optimizer steps (always at the end) |
| `--resume PATH` | none | Resume from that checkpoint and keep writing to it. A resumed run reports the right epoch and step, and with `--val` it restores the best validation score. |
| `--max-seconds F` | none | Stop cleanly after the optimizer step that crosses `F` seconds (fractions allowed). Also stops when the file `<model>.stop` exists. See [§6.6](#66-validation-checkpoints-and-resuming). |
| `--threads N` | 0 (auto) | Data-parallel training workers; `1` = serial. See [§6.8](#68-multi-threading-and-determinism). |
| `--seed N` | 1337 | RNG seed |
| `--force` | off | Retrain even if the model file exists |
| `--sample` | off | Print a short sample after training |
| `--verbose`, `-v` | off | Prints a progress line every 10 optimizer steps: `[train] step S/T  tokens/s R  grad_norm G  elapsed Xs  eta E`. `eta` extrapolates the average step time so far over the remaining steps; `grad_norm` is the global gradient L2 norm before clipping. It does not print per-op logs. |
| `--metrics-csv PATH` | none | Writes one row per optimizer step: `step,epoch,loss,lr,grad_norm,tokens_per_sec,elapsed` (`lr` is the scheduled rate, `tokens_per_sec` is over the time since the previous row and counts a full batch, `elapsed` is seconds since training started). The path is checked for writability before training starts. A resumed run appends to the file. The gradient norm is measured only when this flag or `-v` is on; the trained weights are bit-identical either way. |
| `--debug` | off | Streams the engine's internal trace. Very verbose; use it to debug, not to watch progress. |

The sampling flags `run` shares with `generate` are in [§7](#7-generating-text).
`prepare` is in [§5.1](#51-train_transformer-prepare), `tokenize` in
[§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files), `eval` in
[§8](#8-evaluating-a-model), and the export commands in
[§9.6](#96-one-command-exports).

### 6.3 Choosing a tokenizer

- **`--vocab 0`** (character-level): one token per distinct character. This is
  the simplest and most transparent option, and works well for tiny corpora.
  Character-level generation needs a seed at least `context_len` characters
  long.
- **`--vocab ≥ 256`** (byte-level BPE): subword tokens pack more text into the
  same context window, handle any language, and usually win on real text. Start
  with 512–4096. Larger vocabularies need more data to learn. Values from 1 to
  255 are rejected because the 256-byte base is irreducible.
- **Train once, reuse.** `--tokenizer tok.gguf` writes the learned merge list on
  the first run and loads it on every later run, so tokenizer training is
  skipped and the vocabulary stays stable across experiments and resumes. The
  trainer counts each distinct word once and updates pair counts
  incrementally, so it is fast: 22 MB trains at vocab 4096 in about 0.3 s.
- Merge learning is deterministic. Ties break by pair order, so the same corpus
  and vocab size always give the same tokenizer.

### 6.4 Epochs, stride, and budgets in practice

| You want | Use |
|---|---|
| A quick experiment on a small file | `--epochs 20` (stride = context) |
| A real run sized to compute | `--tokens <20 × params>`, e.g. `--tokens 3e7` for 1.5M params |
| To reproduce a pre-2026-10 run exactly | `--stride 1` (legacy overlapping windows) |

With the default stride, `--epochs` means what it says: passes over the
corpus. Example CLI commands from older docs that used `--epochs 200` with
stride 1 trained on each token thousands of times. Do not copy them.

### 6.5 Optimization and regularization

- **Learning rate.** Small models tolerate `3e-3`–`1e-2`. Above about 5M
  parameters, start near `1e-3`–`3e-3` and use `--cosine --warmup 100–500`.
- **`--clip 1`** prevents rare exploding steps; it is cheap insurance on
  longer runs.
- **`--weight_decay 0.01–0.1` and `--dropout 0.1`** help when held-out
  perplexity lags training perplexity, which is the signature of
  memorization.
- **`--tie`** shares the embedding and output matrices. It saves parameters
  and usually helps small models.
- **`--no-qat`** trains in plain fp32. QAT costs a little speed. Keep it on if
  you will ship int8.

### 6.6 Validation, checkpoints, and resuming

**Validation.** `--val 0.05` holds out the last 5% of the corpus (the
tokenizer is fit on the training part only). After each epoch the model is
scored on it, and the weights with the **lowest validation loss are the ones
saved**, which are not necessarily the last epoch's. `--patience N` stops
early and prints `early stop at epoch 25, best epoch 24 kept` (the epoch numbers
are the real ones from your run). The banner names what is trained and saved:
`int8 QAT` by default, `fp32, no QAT, saved as f32` with `--no-qat --quant f32`.

From a token file, `--val` holds out the last fraction of the *tokens* instead
(the tokenizer is fixed, so it cannot be refit on a head), and that tail is read
into memory: keep the fraction small for a very large corpus
([§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files)).

**Checkpoints.** `--checkpoint run.fckp --checkpoint-every 500` writes the
full training state every 500 steps and at the end: weights, Adam moments,
step count, and RNG. Writes are atomic (temporary file, then rename), so a
crash mid-write never corrupts the checkpoint.

**Resume.** Re-run the *same* command with `--resume run.fckp`. Training
continues from the saved step toward the same budget or epoch count, and the
LR schedule picks up where it stopped. The checkpoint fixes the architecture
and the random state: the banner shows the checkpoint's values, and each
conflicting `--embed`/`--heads`/`--hidden`/`--blocks`/`--seed` prints one line
such as `note: --embed 64 ignored, using 32 from the checkpoint`. A checkpoint
written with a corpus records `sha256:<hex>` of the corpus file (text or token
file) as `ferrum.ckpt.corpus_id`; resuming on a file with another hash is refused
with an error naming both ids (exit 1) and leaves the checkpoint untouched. A
checkpoint without the key (written by an older build) resumes without the check.
The id belongs to the file, not to its text: a checkpoint trained from a text corpus
is refused on the token file made from that text (and the reverse), because the two
files hash differently; resume on the file the run started with.
If its vocabulary or context does not match the run (for example, a different
tokenizer), training refuses rather than silently mixing them. Use
`--tokenizer` so the vocabulary is guaranteed identical. A checkpoint also records
where its epoch began (`ferrum.ckpt.epoch_rng`), so a run resumed from the middle of
an epoch replays the rest of that epoch's batches in their original order and ends
bit-identical to an uninterrupted run (same flags, same `--threads`; tested serial and
with two threads, from text and from a token file). A checkpoint written by a Ferrum
build before this key existed still resumes, but the rest of its partly finished
epoch is reshuffled, so that run ends close to, not bit-identical with, an
uninterrupted one; it prints `note: the checkpoint (step N) predates
ferrum.ckpt.epoch_rng; ...` to say so.
A checkpoint also records the `--batch` and the effective `--stride` it was trained with
(`ferrum.ckpt.batch_size`, `ferrum.ckpt.window_stride`), because a resume with another
value is a different run (the window order and the step count change). Such a resume is
refused (exit 1; in the GUI a Train error) with `--batch is B but the checkpoint was
trained with batch A ...` (or `--stride`), and the checkpoint is untouched. `--lr`,
`--cosine`, `--warmup`, `--clip`, `--weight_decay` and `--dropout` (recorded in
`ferrum.ckpt.lr_settings`) may change: the run proceeds and prints `note: training
settings changed since the checkpoint was written (lr 0.01 -> 0.005, ...)`, since it
no longer matches an uninterrupted run. A checkpoint written before these keys
existed resumes as before and prints `note: the checkpoint predates its recorded
training settings; ... could not be compared`.
**Ctrl-C** (`train` and `finetune-gguf`, with a `--checkpoint`) finishes the
current optimizer step, writes the checkpoint exactly like the stop file, prints
`interrupted at step N: checkpoint written to <path>; resume with --resume <path>`
and exits 130 (the shell's 128 + SIGINT). A second Ctrl-C exits 130 at once. Without
`--checkpoint` it prints `no checkpoint was configured; nothing saved` instead. The
resumed run is bit-identical to an uninterrupted one. SIGTERM, SIGHUP and a power cut
are not caught: the checkpoint on disk is the last periodic one.

Walk-through with a real run: [docs/RESUME-CANCEL-AND-PREPARE.md](docs/RESUME-CANCEL-AND-PREPARE.md).

**Stopping on purpose.** `--max-seconds 3600` stops after the optimizer step
that crosses the budget (fractions are fine). The same happens when the file
`<model>.stop` exists, for example `touch models/slm.gguf.stop` from another
terminal; the file is checked once per step. A stopped run writes the
`--checkpoint`/`--resume` file, saves the model as it stands, deletes the stop
file, prints `stopped early at step N: <reason>; resume with --resume <ckpt>`
and exits 0. Without a checkpoint path the message says so, and the stop cannot
be resumed. A stop that lands on the run's last step is not a stop. The
saved model of a stopped run is a partial model; with `--val` it is the best
epoch so far. `finetune-gguf` takes the same flag and watches `<out.flck>.stop`;
its `.flck` is the checkpoint. Resuming after a stop gives the same model as an
uninterrupted run (tested at an epoch boundary and mid-epoch). Without these flags nothing changes: the
unstopped path is bit-identical.

```bash
train_transformer train big.txt model.gguf --context 128 --embed 128 --heads 4 --blocks 4 \
    --hidden 512 --vocab 2048 --lr 0.003 --tokens 5e7 --cosine --warmup 200 --clip 1 --tie \
    --tokenizer tok.gguf --checkpoint run.fckp --checkpoint-every 500
# …power cut at step 9,000…
train_transformer train big.txt model.gguf <same flags> --resume run.fckp
```

### 6.7 Sizing a run for your machine

Measured on 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz (4 cores / 8 threads, 15 GiB) on 2026-10-26, with int8 QAT, batch 16,
8 threads, and the first 8 MB of the prepared TinyStories training split. Each row
is one short `train` run (16 to 200 steps); tokens/s is the tokens trained divided
by the "Trained in" time, and the peak is the process's resident set from
`/usr/bin/time -v`, which includes training the BPE tokenizer. The binary was the
low-memory build (no LTO), so a shipped build is a little faster, and the desktop
session was running.

| Params | Config (T = context, C = width, L = layers, H = heads, F = FFN hidden, V = vocabulary) | Sec/step | Tokens/s | Peak RAM | Tokens/day |
|---|---|---|---|---|---|
| 0.17M | T64, C64, L2, H4, F256, V512 | 0.06 | 16,113 | 176 MB | 1.4B |
| 1.33M | T128, C128, L4, H4, F512, V2048 | 0.64 | 3,202 | 297 MB | 277M |
| 6.90M | T256, C256, L6, H8, F1024, V4096 | 6.28 | 652 | 1.4 GB | 56M |
| 20.59M | T256, C384, L8, H8, F1536, V8192 | 15.27 | 268 | 3.0 GB | 23M |

The 33.8M configuration (T256, C512, L8) was not re-run. The memory check in
`train` estimated 6.2 GB for it and refused to start, because only 6.1 GB (three
quarters of the available RAM) was allowed at that moment.

**RAM is dominated by activations**, not by the 16 bytes per parameter of
weights and optimizer state. RAM is rarely the limit; compute is.

| Goal | Reachable size | Basis |
|---|---|---|
| Heavily over-trained, minutes to hours | 0.1M to 2M | The 1.33M model sees 277M tokens a day, about 207 tokens per parameter |
| Compute-optimal (20 tokens/param) in 24 h | about 4M | Interpolated between the 1.33M and 6.9M runs |
| Compute-optimal in a week | about 12M | Interpolated between the 6.9M and 20.6M runs |
| Compute-optimal in a month | about 27M | Extrapolated; the largest run measured is 20.6M |

The 1.33M model reaches 20 tokens per parameter in about 2.3 h, the 6.9M model
in about 2.5 days, and the 20.6M model in about 17.8 days. Tokens per day fall
roughly in proportion to the parameter count while the tokens needed grow in
proportion to it, so the time to a compute-optimal model grows a little less
than with the square of the size.

**Starting points by size**

| Target | `--context` | `--embed` | `--heads` | `--blocks` | `--hidden` | `--vocab` | `--lr` |
|---|---|---|---|---|---|---|---|
| ~0.2M (minutes) | 64 | 64 | 4 | 2 | 256 | 512 | 1e-2 |
| ~1.5M (hours) | 128 | 128 | 4 | 4 | 512 | 2048 | 3e-3 |
| ~7M (a day or two) | 256 | 256 | 8 | 6 | 1024 | 4096 | 1e-3 |

`--preset tiny`, `small` and `medium` set exactly these three rows (for example
`--preset small --embed 96 --heads 4` keeps the rest of `small`).

All rows used `--lr 3e-3` and `--seed 1`; the learning rate does not change the speed.
Throughput is
measured; the presets are reasonable defaults, not tuned optima. A GPU is never
used, so a small discrete GPU (for example, a 2 GB MX330) adds nothing.

For estimates across other RAM sizes and processors (Intel i3/i5/i7, Ryzen, Snapdragon), see the [capability report](docs/FERRUM-CAPABILITIES.md); only this machine was measured.

### 6.8 Multi-threading and determinism

There are two independent knobs:

- **`--threads N`** splits each minibatch across worker threads (data-parallel
  training). Gradients are reduced in a fixed order, so a given thread count is
  reproducible, and `--threads 1` is bit-identical to the serial trainer.
  Changing the shard count can change the low bits of the weights, because
  floating-point addition is not associative.
- **`FERRUM_NUM_THREADS=N`** (a positive integer; anything else prints one
  `warning: FERRUM_NUM_THREADS=... is not a positive integer` line on stderr and
  falls back to the core count) sizes the matmul worker pool used by training,
  generation, and evaluation. The pool splits work by rows or columns without
  changing any per-element arithmetic, so it never changes a result. It does
  set the default shard count of the data-parallel trainer, though: with
  `--threads 0` (auto), the number of shards is `FERRUM_NUM_THREADS` or the
  core count. A different shard count trains different weights (the
  reference model reaches a different perplexity at 1 and at 8 shards), so
  pass `--threads N` explicitly to reproduce a run on another machine. The
  DVC pipeline does this for you: `train.threads` in `params.yaml` is passed
  to `train`. Only
  training is affected; `generate` and `eval` give identical output at any
  `FERRUM_NUM_THREADS`.

### 6.9 Library equivalents

Every CLI flag maps onto a field of `TransformerConfig`:

```rust
pub struct TransformerConfig {
    pub context_len: usize,    // 16
    pub embed_dim: usize,      // 32
    pub num_heads: usize,      // 4
    pub num_blocks: usize,     // 2
    pub hidden_dim: usize,     // 64
    pub epochs: usize,         // 100
    pub lr: f32,               // 0.01
    pub batch_size: usize,     // 16
    pub vocab_size: usize,     // 512   (0 = char-level, >= 256 = BPE)
    pub weight_decay: f32,     // 0.0
    pub dropout: f32,          // 0.0
    pub window_stride: usize,  // 0     (= context_len)
    pub max_tokens: u64,       // 0     (train for `epochs`)
    pub qat: bool,             // true
    pub grad_clip: f32,        // 0.0   (off)
    pub cosine_lr: bool,       // false
    pub warmup_steps: u64,     // 0
    pub weight_tying: bool,    // false
    pub tokenizer_path: String,   // ""  (train in memory)
    pub checkpoint_path: String,  // ""  (no checkpoints)
    pub checkpoint_every: u64,    // 0   (only at the end)
    pub resume: bool,             // false
    pub log_every_steps: u64,     // 0     (progress line every N steps; CLI -v = 10)
}
```

```rust
use ferrum_core::{GenerativeSLM, Rng, TransformerConfig, ValidationConfig};

let cfg = TransformerConfig { max_tokens: 2_000_000, cosine_lr: true, ..TransformerConfig::default() };
let mut rng = Rng::new(7);

// Plain (threads: 0 = auto, 1 = serial):
let slm = GenerativeSLM::train_transformer_config_threaded(&corpus, &cfg, 0, &mut rng, |ep, loss| {})?;

// With validation + early stopping (returns the best-by-validation model):
let val = ValidationConfig { val_fraction: 0.05, patience: 3 };
let slm = GenerativeSLM::train_transformer_config_validated(&corpus, &cfg, 0, &val, &mut rng, |p| {
    println!("epoch {} train {:.3} val ppl {:.2}{}", p.epoch, p.train_loss, p.val.perplexity,
             if p.is_best { " *" } else { "" });
})?;

// Train once, then load from disk on later runs:
let (slm, was_loaded) = GenerativeSLM::load_or_train("model.gguf", &corpus, &cfg, &mut rng, |_, _| {})?;
```

The older positional functions `GenerativeSLM::train_transformer(corpus,
context, embed, heads, blocks, hidden, epochs, lr, batch, vocab, rng)` and the
`*_with_callback` / `*_threaded_with_callback` variants still work. They keep
**stride 1** so existing code reproduces exactly.

For full control, drive `TransformerNet` directly ([§12.3](#123-training-primitives)).

### 6.10 A worked walkthrough

This uses a few sentences as the corpus, which is enough to see the pipeline
end to end. Real models want megabytes ([Samples §1](SAMPLES.md#1-quick-start-a-500k-slm-on-tinystories)
trains a real one). Every output below is from a real run
([Samples](SAMPLES.md) lists the machine).

```bash
cargo build -p slm_cli --release
export PATH="$PWD/target/release:$PATH"

cat > corpus.txt <<'EOF'
the quick brown fox jumps over the lazy dog. the town wakes slowly each morning, and the baker opens his shop while the streets are still quiet. children walk to school past the old stone bridge, and the river runs down to the sea carrying leaves and small boats. by noon the market is full of voices, and the fox watches from the hill. in the evening the lamps are lit one by one, the shops close, and the streets grow quiet again. the quick brown fox goes home to sleep, and the town sleeps too.
EOF
cat > heldout.txt <<'EOF'
the lazy dog wakes slowly each morning, and the baker walks to the old stone bridge while the streets are quiet. children carry small boats to the river, and by noon the market is full of leaves and voices. in the evening the lamps are lit and the town sleeps.
EOF

train_transformer train corpus.txt model.gguf --epochs 60 --context 12 --embed 32 --heads 4 \
    --blocks 2 --hidden 64 --vocab 300 --seed 7 --stride 1
```

```text
╔══════════════════════════════════════════════════════════╗
  ferrum transformer SLM trainer (int8 QAT)
  Corpus  : corpus.txt  (498 chars)
  Context : 12   Embed: 32   Hidden: 64
  Heads   : 4   Blocks: 2
  Tokenizer: byte-level BPE (vocab 300)
  Epochs  : 60   LR: 0.01   Batch: 16   Seed: 7
  Threads : 8 (data-parallel minibatch training)
╚══════════════════════════════════════════════════════════╝

  epoch     1/60   loss = 4.383340
  epoch     3/60   loss = 2.058480
  epoch     6/60   loss = 0.695912
  epoch     9/60   loss = 0.403406
  epoch    12/60   loss = 0.309260
  epoch    15/60   loss = 0.273127
  epoch    18/60   loss = 0.276861
  epoch    21/60   loss = 0.259686
  epoch    24/60   loss = 0.231830
  epoch    27/60   loss = 0.226736
  epoch    30/60   loss = 0.223918
  epoch    33/60   loss = 0.223233
  epoch    36/60   loss = 0.240042
  epoch    39/60   loss = 0.239465
  epoch    42/60   loss = 0.218993
  epoch    45/60   loss = 0.216633
  epoch    48/60   loss = 0.202404
  epoch    51/60   loss = 0.195243
  epoch    54/60   loss = 0.199890
  epoch    57/60   loss = 0.187257
  epoch    60/60   loss = 0.188075

Trained in 5.80s.
  vocab = 300 BPE tokens   context = 12   output_dim = 300
Saved 50264 bytes → model.gguf (int8 GGUF)
Reload check: OK (6 layers).
exit=0
```

(`--stride 1` is used here only because the corpus is a few hundred
characters. On real data, leave the default.)

```bash
train_transformer info model.gguf
```

```text
Model     : model.gguf  (50264 bytes)
Format    : GGUF v3 (gpt2, int8)
Params    : 36736
Name      : GenerativeSLM Transformer
Task      : TransformerSLM
Input dim : 12
Output dim: 300
Tokenizer : byte-level BPE (300 tokens, 43 merges)
Layers    : 6
```

```bash
train_transformer generate model.gguf "the quick brown" --chars 60 --temp 0.2 --gen-seed 1
train_transformer eval model.gguf heldout.txt
train_transformer eval model.gguf corpus.txt
```

```text
the quick brown fox jumps over the lazy dog. the town wakes slowly each mor

Model        : model.gguf
Held-out text: heldout.txt  (261 chars)
Predictions  : 151
Cross-entropy: 2.3796 nats/token
Bits/token   : 3.4331
Perplexity   : 10.8007
Bits/byte    : 1.9862
Seconds      : 0.00

Model        : model.gguf
Held-out text: corpus.txt  (498 chars)
Predictions  : 274
Cross-entropy: 0.0416 nats/token
Bits/token   : 0.0600
Perplexity   : 1.0425
Bits/byte    : 0.0330
Seconds      : 0.02
```

A model that learned nothing scores a perplexity equal to its vocabulary size
(300 here), so a held-out 10.8 means it learned real structure. The gap between
1.04 on seen text and 10.8 on unseen text is the textbook sign of memorization
on a tiny corpus. More data, regularization, and a right-sized model close it.
Iterate in this order: **more and better data → right-size the model →
regularize → tune `--vocab` → tune `--lr` and the budget**. Re-run `eval` after
each change.

---

### 6.11 Corpora larger than RAM: `tokenize` and token files

`train corpus.txt` reads the whole text, tokenizes it, and keeps every id in
memory (4 bytes each, plus the text during tokenization). When the corpus is
bigger than that, tokenize it once into a **token file** and train from the file.
The trainer then cuts each window with one seek and one read, so the token
memory is one minibatch (`batch × context` ids), whatever the corpus size.

```bash
# 1. A tokenizer. `train` creates one if the file is missing (train it on a sample
#    of the corpus if the whole text does not fit), and reuses it afterwards.
train_transformer train sample.txt scratch.gguf --vocab 1024 --epochs 1 --tokenizer tok.gguf
# 2. Tokenize the full corpus, streaming; a directory is read file by file.
train_transformer tokenize data/prepared/train.txt --tokenizer tok.gguf --out train.tok.gguf
# 3. Train from the token file with the same flags as always.
train_transformer train train.tok.gguf model.gguf --tokenizer tok.gguf --tokens 5e7 --cosine --val 0.01
```

**What you get.** The model is bit-identical to the one `train data/prepared/train.txt`
gives with the same flags, seed and `--threads` (same window order, same RNG draws,
serial and threaded, with checkpoint resume and a token budget; tests compare the
model bytes, per-epoch losses and final checkpoint, and
[Samples §4](SAMPLES.md#4-training-controls) shows the sha256 of both). Nothing
else about training changes: the DVC outputs do not move.

**The file.** A token file is GGUF v3 (`general.architecture = ferrum-tokens`),
like every file Ferrum writes. Metadata: `ferrum.tokens.version`, `vocab_size`,
`token_count`, `document_count`, `eos_id` and `tokenizer_sha256`; one tensor,
`tokens`, of I16 ids when the vocabulary is at most 32,768 and I32 otherwise. Disk
size is therefore **2 bytes per token** for a typical vocabulary (4 above 32,768),
plus about 1 KB of header. `train_transformer info tokens.gguf` prints the summary.
Documents are separated by the EOS id exactly as `train` does it
(`ByteBpeTokenizer::encode_docs`); a directory is its files in path order with an EOS
between files. `train` refuses a token file whose recorded tokenizer sha256 or
vocabulary differs from `--tokenizer`, before any training time is spent, and a
truncated file fails when it is opened.

**Ceilings.**

- `tokenize` holds one document (plus a 1 MiB read chunk) at a time: a corpus
  with no `<|endoftext|>` separators is one document and must fit in RAM.
  `--doc-sep` changes the separator.
- The tokenizer itself is trained from text in memory, so train it on a
  representative sample (step 1); `tokenize` and `train` only reuse it.
- The shuffled window order is held as one `usize` per window: `tokens / stride`
  entries, which is small at the default stride (the context length) and 8 bytes
  per token at `--stride 1`.
- `--val F` takes the last fraction `F` of the **tokens** and reads that tail into
  memory (8 bytes per token), so use a small `F` (or `tokenize` the validation text
  to its own file and evaluate with `eval`). The in-memory path splits the text by
  characters and refits the tokenizer on the head, which a fixed token file cannot
  do, so the two `--val` splits differ.
- Ids are range-checked as they are read, not at open. Counts are `u64`, the
  vocabulary `u32`.
- Windows are read straight from the file, so a corpus much larger than RAM trains
  at the speed of the page cache and disk. On a corpus that fits (20 MB) no cost
  from streaming was measurable, and peak memory fell by the size of the text and
  the ids ([Samples §4](SAMPLES.md#4-training-controls)); a corpus much larger than
  RAM was not run on this machine.

Library: `ferrum_core::write_token_file`, `TokenFile`,
`GenerativeSLM::train_transformer_tokens` and `train_transformer_tokens_validated`
([§12.7](#127-the-ferrum-gguf-format)), and `slm_cli::tokenize` / `slm_cli::token_corpus`
(the command's code, which the GUI's Tokenize corpus block calls, [§10.3](#103-the-tabs)).

## 7. Generating text

```text
train_transformer generate <model.gguf> <seed text> [--chars N] [--max-tokens N] [--temp F] [--gen-seed N]
                           [--top-k N] [--top-p F] [--repetition-penalty F] [--stop S]... [--stream]
```

`run` takes the same flags after its training flags. [Samples §6](SAMPLES.md#6-generation)
runs each of them.

| Flag | Default | Meaning |
|---|---|---|
| `--chars N` | 200 | Characters to generate (characters even for BPE models) |
| `--max-tokens N` | off | Token budget instead of a character count. With `--max-tokens` or `--stop` set, `--chars` is ignored, and a `--stop` run without `--max-tokens` uses the `--chars` value as its token budget. |
| `--temp F` | 0.8 | Sampling temperature. **`0` is exact argmax (greedy).** 0.1–0.3 for faithful, 0.7+ for varied. |
| `--gen-seed N` | time-based | Fix it for reproducible output |
| `--top-k N` | 0 (off) | Sample only from the `N` most likely tokens |
| `--top-p F` | 1.0 (off) | Nucleus sampling, in `(0, 1]` (the same range in `run-gguf`, `ferrum-serve`, the GUI and the wasm `Slm`) |
| `--repetition-penalty F` | 1.0 (off) | Penalize tokens already generated; must be positive |
| `--stop S` | none | Stop when `S` appears. Repeatable. The output ends before the first match. |
| `--stream` | off | Print the completion live, also with `--max-tokens` or `--stop`. With stop strings only the tail that could still become a stop string is held back, so stop text is never printed, and the output equals the non-streamed run. |

- The output is the **seed followed by** the continuation.
- Temperature `0` is exact argmax and picks the first maximum on an exact tie
  (the llama.cpp rule). The old behaviour clamped `0` to `0.01`; that clamp is
  gone.
- If the tokenizer has an end-of-text token (every newly trained model does),
  generation stops when the model emits it. The CLI does not print the stop
  reason.
- BPE models encode the seed and sample subword tokens. Character-level models
  need every seed character to be in the vocabulary.
- Streaming is UTF-8-safe: a partial multi-byte character is held back until
  it completes, so a `U+FFFD` placeholder is never shown.
- With the same `--gen-seed`, the output is identical at any `FERRUM_NUM_THREADS`.

### 7.1 Generation cost

A per-block **KV cache** means each new token attends to the cached keys and
values instead of recomputing the window. Learned absolute positions forbid
sliding the cache one token at a time. When the cache is full, Ferrum
**re-primes** from the last `context_len / 2` tokens. That is one re-prime per
`context_len / 2` generated tokens. The cost per generated token is therefore
bounded, and generating many times the window length takes linear time. Output
text is decoded incrementally, not re-decoded in full on every step.

The library adds `generate_tokens`, which takes a token budget and a list of
stop strings and returns the continuation only:

```rust
use ferrum_core::{Rng, SamplingParams};

let p = SamplingParams { temperature: 0.7, top_k: 40, top_p: 0.9, repetition_penalty: 1.1, ..SamplingParams::default() };
let g = slm.generate_tokens("Once upon a time", 100, &["\n\n".to_string()], &p, &mut Rng::new(1))?;
println!("{} ({} tokens, {:?})", g.text, g.n_tokens, g.stop_reason);
```

`stop_reason` is `MaxTokens`, `Stop`, or `Eos`. `generate_tokens_with(…, &mut |frag| print!("{frag}"))` is the same call with a callback: the fragments concatenate to exactly `g.text`, and only a possible stop-string prefix is held back. The older `generate`,
`generate_with`, `generate_until`, and `generate_stream` are unchanged:

```rust
let p = SamplingParams { temperature: 0.7, top_k: 40, top_p: 0.9, repetition_penalty: 1.1, ..SamplingParams::default() };
let text  = slm.generate_with("Once upon a time", 200, &p, &mut Rng::new(1))?;
let reply = slm.generate_continuation("Q: hi\nA:", 80, 0.5, &mut Rng::new(1))?; // without the seed
let line  = slm.generate_until("Q: hi\nA:", 200, "\n", &p, &mut Rng::new(1))?;  // stop at newline
let full  = slm.generate_stream("the", 100, 0.7, &mut Rng::new(1), |frag| print!("{frag}"))?;
```

`format!("{seed}{continuation}") == generate(seed, …)`, and the concatenated
stream equals the continuation.

**Cancel.** `SamplingParams.cancel` is an optional `Arc<AtomicBool>`. Set it
from any thread (or from the text callback) and every decode loop
(`generate*`, `generate_tokens[_with]`, `stream_next`, and
`LlamaModel::generate[_cancellable]`) stops before its next token and returns
`Ok` with the text it has already streamed (`LlamaModel` has no text: it returns
the token ids generated so far); a half-finished UTF-8 character or a
held-back stop-string prefix is dropped. `Generation.cancelled` says so, and
`stream_next` returns `None`. A cancelled run draws no further random numbers,
and with the flag unset (or `None`, the default) output is bit-identical to a
run without it. It is a plain flag, not a clock, so it also works in the wasm
build (tutorial: [docs/RESUME-CANCEL-AND-PREPARE.md](docs/RESUME-CANCEL-AND-PREPARE.md)):

```rust
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};

let stop = Arc::new(AtomicBool::new(false));
let p = SamplingParams { cancel: Some(stop.clone()), ..SamplingParams::default() };
let g = slm.generate_tokens_with("Once", 500, &[], &p, &mut Rng::new(1), &mut |frag| {
    print!("{frag}");
    if frag.contains('.') { stop.store(true, Ordering::Relaxed); } // or from a Cancel button
})?;
println!("\ncancelled: {}", g.cancelled);
```

---

## 8. Evaluating a model

### 8.1 Held-out perplexity: the honesty check

Training loss shows the model is *fitting*. Perplexity on unseen text shows
whether it *generalizes*.

```bash
train_transformer eval model.gguf heldout.txt --json metrics/heldout.json
```

```text
train_transformer eval <model.gguf> <text.txt> [--json <path>]
```

`--json` writes `{"perplexity", "cross_entropy_nats", "bits_per_token", "bits_per_byte", "tokens", "bytes", "seconds"}`.
DVC tracks this file as a metric.

```rust
let e = slm.evaluate(&std::fs::read_to_string("heldout.txt")?)?;
println!("ppl {:.3}  bits/token {:.3}  CE {:.3} nats  ({} predictions)",
         e.perplexity, e.bits_per_token, e.cross_entropy, e.num_predictions);
```

- **Every token is scored.** The first token is conditioned on a start
  position (BOS, which is the EOS id), so `num_predictions` equals the token
  count. Earlier versions skipped the first window, so perplexities from before
  this change are not comparable ([Status §7](STATUS.md#7-backward-compatibility)).
- Texts longer than the context window use sliding windows with stride
  `context_len / 2`. Each token is scored exactly once, with at least
  `context_len / 2` tokens of history (except in the first window).
- Lower is better, and **1.0 is perfect**. A model that learned nothing scores
  about the vocabulary size.
- Each token's probability is floored at 1e-12, which is a per-token floor of
  −27.63 nats.
- A large train-versus-held-out gap means **memorization**, which points to a
  data problem rather than a model that is too small.
- Evaluation uses the shipped weights and the same forward path as generation.
- For a character-level model, an unknown character is an error in the scoring
  API, and `evaluate()` reports how many it met.
- To compare models with **different tokenizers**, compare **bits per byte**
  (`bits_per_byte` in the JSON). Per-token numbers are not comparable across
  vocabularies.

**Speed.** Evaluation runs one padded forward pass per window instead of one
pass per token. On the 507,552-parameter reference model it scores a 30 KB
held-out file in about 1.5 s; the 1.1 MB test split of the default corpus takes
about a minute ([Samples §5](SAMPLES.md#5-evaluation) and
[§9](SAMPLES.md#9-benchmarking)).

### 8.2 Other checks

| Axis | How |
|---|---|
| **Seed fidelity** | `generate(seed, …)` always starts with `seed`. If not, the file is corrupt. |
| **Tokenizer compression** | `text.len() / tok.encode(text).len()` bytes per token; higher packs more text per step |
| **Size** | `to_bytes()` (f32) vs `to_bytes_quantized()` (int8, ≈4×) vs `to_bytes_quantized_int4()` (≈8×). Matrices whose row length is not a multiple of 32 stay f32, so ratios are slightly below 4×/8×. |
| **Quantization fidelity** | An int8 file reloads bit-identically to the QAT model that trained it, so `evaluate()` gives the same numbers before and after saving. int4's grid is coarser ([Samples §5](SAMPLES.md#5-evaluation)). |
| **Speed** | `time train_transformer generate …`; compare `FERRUM_NUM_THREADS=1` vs auto. Outputs are identical, only wall-clock changes. |
| **Reproducibility** | Same seed, same output; reloaded model matches in-memory model; same corpus and vocab give the same BPE merges. |
| **Standard benchmarks** | LightEval through `ferrum-serve` ([§9.8](#98-evaluating-with-lighteval)) |

### 8.3 The scoring API

```rust
let s = slm.score("The cat sat on the", " mat")?;   // log p(continuation | context)
let r = slm.score_rolling(&text)?;                   // every token, the first conditioned on BOS
// Score { logprob: f64, n_tokens: usize, greedy: bool }
```

`score` follows the lm-eval-harness convention. Trailing whitespace in the
context moves to the front of the continuation. The continuation tokens are the
suffix of the joint encoding after the context's length. An empty continuation
scores `0.0` over `0` tokens. `greedy` is true when every scored token was the
argmax. The server and LightEval use this API.

---

## 9. GGUF: Ferrum models, other runtimes, serving, and external models

GGUF is the one file format Ferrum uses. Everything it writes is GGUF v3: the
models you train, training checkpoints, and tokenizer files. §9.1 to §9.4 cover
the **imported** Llama/Qwen checkpoints: Ferrum runs them, fine-tunes them, and
writes them back out. §9.5 to §9.9 cover your own models: running them in other
tools, serving them, evaluating them, and the DVC pipeline. The file layout is in
[§12.7](#127-the-ferrum-gguf-format).

**Formats read:** `F32, F16, Q8_0, Q8_1, Q4_0, Q4_1, Q5_0, Q5_1` and the k-quants
`Q2_K, Q3_K, Q4_K, Q5_K, Q6_K`. The `IQ*` families are rejected with a clear
message. **Architectures:** `llama`, `qwen2`.

**RoPE scaling.** RoPE pairs follow the architecture (`Norm` for llama, `Neox`
for qwen2, as in llama.cpp). Two kinds of scaling are applied, the way
llama.cpp's `ggml_rope_ext` does, in `run-gguf`, `eval-gguf`, `ferrum-serve` and
fine-tuning alike: the per-frequency factors of a `rope_freqs.weight` tensor
(Llama 3.1/3.2 files ship one; each frequency is divided by its factor), and
`linear` scaling (`{arch}.rope.scaling.factor`, or the legacy
`{arch}.rope.scale_linear`; positions are divided by the factor, and a factor
without a `rope.scaling.type` is linear, as in llama.cpp). `export-gguf` writes
both back. Refused at load, with an error naming the cause: `yarn`,
`longrope` and any other `rope.scaling.type`, a `rope.scaling.attn_factor`
other than 1, type `none` with a factor, and a `rope_freqs.weight` whose length
is not `rope.dimension_count / 2`. They are refused rather than run unscaled,
which would give wrong output silently.

### 9.1 Running (`run-gguf`)

```text
train_transformer run-gguf <model.gguf> [prompt] [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--quant int4\|int8\|f32` | int4 | In-memory precision: int4 = least RAM, int8 = fastest decode, f32 = no second quantization |
| `--max N` | 64 | Maximum new tokens (this is the token limit; there is no separate `--max-tokens`) |
| `--temp F` | 0.8 | Temperature |
| `--top-k N` / `--top-p F` / `--rep F` | 0 / 1.0 / 1.0 | Sampling knobs (defaults = off) |
| `--gen-seed N` | — | Generation seed |
| `--stop STR` | — | Stop string, repeatable. Generation ends at the earliest occurrence in the generated text and the stop string is not printed; a stop that spans two tokens matches. Taken literally (no escapes, like `generate --stop`), so use your shell's quoting for a newline. Needs a tokenizer in the file. The end-of-text token and a chat template's end marker still stop the run |
| `--raw` | — | Disable automatic chat-template formatting |
| `--ids "1 2 3"` | — | Raw prompt token IDs (only if the file has no tokenizer) |
| `--resume ckpt.flck` | — | Overlay fine-tuned weights (forces f32) |
| `--force` | — | Load even if the memory estimate exceeds available RAM |

- **Output streams.** Only the generated text (prompt included) goes to stdout, so
  `run-gguf ... > out.txt` is clean. The progress lines (`Opening`, memory estimate,
  `Loading weights`), the `[N tokens in ...]` speed line and a stop reason such as
  `stopped: context full at 63 tokens` (the run hit the model's context window
  before `--max`) go to stderr. A non-numeric `--ids` token is an error naming it.
- **Stop strings.** `ferrum_core::llm_stop::StopMatcher` is the one implementation behind
  `run-gguf --stop`, the GUI GGUF tab and the server's `stop` on an imported model, with
  the same rules as for Ferrum models (earliest match wins, stop text excluded). Run on
  2026-11-03 with SmolLM2-135M Q8_0, `--raw --temp 0 --max 24 --quant int8`:

  ```text
  $ train_transformer run-gguf smollm2-135m-q8_0.gguf "The capital of France is" --raw --temp 0 --max 24 --quant int8 --stop .
  The capital of France is Paris
  $ ... --stop , --stop and
  The capital of France is Paris. Paris is the largest city in France
  ```

  Without `--stop` the same command prints `The capital of France is Paris. Paris is the
  largest city in France and is known for its historical landmarks, culture, and fashion.`
  (24 tokens). With no `--stop` the text is identical to before the flag existed.
- **Chat templates.** For instruct models, Ferrum detects the template from
  `tokenizer.chat_template` (ChatML, Llama-3, Llama-2 `[INST]`, Zephyr) or
  falls back by architecture. It wraps your prompt and stops at the
  template's end-of-turn token. It handles single turns only. Use `--raw` for
  base models.
- **Memory guard.** Before loading, Ferrum estimates the resident footprint
  and refuses with a warning if it will not fit (override with `--force`).
- **Expectations.** Decode is memory-bandwidth-bound: each token streams every
  weight once. A ~1B model decodes at about **6.7 tokens/s at int4** after about
  **25 s of prefill** for a 512-token prompt (estimates from the benchmark in §13). That is a patient demo, not a
  chatbot ([§13.4](#134-quantized-decode-and-the-gguf-runner)).
- **Fidelity.** Import dequantizes and re-quantizes onto Ferrum's per-row
  grid. That is lossy and **not bit-exact to llama.cpp**. `--quant f32` avoids
  the second quantization.

### 9.2 Fine-tuning (`finetune-gguf`)

```text
train_transformer finetune-gguf <model.gguf> <corpus.txt> <out.flck> [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--epochs N` | 3 | Passes over the corpus |
| `--lr F` | 1e-4 | AdamW learning rate |
| `--batch N` | 8 | Sequences per step |
| `--seq N` | 64 | Window length (capped at the model's context) |
| `--warmup N` | 0 | Warmup steps (cosine schedule) |
| `--clip F` | 1.0 | Gradient clipping |
| `--weight_decay F`, `--dropout F` | 0 | Regularization |
| `--qat` | off | int8 quantization-aware fine-tuning |
| `--threads N`, `--seed N` | auto, — | Parallelism and determinism |
| `--resume ckpt.flck` | — | Continue a previous fine-tune |
| `--max-seconds F` | — | Stop after the step that crosses `F` seconds, or when `<out.flck>.stop` exists; the `.flck` is written, so `--resume` continues ([§6.6](#66-validation-checkpoints-and-resuming)) |
| `--sample` | — | Print a sample afterwards |
| `--temp F`, `--max N` | 0.8, 48 | Temperature and token count of the `--sample` text (ignored without `--sample`; `--temp` is checked before training starts) |
| `--force` | off | Skip the training-memory guard (it refuses when the estimated training RAM exceeds 90 % of the available memory) |

The model loads at f32, because training needs full-precision masters.
Full-parameter AdamW needs about **16 bytes per parameter** for the training
state, but two things add to that. Each worker thread holds a full gradient
copy, so the tool caps `--threads` to keep training under half of the free
RAM. The checkpoint save serializes weights and both moments twice, so the
peak is about **12 bytes per f32 weight byte**: SmolLM2-135M measured 6.4 GB
(3 threads) and 9.6 GB with 8 uncapped threads. Qwen2.5-0.5B (about 8 GB of
training state) and 1.5B and above do not fit. Speed is about 6 tokens/s on
135M with 3 threads, so use a small corpus. The output `.flck` checkpoint is
applied with `run-gguf --resume` or exported with `export-gguf --resume`.
Only parameters the source file has are trained: a bias the GGUF lacks (every
bias on a Llama model; all but q/k/v on Qwen2) stays absent, so the exported file
is exactly the fine-tuned model. A model with tied embeddings (no `output.weight`,
like SmolLM2) keeps its LM head tied to the embedding while training and stays
tied on export. A `.flck` from before these rules is refused; re-run the fine-tune.

**Resume.** `--resume part.flck` continues a fine-tune with the same flags; `--epochs` counts
the epochs still to run, and an epoch the checkpoint stopped inside counts as one of them
(stopped inside epoch 1 of 3: resume with `--epochs 3`; stopped after epoch 1: `--epochs 2`).
A `.flck` records the corpus (`ferrum.ckpt.corpus_id`, `sha256:<hex>` of the corpus file),
the batch and window (`ferrum.ckpt.batch_size`, `ferrum.ckpt.window_stride`, always 1 here,
and `ferrum.ckpt.window_len`, the effective `--seq`), the learning-rate settings
(`ferrum.ckpt.lr_settings`: lr, warmup, clip, weight decay, dropout) and where the current
epoch began (`ferrum.ckpt.epoch_rng`). A resume on a corpus file with another hash is refused
with an error naming both ids (exit 1; in the GUI a Fine-tune error), as is one with another
`--batch` (`--batch is B but the checkpoint was trained with batch A ...`) or `--seq`
(`--seq is ...`); nothing is written. A changed `--lr`, `--warmup`, `--clip`,
`--weight_decay` or `--dropout` only prints `note: training settings changed since the
checkpoint was written (lr 0.01 -> 0.005); ...`. A run stopped inside an epoch replays the
rest of that epoch's windows in their original order and ends bit-identical to an
uninterrupted run (same flags and the same effective thread count; tested serial and with
two threads, with dropout and warmup on). The thread count matters because each step's
batch is split across the threads; the memory cap above can lower `--threads`, and the
banner line says so. A `.flck` written before these keys existed still resumes as before
(a checkpoint from inside an epoch starts a fresh epoch, so the result differs slightly)
and prints `note: the checkpoint predates its recorded corpus, epoch and training settings;
...`. Walk-through: [docs/RESUME-CANCEL-AND-PREPARE.md](docs/RESUME-CANCEL-AND-PREPARE.md) §5.

### 9.3 Exporting (`export-gguf`)

```bash
train_transformer export-gguf in.gguf out.gguf --quant q8_0                       # re-quantize
train_transformer export-gguf base.gguf tuned.gguf --resume tuned.flck --quant q6_k  # ship a fine-tune
```

- Output types are `f32 | f16 | q8_0 | q8_1 | q4_0 | q4_1 | q4_k | q5_k | q6_k`
  (default `q8_0`). Q2_K and Q3_K are read-only.
- The source's hyperparameters and tokenizer carry over verbatim, so the file
  is an ordinary llama/qwen2 GGUF that llama.cpp, Ollama, and LM Studio can
  load. `export-ollama` and `export-lmstudio` refuse it (they accept only
  Ferrum's own `gpt2` models); for Ollama write the Modelfile by hand, as in
  §9.5. The export itself was checked by reloading it with `run-gguf`; the
  hand-written Modelfile route was not run against a real Ollama here.
- Norms and biases stay f32. A matrix whose rows are not block-aligned for
  the chosen quant (32 for legacy formats, 256 for k-quants) falls back to
  f16. The per-type summary printed after export shows what was emitted.
- Writes are atomic. Re-quantizing an already-quantized source is lossy. The
  lossless paths are `f16`/`f32`, or exporting fine-tuned f32 masters.
- The export loads the source at f32; when the estimated peak (f32 model plus
  output buffer) exceeds 90 % of the available memory it refuses, and `--force` skips
  that guard.

**Scoring an imported model (`eval-gguf`).** Perplexity of a Llama/Qwen GGUF on a text file,
printed like `eval` (§8) with the same fields and `--json`:

```bash
train_transformer eval-gguf model.gguf heldout.txt [--ctx N] [--quant f32|int8|int4] [--resume tuned.flck] [--json out.json]
```

- The text is tokenized with the file's tokenizer, with BOS in front when the tokenizer adds
  one, and scored in windows of `--ctx` tokens (default `min(512, model context)`; it may not
  exceed the model's context length). The first window starts at token 0. Each later window
  starts half a window before its first unscored token, so every token is scored once with at
  least half a window of history, the same rule as `eval` on a Ferrum model. A text that fits
  one window is one forward pass. Without a BOS token the first token has nothing to condition
  on and is not scored, so `Predictions` is one less.
- `--quant` defaults to `f32`, the faithful number; `int8` and `int4` quantize in memory and
  score the lossy copy. `--resume tuned.flck` scores the fine-tuned weights (always f32), so
  `eval-gguf` on the base file and on the base plus checkpoint shows what a
  `finetune-gguf` run changed. `--force` skips the memory guard.
- `Bits/byte` divides by the UTF-8 byte length of the file, so it is comparable across
  tokenizers. The scoring needs the full weights in memory and runs one unbatched forward per
  window, so a large model is slow. It is the library call `LlamaModel::score_rolling`.
- Tested on the synthetic tiny llama only (the score equals a manual log-softmax sum over the
  model's logits, and a fine-tune lowers the loss on its own text). It was not run on a
  real-size checkpoint.

### 9.4 Library API

```rust
use ferrum_core::{Gguf, GgufQuant, GgufTokenizer, LlamaTrainer, QKind, Rng};

let gguf  = Gguf::open("model.gguf")?;           // streamed: tensors read on demand
let tok   = GgufTokenizer::from_gguf(&gguf)?;    // the checkpoint's own tokenizer
let model = gguf.load_llama(QKind::Int4)?;       // or Int8; load_llama_prec(None) = f32
let out   = model.generate(&tok.encode("Hello"), 32, 0.7, &mut Rng::new(1))?;
println!("{}", tok.decode(&out));

let f32m = Gguf::open("model.gguf")?.load_llama_prec(None)?;
let mut trainer = LlamaTrainer::new(f32m)?;      // AdamW, lr 1e-4; errors if any weight is quantized
trainer.set_lr(3e-4);
trainer.set_grad_clip(Some(1.0));
let loss = trainer.train_step(&tok.encode("training text"))?;   // one AdamW step, returns the loss

trainer.model.write_gguf(&gguf, GgufQuant::Q4K, "out.gguf")?;  // export the fine-tuned model
```

### 9.5 Running Ferrum models in llama.cpp, Ollama, and LM Studio

A Ferrum BPE transformer SLM is a `gpt2`-architecture GGUF. Other runtimes load
it without changes. The same f32 file gives the same greedy continuation in
Ferrum and in llama.cpp; the test `llama_cpp_greedy_matches_ferrum_f32` checks
this. Versions the commands were verified with:

| Tool | Version | Verified how |
|---|---|---|
| llama.cpp | b11521 | `llama-completion`, `llama-tokenize` |
| Ollama | v0.40.2 (bundled llama-server) | `ollama create`, `/api/generate` |
| LM Studio | 0.4.18 (llama.cpp-linux-x86_64-avx2 2.23.1) | `lms import`, `lms load`, `/v1/completions` |

A stock GPT-2 124M Q8_0 GGUF gave identical 16-token greedy output in all three
tools, which fixed the method. [Samples §7](SAMPLES.md#7-serving-and-running-your-model-in-llamacpp-ollama-and-lm-studio)
runs every command below on the reference model.

**llama.cpp**

```bash
llama-completion -m models/slm.gguf -p "Once upon a time" -n 16 --temp 0 -no-cnv --no-warmup </dev/null 2>/dev/null
llama-tokenize   -m models/slm.gguf -p "Once upon a time" --ids --log-disable
```

**Ollama**

```bash
OLLAMA_HOST=127.0.0.1:11545 OLLAMA_MODELS=./ollama-models ollama serve &
printf 'FROM "%s"\nTEMPLATE "{{ .Prompt }}"\nPARAMETER num_predict 16\n' "$PWD/models/slm.gguf" > Modelfile
OLLAMA_HOST=127.0.0.1:11545 OLLAMA_MODELS=./ollama-models ollama create ferrum-tiny -f Modelfile
curl -s http://127.0.0.1:11545/api/generate \
  -d '{"model":"ferrum-tiny","prompt":"Once upon a time","raw":true,"stream":false,"options":{"temperature":0,"num_predict":16}}'
```

Use `raw: true`. A Ferrum model has no chat template.

**LM Studio**

```bash
lms import -y -l --user-repo ferrum-test/slm "$PWD/models/slm.gguf"
lms ls --json                       # find the entry whose path matches; its modelKey is KEY
lms load KEY --gpu off --identifier ferrum-tiny -y
lms server start -p 1234
curl -s -H 'Content-Type: application/json' http://127.0.0.1:1234/v1/completions \
  -d '{"model":"ferrum-tiny","prompt":"Once upon a time","max_tokens":17,"temperature":0,"repeat_penalty":1.0}'
```

Two LM Studio details. `max_tokens` N returns N−1 visible tokens, so ask for 17
to see 16. And its default repeat penalty (1.1) changes the output, so set
`repeat_penalty` to 1.0 when you compare with Ferrum.

**What to expect**

- **f32:** greedy output equals Ferrum's.
- **Q8_0:** llama.cpp quantizes activations in its Q8_0 matmuls, which can flip
  near-ties late in a generation. The compatibility test compares Ferrum's
  output with llama.cpp's and asserts equality only over the first 8 tokens.
- **Q4_0:** the test only checks that llama.cpp loads the file and generates.
- **Prompts** are tokenized the same way as in Ferrum, because the file declares
  `tokenizer.ggml.pre = "gpt-2"` and Ferrum uses the same pre-tokenizer.

**Finding the tools.** The export commands (§9.6) look for `ollama` and `lms` in
this order: the `--bin` flag, the environment variable (`FERRUM_OLLAMA`,
`FERRUM_LMS`), `PATH`, then the default install location
(`~/.local/bin/ollama`, `~/.lmstudio/bin/lms`). If none has it, the error lists
all four places. The compatibility tests and `scripts/verify_runtimes.sh` also
find llama.cpp this way, through `FERRUM_LLAMA_BIN` (the directory holding
`llama-completion`), then `PATH`, then `~/.local/opt/llama.cpp-b11521`. They skip
a missing tool, but fail instead when `FERRUM_REQUIRE_RUNTIMES=1` is set.
`FERRUM_VERIFY_RUNTIMES=1` also runs the LM Studio check in `test_runtime_compat`
(it starts LM Studio). No test runs a real Ollama (removed 2026-11-04, Status §7).

**An exported llama/qwen2 GGUF (§9.3).** `export-ollama` and `export-lmstudio`
refuse it, because Ferrum exports only its own `gpt2` models. The Ollama route
is a Modelfile you write by hand: `FROM` the exported file, plus the
`TEMPLATE` and `PARAMETER stop` lines the original model needs (copy them from
the source model's Ollama or Hugging Face card). Ferrum does not generate it.

**What does not run there.** Character-level models (no BPE vocabulary) and
ferrum-ml tabular MLPs are valid GGUF files, but llama.cpp has no architecture
for them. Use `train_transformer` or the Ferrum library for those.

### 9.6 One-command exports

The GUI's Export tab has the same two exports as buttons ([§10.3](#103-the-tabs)): they call
this code and show the Modelfile and the commands.

```text
train_transformer export-ollama   <model.gguf> <name> [--bin P] [--modelfile-only out.Modelfile]
train_transformer export-lmstudio <model.gguf> [--repo ferrum/<stem>] [--bin P]
```

| Command | What it does |
|---|---|
| `export-ollama` | Writes a Modelfile and runs `ollama create <name> -f Modelfile`. `--modelfile-only out.Modelfile` writes the Modelfile and stops. `--bin` names the `ollama` binary. |
| `export-lmstudio` | Runs `lms import -y -l` on the file, then looks the import up with `lms ls --json` and prints its `modelKey`. `-l` links the file instead of copying it. `--repo` sets the `publisher/name` (default `ferrum/<file stem>`). `--bin` names `lms`. |

The Modelfile contains:

```text
FROM "<absolute path to the GGUF>"
TEMPLATE "{{ .Prompt }}"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.8
PARAMETER num_ctx <context_length of the model>
```

Rules for both commands:

- Anything but a Ferrum `gpt2` GGUF is **refused before any tool runs**. A
  generic-layout, character-level, or tabular file cannot run in llama.cpp, and
  the error says to retrain with a BPE vocabulary. An imported `llama` GGUF does
  run there, but Ferrum exports only its own gpt2 models; the error points to the
  hand-written Modelfile (§9.5).
- A missing tool gives an error that lists the four places searched (§9.5).
- The tests are in `slm_cli/tests/runtime_export_cli.rs` and
  `slm_cli/tests/tiny_gguf_e2e.rs`. No test runs a real Ollama (removed 2026-11-04
  by user decision): `export-ollama` is tested for its refusals, its usage errors
  and `--modelfile-only`, and the library's `ollama create` call and its
  `ollama serve` hint run against fake scripts (`slm_cli/src/runtime_export/`).
  `export_lmstudio_then_generate` needs a real LM Studio install (`lms`, its
  daemon, `~/.lmstudio`) and a GPT-2 GGUF outside the repository
  (`FERRUM_TEST_GGUF`); it skips without them.
- If the Ollama server is not running, `ollama create` fails and the error says
  to start it with `ollama serve`. `ollama create` talks to `OLLAMA_HOST`.
- After export you can use `ollama run <name>` or load the model in LM Studio.
- `train` prints a one-line warning when it writes a plain `ferrum`-architecture
  GGUF (`--vocab 0`) that these tools cannot load.

### 9.7 Serving: `ferrum-serve`

(The GUI's Serve tab runs this same server in the app: [§10.3](#103-the-tabs).)

```text
ferrum-serve --model <path.gguf> [--host 127.0.0.1] [--port 8080]
             [--max-batch 64] [--max-chars 65536] [--max-body 8388608] [--max-tokens 4096]
             [--repetition-penalty 1.0] [--quant int4|int8|f32] [--force]
             [--token <t>] [--allow-unauthenticated]
```

The server binds to loopback by default and prints the model and address when
it is ready, then one line saying whether authentication is on. Unknown flags are errors; `ferrum-serve --version` prints the version. It holds one loaded model on **one
dedicated model thread** and handles **one request at a time**, because
`GenerativeSLM` is not `Send` or `Sync`. Each matmul still uses every core.

**Which models.** The kind is read from the file's `general.architecture`:

| Architecture | Served as | `--quant` / `--force` |
|---|---|---|
| `gpt2`, `ferrum` (Ferrum's own models) | `GenerativeSLM`, exactly as before | ignored: the model computes at the precision it was saved with |
| `llama`, `qwen2` (imported, e.g. SmolLM2, Qwen2.5) | `LlamaModel` with the GGUF's own tokenizer | `--quant` picks the in-memory precision (default `int8`; `int4`, `f32`; `q4`/`q8`/`none` also work), `--force` skips the RAM guard |
| anything else | refused at startup, exit 1: `cannot serve <path>: architecture 'phi3' is not supported (Ferrum's own gpt2 / ferrum models, or imported llama / qwen2 GGUFs)` | |

An imported GGUF without tokenizer metadata is refused at startup (`the GGUF has no
tokenizer, and the server reads text`). Before an imported model's weights are read the
server estimates its resident size the way `run-gguf` does and refuses to start when that
exceeds 90 % of the available memory (`estimated resident memory (… GB) exceeds 90% of
available (… GB) — try a smaller --quant, or pass --force to attempt it anyway.`); the
available memory comes from Linux's `/proc/meminfo`, so on other systems the guard is off.
`/v1/info` reports an imported model's parameter count (every tensor in the file), context
length and vocabulary, `quant` as the precision it computes at (`int4`, `int8` or `f32`, the
`--quant` it was loaded with; for a Ferrum model it stays the saved file's quantization), and
`tokenizer` as `bpe` or `spm`. The browser bindings (`slm_wasm`, [§11.3](#113-in-the-browser-webassembly))
load Ferrum's own models only. Walk-through: [docs/SERVING-IMPORTED-MODELS.md](docs/SERVING-IMPORTED-MODELS.md).

**Imported models: tokens and windows.**

- **Scoring** (`/v1/loglikelihood`, `/v1/loglikelihood_rolling`) follows `add_bos_token`
  exactly like generation, `run-gguf` and `eval-gguf`: the BOS token is put in front only
  when the file asks for it (`tokenizer.ggml.add_bos_token`) and defines a BOS id
  (`tokenizer.ggml.bos_token_id`). With a BOS the first real token is scored given BOS.
  Without one, the first token of a rolling text has nothing to condition on and is not
  scored (`n_tokens` is one less), and a loglikelihood request whose context is empty (and
  that has no BOS to put there) is a `422`: `context is empty and the model prepends no BOS
  token`. There is no EOS fallback.
- `/v1/loglikelihood` splits like a Ferrum model: trailing whitespace of the context moves
  onto the continuation, and the context plus continuation is encoded together when that
  extends the context's tokens (else the continuation is encoded on its own).
- Texts longer than the **scoring window** are scored in overlapping windows. The window is
  the model's context length capped at **512 tokens** (the `eval-gguf` default), so a
  window holds at most `512 × vocab` f32 logits (512 × 49,152 ≈ 100 MB for SmolLM2, computed
  from that shape, not measured). The first window starts at token 0, each later one
  `window / 2` tokens before its first unscored token, so every token is scored once with at
  least half a window of the most recent history (the rule of `score_rolling`). A context
  longer than the window therefore needs no cutting: the continuation is always scored given
  the most recent tokens. The log-softmax is exact (no probability floor).
- **Generation** is a raw completion by default (no chat template; `run-gguf --raw`). A
  request with `"chat": true` wraps its prompt in the file's chat template, detected as
  `run-gguf` detects it (`tokenizer.chat_template` fingerprinted as ChatML, Llama 3, Llama 2
  `[INST]` or Zephyr, else the vocabulary of a qwen2/llama file): one user turn, ending where
  the assistant speaks, and the template's end-of-turn token (`<|im_end|>`, `<|eot_id|>`,
  `</s>`) stops like EOS. A file with no recognised template answers `422` (`chat: this model
  has no chat template Ferrum recognises ...`), and so does a Ferrum model (it has none). A
  chat prompt that is too long is cut from the left like a raw one, so the template's opening
  tokens are the first to go. The prompt gets
  BOS only when `add_bos_token` asks for it, generation stops at the
  EOS token (not in the text, not counted) or at the first stop string (cut from the text;
  the token that completed it is counted), and every sampling field means what it means for
  a Ferrum model. A prompt too long for the context window is **cut from the left**, never
  refused (one long prompt does not fail its batch): the BOS (if any) and the most recent
  tokens are kept, leaving room for `max_tokens` (`context - max_tokens` tokens, at least
  one). A `max_tokens` of a whole window or more cannot be honoured, because an imported
  model has no sliding window (a Ferrum model slides): the prompt then keeps the window less
  one token, and generation ends where the window does.

| Route | Request | Response |
|---|---|---|
| `GET /health` | none | `"ok"` |
| `GET /v1/info` | none | `{params, context_len, vocab, quant, tokenizer, model_sha256}` |
| `POST /v1/loglikelihood` | `{"requests":[{"context","continuation"}]}` | `{"results":[{"logprob","n_tokens","greedy"}]}` |
| `POST /v1/loglikelihood_rolling` | `{"texts":[...]}` | `{"results":[{"logprob","n_tokens"}]}` |
| `POST /v1/generate` | `{"requests":[{"prompt","max_tokens","stop","temperature","top_k","top_p","seed","repetition_penalty","chat"}]}` | `{"results":[{"text","n_tokens"}]}` |

`generate` defaults: `temperature` 0 (greedy), `max_tokens` 64 (or the server's
`--max-tokens` if that is smaller), `top_k` 0, `top_p` 1, `seed` 0, `repetition_penalty` the server's `--repetition-penalty` (1, which is off,
unless the flag says otherwise), `chat` false (a raw completion; `true` only on an imported model with a chat template, above). `temperature` must be finite and at least 0, `top_p` in (0, 1], and
`repetition_penalty` finite and greater than 0 (`400` otherwise: `repetition_penalty must be a positive
number, got 0`). A request that omits the field generates exactly what it did before the field existed.
`--repetition-penalty F` sets the value used by requests that omit it and is checked at startup the
same way; the scoring routes have no sampling and ignore it.
POST requests must send `Content-Type: application/json`; without it the server
answers `400`, and `curl -d` does not set it for you.

```bash
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/loglikelihood \
  -d '{"requests":[{"context":"The cat sat on the","continuation":" mat"}]}'
curl -s -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/generate \
  -d '{"requests":[{"prompt":"The cat","max_tokens":20,"repetition_penalty":1.3}]}'
```

**Limits.** They are checked before any compute.

| Limit | Default | Error |
|---|---|---|
| Body size (`--max-body`) | 8 MiB | `413` |
| Batch length (`--max-batch`) | 64 | `400` |
| Characters per text (`--max-chars`) | 65,536 | `400` |
| `max_tokens` per generate request (`--max-tokens`) | 4,096 | `400` |
| Stop strings per generate request | 16 of at most 1,024 bytes | `400` |
| POST requests in flight | 32 | `503`, before the body is read |
| Missing or wrong bearer token (only when a token is set; `GET /health` is exempt) | | `401` |
| Malformed JSON, a missing field, an unknown field (the error names it), or an empty stop string | | `400` |
| Model error (for example an unknown character in a character-level model, or a prompt that fills an imported model's context) | | `422` |

Each of the four limit flags must be at least 1; `0` is refused at startup
(`--max-batch must be at least 1 (got 0)`) instead of rejecting every request.

The queue of jobs for the model thread is unbounded (`ponytail:` in
`slm_server/src/model_thread.rs`); what bounds it in practice is the 32-request
in-flight limit above. That is fine for a loopback server with one serial client
(LightEval); if the server is exposed to many clients, the upgrade is a bounded
channel that answers `503`.

Errors have the form `{"error": "..."}`. An empty `requests` array returns `200`
with `{"results": []}`. A model error, or a panic in the model thread, does not
stop the server. Ctrl-C shuts it down.

**Authentication.** There is no TLS, so a token protects against other users
of a shared network, not against someone who can read the traffic. Give the
server a bearer token with the `FERRUM_TOKEN` environment variable (preferred:
a `--token <t>` value is visible in `ps`; the flag wins if both are set) and
every route except `GET /health` requires `Authorization: Bearer <token>`.
A missing or wrong token gets `401` with `{"error":"missing or invalid bearer
token"}` and a `WWW-Authenticate: Bearer` header, for unknown routes too. The
comparison does not depend on how much of the token matched. An empty token is
refused at startup.

```bash
export FERRUM_TOKEN=$(head -c 24 /dev/urandom | base64)
ferrum-serve --model models/slm.gguf --host 0.0.0.0
curl -s -H "Authorization: Bearer $FERRUM_TOKEN" http://127.0.0.1:8080/v1/info
```

Binding any `--host` other than `127.0.0.1`, `::1` or `localhost` without a
token is refused at startup (exit 1) unless you pass `--allow-unauthenticated`;
the startup line then says `auth OFF (--allow-unauthenticated: ...)`. On
loopback with no token the server stays open, and says `auth OFF (loopback
only)`. The routes are Ferrum's own; there are no OpenAI-compatible routes.

When the client hangs up while a `/v1/generate` request is running, the server
sets the request's cancel flag (`SamplingParams.cancel`, for a Ferrum model and
an imported GGUF alike) and the generation ends at its next token, which frees
the single model thread for the next request. A request still waiting in the
queue when its client leaves is skipped when its turn comes. The cancelled
answer is discarded (nobody is listening), and a request that completes is
unchanged. The scoring routes (`/v1/loglikelihood`, `/v1/loglikelihood_rolling`)
have no decode loop to interrupt: once started they run to completion. A cancel
cannot act inside one token's forward pass or while a prompt is being read.

### 9.8 Evaluating with LightEval

`eval/lighteval/` lets Hugging Face LightEval **0.13.0** (Python 3.10 or newer)
evaluate a Ferrum model through `ferrum-serve`.

```bash
python3 -m venv eval/lighteval/.venv
eval/lighteval/.venv/bin/pip install -r eval/lighteval/requirements.txt
eval/lighteval/run.sh --model models/slm.gguf --test data/prepared/test.txt \
    --out metrics/lighteval.json --max-samples 200
```

`run.sh` builds and starts `ferrum-serve`, waits for it to report its address
and answer `/health`, runs
`lighteval custom ferrum ferrum_model.py "<tasks>" --custom-tasks ferrum_tasks.py`,
stops the server, and writes a summary:
`{"tasks": {"<task>|0": {"<metric>": value}}, "lighteval_version": "0.13.0", "model": ..., "max_samples": ...}`.

| Option | Meaning |
|---|---|
| `--model`, `--test`, `--out` | Required: model file, test split, summary path |
| `--max-samples N` | Cap samples per task |
| `--wikitext` | Add `wikitext:103:document_level` |
| `--port P` | Server port (default 8765) |

`FERRUM_SERVE_WAIT` (seconds, default 60) caps the wait for the server to load the
model and answer `/health`. `FERRUM_LIGHTEVAL_VENV` names a different virtual
environment. `run.sh` stops the server (and LightEval) on every exit path,
including Ctrl-C and `kill`. Each run uses its own LightEval sample cache under
`eval/lighteval/out/cache`, because LightEval's default cache is keyed by the
model *config*, not the weights, and would answer a second model from the first
one's results. The previous run's raw LightEval results are kept as `eval/lighteval/out/results.prev` (one generation back; the rest of `out/` is regenerated). The `blimp` and `arc` tasks download their datasets from Hugging
Face on first use. `run.sh` caches them in `eval/lighteval/.hf-cache` (git-ignored,
kept between runs), never in `~/.cache/huggingface`; set `FERRUM_HF_CACHE` to
choose another directory.

**Tasks.**

| Task | What it measures | Metrics |
|---|---|---|
| `ferrum_heldout` | Rolling log-likelihood of the test documents | word and byte perplexity, bits per byte |
| `tinystories_cloze` | Multiple choice: the true next sentence versus 3 sentences from other stories (fixed seed) | `loglikelihood_acc` (reported as `acc`) |
| `blimp:anaphor_gender_agreement`, `blimp:anaphor_number_agreement`, `blimp:regular_plural_subject_verb_agreement_1` | Grammatical versus ungrammatical sentence pairs | accuracy |
| `arc:easy` | Science questions | accuracy |

A 500K-parameter model will score near chance on `arc:easy` (25% for four
choices). That is expected. [Samples §8](SAMPLES.md#8-testing-with-lighteval)
shows a real run of the reference model.

`FerrumModel` reads the server address from `FERRUM_URL` (default
`http://127.0.0.1:8080`; `run.sh` sets it) and uses only the Python standard
library to talk to it. If the server needs a token, export the same
`FERRUM_TOKEN`: the client then sends `Authorization: Bearer <token>` on every
request, and no header when it is unset. `run.sh` starts a loopback server that
inherits the variable, so a token set in your shell protects it too.

**Two LightEval 0.13.0 workarounds.**

1. `FerrumModel` does not call `super().__init__()` (it raises in 0.13.0). It
   sets `self.config` and the sample cache directly.
2. `loglikelihood_rolling` is not cached, because 0.13.0's perplexity cache
   drops results. `requirements.txt` also pins `xxhash<4`, because xxhash 4.x
   crashes the details logger, and `datasets<5`.

LightEval's litellm and TGI backends cannot run log-likelihood tasks, which is
why Ferrum plugs in as a custom model class.

### 9.9 DVC pipeline

`dvc repro` reproduces data, model, and metrics from `params.yaml`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dataops.txt
.venv/bin/dvc repro
.venv/bin/dvc dag
.venv/bin/dvc metrics show
```

| Stage | Command (from `dvc.yaml`) | Outputs |
|---|---|---|
| `fetch` | `scripts/fetch.sh <url> <sha256> data/raw/tinystories.txt` | `data/raw/tinystories.txt` |
| `prepare` | `train_transformer prepare ... --dedup --nfkc` | `data/prepared/{train,val,test}.txt`, `manifest.json` |
| `train` | `train_transformer train data/prepared/train.txt models/slm.gguf ... --force` | `models/slm.gguf`, `models/tokenizer.gguf` |
| `eval` | `train_transformer eval ... --json` on `val.txt` and `test.txt` | `metrics/val.json`, `metrics/test.json` |
| `lighteval` (opt-in, in `eval/lighteval/dvc.yaml`) | `eval/lighteval/run.sh ...` | `metrics/lighteval.json` |

`params.yaml` holds the knobs:

| Section | Keys |
|---|---|
| `fetch` | `url`, `sha256` |
| `prepare` | `min_chars`, `max_chars`, `val_frac`, `test_frac`, `seed` |
| `model` | `context`, `embed`, `heads`, `blocks`, `hidden`, `vocab` (default: the 507,552-parameter reference) |
| `train` | `tokens`, `lr`, `warmup`, `clip`, `val`, `patience`, `quant`, `seed` |

Edit a value, run `dvc repro`, then `dvc params diff` and `dvc metrics diff` to
see what changed. Stages whose inputs did not change are skipped. The
`lighteval` stage is kept out of the root pipeline, so a plain `dvc repro` does
not need the LightEval environment; run it with
`dvc repro eval/lighteval/dvc.yaml:lighteval`.

Keep dvc's state inside the project (it otherwise writes under `~/.cache`,
`~/.config` and `~/.local/share`) by exporting these first, from the repo root:

```bash
S=$PWD/.superpowers/scratch
export XDG_CACHE_HOME=$S/xdg-cache XDG_CONFIG_HOME=$S/xdg-config XDG_DATA_HOME=$S/xdg-data \
       DVC_SITE_CACHE_DIR=$S/dvc-site DVC_GLOBAL_CONFIG_DIR=$S/dvc-global \
       DVC_NO_ANALYTICS=1 PIP_CACHE_DIR=$S/pip-cache
```

**After renaming or moving the project directory**, `.venv/bin/dvc` fails with
"required file not found": a venv hard-codes its absolute path in every script's
shebang (`head -1 .venv/bin/dvc`). The venv is scratch, so recreate it:

```bash
rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements-dataops.txt
```

`dvc status` shows what is stale. `prepare` and `train` depend on the whole
`ferrum_core/src` and `slm_cli/src` directories, so any source edit makes them
stale and `dvc.lock` falls behind until the stage is re-run
(`dvc repro prepare` is cheap; `train` is not).

Notes:

- `data/` and `models/` are git-ignored and tracked by DVC. `dvc.lock` is
  committed. `.dvc/` is initialised with **no remote**; a remote is out of scope.
- Training is deterministic for a fixed `--threads` (the pipeline pins it with
  `train.threads` in `params.yaml`), so `dvc repro --force train` gives the same `models/slm.gguf` sha256 on
  the same machine. On a machine with a different core count the data-parallel
  shard count changes, and so do the trained weights
  ([§6.8](#68-multi-threading-and-determinism)).
- `train` always reads the whole prepared train split into memory.
- Metrics files use `cache: false`, so they live in git.

---

## 10. The GUI (Ferrum SLM Studio)

### 10.1 What it is

Ferrum SLM Studio is a **Tauri 2** desktop app (built and tested on Linux; Tauri 2
also supports mobile, but this app has not been built or run for it, see
[§10.5](#105-platform-support)).
Its interface is plain HTML, CSS, and vanilla JavaScript with no framework and
no Node build step, and every button calls straight into `ferrum_core`. It puts
the whole pipeline in one window: data preparation, training, streaming
generation, evaluation, model inspection, GGUF run, fine-tune, and export, a
Serve tab that runs `ferrum-serve`'s HTTP server for one model, plus
a system monitor and a live engine log.

### 10.2 Building and launching

**Prerequisites**

1. Rust and Cargo, plus the Tauri CLI: `cargo install tauri-cli --version "^2"`.
2. System WebView libraries:
   - **Linux (Debian/Ubuntu):** `libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev build-essential curl wget file libssl-dev`
   - **macOS:** Xcode command-line tools.
   - **Windows:** WebView2 runtime (preinstalled on Windows 11) and MSVC build tools.

```bash
cd ferrum_gui
cargo tauri dev      # development window
cargo tauri build    # installers / binaries for this OS
```

`cargo tauri build` writes the bundles under `ferrum_gui/target/release/bundle/`;
see [§10.5](#105-platform-support) for what each platform needs and for the
release workflow. The icons are generated from the logo, `docs/assets/logo.png`
(512x512; the older `icons/icon.svg` was removed on 2026-11-07; `ui/favicon.ico` is the favicon): `cargo tauri icon ../docs/assets/logo.png -o <dir>`, then copy the files that
`tauri.conf.json` lists (`ui/tests/icons.test.js` checks them).

**Snap-polluted environments.** Launching from a terminal inside a snap app
(for example, the VS Code snap) can crash with `undefined symbol:
__libc_pthread_init`, because the snap's GTK paths leak in. Strip them:

```bash
env -u GTK_PATH -u GTK_EXE_PREFIX -u LOCPATH -u GIO_MODULE_DIR \
    -u GTK_IM_MODULE_FILE -u GSETTINGS_SCHEMA_DIR -u XDG_DATA_HOME \
    XDG_DATA_DIRS=/usr/local/share:/usr/share ./target/release/ferrum_gui
```

**Mobile (untested):** Tauri 2 can target Android and iOS (`cargo tauri android
init`, `cargo tauri ios init`, the latter on macOS only), and the crate keeps
the mobile entry point, but nobody has run either command for Ferrum SLM Studio.
See [§10.5](#105-platform-support).

### 10.3 The tabs

The Datasets tab's `clean_text` command wraps `clean_corpus` with its own
option set: Gutenberg boilerplate, lowercase, whitespace, punctuation, control
characters, and a maximum length, on one text held in the window. It has no
NFKC, dedup, minimum length, document separators, train/val/test split, or
manifest; the **Prepare** tab (below) or `train_transformer prepare` (§5.1) has
those.

| Tab | What you do there |
|---|---|
| **Datasets** | Download from a URL, Hugging Face, or Kaggle (or pick a catalog corpus), clean with the `clean_text` command, preview statistics, save. One progress bar shows catalog, Hugging Face and Kaggle downloads (`download-progress` events: bytes, and the size when the server reports it) and *Clean & preview* (`clean-progress`: bytes and non-empty lines); at most 10 updates a second, and the bar fills to 100 % when the command finishes. The *Source URL* box reports progress the same way (its id is the URL; with a cap below the file size the bar fills against the cap). One job at a time: while a download or *Clean* runs, the other download buttons and *Clean* are disabled |
| **Prepare** | `train_transformer prepare` in a form: input files and folders (several, added with the pickers), an output folder, validation and test shares, split seed, minimum and maximum characters, document separator, and the switches *drop duplicates*, *NFKC*, *lowercase*, *strip Gutenberg*, *replace invalid UTF-8*. A progress bar, **Stop**, and a summary (documents per split, rejected counts by reason, repaired documents, manifest path, and the line the CLI would print); **Use the splits in Train and Evaluate** fills those tabs. See *Preparing a dataset* below |
| **Train** | Train a transformer SLM (the Corpus may be a text file or a **token file**, see *Tokenizing and token files* below): architecture, epochs or a **token budget**, stride, LR/cosine/warmup, clip, weight decay, dropout, tie, QAT, **Save precision** (f32, int8 or int4, default int8: the CLI's `--quant`, checked before training starts; QAT is int8 only, so f32 and int4 files are rounded or kept after int8-QAT training exactly as with the CLI), tokenizer file, checkpoint/resume, validation fraction and patience; live loss chart; a **pre-flight check** under the form (below). Expert mode adds **Max seconds** (`--max-seconds`: empty = no budget; 0, a negative or a non-number is refused with the CLI's message; the run stops after the step that crosses it and saves the model and checkpoint, like the Stop button) and **Metrics CSV file** (`--metrics-csv`: one row per step, checked like the CLI for writability and for not being the model, checkpoint, tokenizer or corpus file). `--sample` and `--debug` have no control and are CLI-only |
| **Generate** | Prompt, characters or a **token budget**, temperature (**0 = greedy**, exact argmax), top-k, top-p, repetition penalty, stop strings (one per line; `\n`, `\t`, `\\` are unescaped), gen seed, optional streaming. With the same settings and seed the text equals `train_transformer generate`: a token budget or a stop string selects the token path (`generate_tokens_with`, stop text excluded), otherwise `--chars` characters |
| **Evaluate** | Score a model on held-out text (typed, pasted or a file) and, optionally, a test file; each run adds a row per text (perplexity, cross-entropy, bits/token, **bits/byte**, tokens, **seconds**, uniform baseline). A Ferrum model is scored like `eval`, an imported Llama/Qwen `.gguf` like `eval-gguf` (precision, window, fine-tune checkpoint, RAM guard). **Save JSON** writes the latest run through the save dialog with the keys of `eval --json` (`perplexity`, `cross_entropy_nats`, `bits_per_token`, `bits_per_byte`, `tokens`, `bytes`, `seconds`; a held-out + test pair becomes `{"held_out": {...}, "test": {...}}`). Files with invalid UTF-8 are refused unless *Decode invalid UTF-8 lossily* is ticked |
| **Models** | Inspect or reload a `.gguf` model: format, task, dimensions, tokenizer, layers. A training or fine-tune checkpoint, a token file or a tokenizer file is described as `train_transformer info` describes it (the same detection, `slm_cli::file_kind`: its kind and fields); an imported Llama/Qwen file is sent to the GGUF tab |
| **GGUF** | Inspect and run a Llama/Qwen checkpoint: precision, temperature (0 = greedy), top-k/top-p/repetition penalty, chat format, stop strings (one per line, `\n` `\t` `\\` unescaped, needs a tokenizer), optional fine-tune overlay |
| **Fine-tune** | AdamW fine-tune an imported GGUF on a corpus into a `.flck` checkpoint; the corpus gets a BOS token only when the GGUF asks for it (`add_bos_token`), exactly as `finetune-gguf` does, so a `.flck` resumes across CLI and GUI. Expert mode adds *Max seconds* (the `--max-seconds` budget; the checkpoint so far is saved), a *Generate a sample* box with *Sample temperature* and *Sample tokens* (`--sample`, `--temp`, `--max`; skipped after Stop), and a *Verbose* box (the engine trace in the Engine log) |
| **Export** | Re-quantize or export a (fine-tuned) GGUF with phase-by-phase progress and a per-type summary (Expert mode: a *Verbose* box). A second block runs a Ferrum `gpt2` model in **Ollama** or **LM Studio** (the code of `export-ollama` / `export-lmstudio`): *Show Modelfile and commands*, *Export to Ollama*, *Import into LM Studio*, *Write Modelfile only*; see *Running in Ollama and LM Studio* below |
| **Serve** | Run the `ferrum-serve` HTTP server ([§9.7](#97-serving-ferrum-serve)) for one model inside the app: model, host, port, request limits and an optional bearer token; **Start server** / **Stop**, the real address, a request counter and the server log; see *Serving a model* below |
| **System** | Per-core CPU, memory, and Ferrum's thread count (also as top-bar gauges) |
| **Capable** | A 1–2 s micro-benchmark that estimates the parameter ranges this machine can load, train, fine-tune, and run. Treat the numbers as rough upper bounds ([Status §5](STATUS.md#5-known-issues)). |
| **Engine log** (docked) | The engine's `--verbose` trace, streamed live when *Verbose* is ticked |

**Preparing a dataset.** The Prepare tab's `prepare_dataset` command calls
`slm_cli::prepare::prepare`, the library function behind `train_transformer prepare`
(`slm_cli` is also a library for this reason, and `ferrum_gui` depends on it by path:
the pipeline needs `sha2` and `serde_json`, which `ferrum_core` may not). The inputs
are read in 1 MiB chunks straight from disk and the splits are written there, so a
corpus never passes through the window and memory does not grow with its size. For
the same options the files are byte-identical to the command's, including
`manifest.json`, whose `args` are the equivalent command line (so a GUI run can be
repeated in a terminal); a test checks that against the library call. Progress
arrives as `prepare-progress` events (file, bytes done of total, documents read). **Stop**
(`cancel_job("prepare")`) is checked between documents and ends the run with every earlier
output untouched and no `*.part` file left. The CLI's errors are shown as they are, with the
flag names turned into the tab's wording: an empty train split (`train split is empty: N
documents found, need at least 3 ...`), invalid UTF-8 with the file and byte offset (tick
*Replace invalid UTF-8 bytes*), an input that is one of the run's own outputs. Every path
goes through the path guard (an input may be a file or a folder). The button's estimate
(`prepare`) reads the input sizes from disk: about 18 MB/s on one thread (22.5 MB of
TinyStories took 0.62 s plain and 1.18 s with dedup, NFKC and lowercase), RAM roughly flat
(7 MB measured on that input).

**Tokenizing and token files.** The block *Tokenize a large corpus first* in the Train form is
`train_transformer tokenize` ([§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files)) with
the same code (`slm_cli::tokenize`, command `tokenize_corpus`, events `tokenize-progress`): a text
file or a folder is streamed from disk into a `ferrum-tokens` GGUF using the tokenizer in the
**Tokenizer file** field, which must already exist (a first training run with that field filled in
creates it). The ids are the ones the library and the command line produce (a test compares them with
`encode_docs`, and the file bytes with the CLI function's); a successful run puts the token file in the
**Corpus** field and refreshes the pre-flight. **Stop** ends the run between documents and writes no
file. Train accepts a token file as its corpus, detected by content as the CLI does (any GGUF), and
needs the Tokenizer file field to name the tokenizer it was made with (a different tokenizer, Vocab 0
and an empty field are refused before any training time, in the tab's words). Training then streams
the windows from disk, and a test checks that the model file is **byte-identical, so the same
sha256, to training from the text** with the same settings, on a tiny corpus. Validation fraction
works from a token file (the tail of the tokens is held out, as in §6.11). The pre-flight shows the
token count, documents and the file's own vocabulary (which decides the model, whatever Vocab says)
and states that the RAM figure does not depend on the corpus size; the time estimate uses the token
count and no tokenizing time. The `tokenize` estimate is 13 MB/s of text on one thread (20.2 MB of
TinyStories took 1.49 s) with about 7 MB of RAM.

**Running in Ollama and LM Studio.** The block at the end of the Export tab calls
`slm_cli::runtime_export`, the library code behind `export-ollama` and `export-lmstudio`
([§9.6](#96-one-command-exports)), through the `preview_runtime_export` and `export_to_runtime`
commands. The model must be a Ferrum `gpt2` GGUF (a byte-level BPE model trained here); anything
else is refused before a program starts, with the CLI's text (a character-level model: retrain
with a BPE vocabulary; a llama GGUF: the hand-written Modelfile route of §9.5). The programs are
found as the CLI finds them: the field of the form (the `--bin` of the CLI), then `FERRUM_OLLAMA` /
`FERRUM_LMS`, then `PATH`, then the default install location, and a failure lists the four places.
**Show Modelfile and commands** shows the exact Modelfile (the absolute model path, the prompt
template, the stop word and the context length read from the file), the commands for both
targets and which program was found, and starts nothing. **Export to Ollama** writes the Modelfile
to a temporary directory, runs `ollama create <name> -f <it>`, removes the file and shows the
Modelfile, the command and Ollama's output (a refused connection says to start `ollama serve`).
**Import into LM Studio** runs `lms import -y -l --user-repo <repo> <file>` and then polls
`lms ls --json` for the `modelKey`, for up to about 15 s while LM Studio indexes the file.
**Write Modelfile only** writes the text to the chosen file and starts no program (the CLI's
`--modelfile-only`). Names are checked (letters, digits and `. _ : / -`, no leading dash) and
every path goes through the path guard. **Stop** works before a program starts and while LM
Studio's listing is awaited, not inside a running `ollama create`. The tests never start either
program: the tools are shell scripts in a temp directory, passed as the program field.

**Serving a model.** The Serve tab runs the HTTP server of [§9.7](#97-serving-ferrum-serve) inside
the app. It is the `slm_server` library (the code the `ferrum-serve` binary runs), spawned on
Tauri's async runtime, so no second program has to be found or shipped; it adds `axum` and its
helper crates to the GUI's lockfile (`tokio`, `hyper` and `tower` were there through Tauri). One
model at a time (the `serve` job slot: a second **Start server** fails at once with "a model server
is already running"). The form is the CLI's: model, host (default `127.0.0.1`), port (`0` picks a
free one and the real address is shown), `--max-batch`, `--max-chars`, `--max-body`, `--max-tokens`
(each at least 1) and an optional bearer token. Expert mode adds three fields that mirror `ferrum-serve`
(2026-11-07, H4): **Precision** (`--quant int4|int8|f32`, default int8, imported Llama/Qwen GGUFs only),
**Repetition penalty** (`--repetition-penalty`, finite and above 0, default 1) and **Load even if it may
exceed available RAM** (`--force`, skips the RAM guard of an imported GGUF; never remembered between
sessions). A host other than `127.0.0.1`, `::1` or
`localhost` is refused without a token, as on the command line; the CLI's
`--allow-unauthenticated` has no button, so the app never serves an open port to the network.
**Generate** fills the token field with 48 hex digits from the webview's `crypto.getRandomValues`
and ticks **Show token** so it can be copied; the token is held in memory while the server runs,
is not in the remembered settings, an event, a log line or the status, and the page shows an
example with `$FERRUM_TOKEN` instead of the token (export it in the shell that runs the example).
While the server runs the address, a request counter (every request, 401s and 404s included, polled
once a second), **Copy URL**, **Copy curl example** and a log tail (the two startup lines of the CLI,
then `POST /v1/generate -> 200` per request, last 500 lines) appear and the form is locked.
**Stop server** shuts down gracefully (requests in flight finish; after 10 s a stuck one is cut off)
and returns when the model is released. The model load
is estimated (`serve` kind: read at an assumed 200 MB/s and SHA-256 at an assumed 250 MB/s, peak
RAM assumed twice the file); requests are not. Tested over a real socket on 127.0.0.1 (health,
info, generate, 401 and 404, the counter, the log, stop closing the port, a restart), never to anything
outside the machine; the tab itself was not click-tested.

**Train pre-flight.** Under the Train form a panel (the `preflight_train` command,
refreshed 300 ms after any change) shows the parameter count (`TransformerNet::check_size`),
the estimated peak RAM against what the engine allows (the same
`estimate_train_peak_bytes` and the same limit as the Train button's tooltip and the engine's
refusal: three quarters of the free RAM, at most 16 GB), the estimated time, and a
**Runs in llama.cpp?** verdict from the vocab setting: vocab 0 is a character-level model in
Ferrum's own layout (No), 256 or more is byte-level BPE saved as a `gpt2` GGUF (Yes), 1 to 255
is invalid. Forms that cannot train (heads not dividing the embedding, zero sizes, absurd sizes)
list what to fix instead of numbers. When the run would not fit in RAM, **Start is disabled**
with the numbers and a box *I know, try anyway* appears; ticking it sends `force` and sets
`TransformerConfig::skip_memory_check`, which skips the engine's refusal (the CLI never does;
the system may kill the process if the run really does not fit).

**Stopping a job.** Prepare, Tokenize, Train, Generate, GGUF, Fine-tune and Export (and the Ollama / LM Studio block) show a Stop button
while they run (the `cancel_job` command; one running job per kind, so starting a
second training run, say, fails at once with "a training job is already running").
*Train* and *Fine-tune* stop after the current optimizer step through the engine's
`StopCondition`, exactly as `--max-seconds` does: the model trained so far is
saved (and the checkpoint, if a path is set, so the run resumes) and the tab says
"stopped at step N". *Generate* and *GGUF* stop after the current fragment or
token and keep the text so far. *Export* stops between its phases (opening,
loading, applying the checkpoint) and writes nothing; once the final
encode-and-write has begun it cannot be interrupted. *Evaluate* has no Stop
button: it is a single scoring call, but it too refuses to start while another
evaluation runs. Models, checkpoints and exports are written through a temporary
file and renamed, so a cancel never leaves a half-written file.

**Hardware detection.** The `hardware_info` command reports the CPU model, physical
and logical cores, Ferrum's thread count, total and available RAM, and any GPUs.
CPU and RAM come from `sysinfo`. GPUs come from `nvidia-smi` (when it can be
started; a 2 s timeout) and from `/sys/class/drm` on Linux, plus the AMD KFD
topology for compute units. **Ferrum never uses a GPU**, so every GPU is
reported as "detected, not used by Ferrum". A GPU's core count is shown only
when a driver file really reports it (otherwise "unknown"); it is never guessed
from the product name. GPUs are detected once per process, RAM on every call.

**Time and RAM estimates.** The `estimate_job` command turns a button's current
form values and the live hardware into an *estimate*: a time with a low-high
range, the peak RAM, the RAM the app allows for that job, and whether it fits.
The model is first-principles and every constant comes from a measurement on
the reference machine (11th Gen Core i5-1135G7, 4 cores / 8 threads, release
build), listed in the comments of `src/sizing/estimate/part_a.rs` and `part_b.rs`:

- **Training** costs about `6*M + 12*L*T*C` FLOPs per token (M = matmul
  parameters, L blocks, T context, C width) at a rate fitted to the four rows
  of [§6.7](#67-sizing-a-run-for-your-machine) (within 35% of each), scaled by
  the measured 1/2/4/8-thread speed-ups of [§13.2](#132-end-to-end-scaling)
  and assumed flat beyond 8 threads (not measured), with a floor of 6 GFLOP/s
  because tiny models do not get slower than that. Corpus bytes become tokens
  with the measured bytes-per-token of the vocabulary (1.0 for characters, 1.8
  at 512, 2.3 at 1,024, 2.8 at 2,048, 3.3 at 4,096 on English text). Training
  RAM is `TransformerNet::estimate_train_peak_bytes`, the same function the
  training loop uses for its refusal, so a warning here means the run will be
  refused. Measured peaks in §6.7 sit about 130 MB higher for tiny models (the
  corpus and tokenizer training) and about 1.5x lower for larger ones.
- **Generate and evaluate** use the model's parameter count read from the GGUF
  header: generation is serial (about 3 GFLOP/s, no benefit from cores),
  evaluation runs at roughly the training token rate.
- **GGUF run** adds load time, prompt prefill (compute-bound) and decode
  (memory-bandwidth-bound, the 6.7 tokens/s of [§13.4](#134-quantized-decode-and-the-gguf-runner)
  for a 1B int4 model). **Fine-tune** counts every overlapping window of every
  epoch, so a 135M model takes about 6 token-passes per second: the estimate
  often says days, which is the honest answer. Its peak RAM is 12x the f32
  weights. **Export** mirrors the RAM guard of the export command.
- **Prepare** and **Tokenize corpus** read the input sizes from disk and run on one thread, at 18 MB/s (Prepare) and 13 MB/s (Tokenize corpus; measured 14) of input on one thread (22.5 MB of TinyStories: 0.62 s plain, 1.18 s with dedup, NFKC and lowercase), with RAM that does not grow with the corpus. **Serve start** is the model's file size at an assumed 200 MB/s read plus an assumed 250 MB/s SHA-256 (the server hashes the model for `/v1/info`), with a peak assumed at twice the file size; it has a wall-time regression test on a tiny model. **Ollama / LM Studio export** have no measured rate: `ollama create` is assumed to read the file at 200 MB/s, and an LM Studio import is about a second plus up to 15 s of waiting for its listing; both say so in their notes.
- **Downloads** depend on your connection; the estimate assumes 5 MB/s and
  says so. Buttons that only switch a tab, refresh or save are "instant".
- Without a benchmark the reference machine's speed is used, which is
  conservative for a modern desktop. The Capable check (release builds only;
  a debug build runs the benchmark loops unoptimized) scales every rate by how
  much faster or slower your CPU is, clamped to 0.25x..4x.
- **GPUs never enter an estimate.** Ferrum is CPU-only; a GPU is shown as
  "detected, not used by Ferrum".

**Tooltips on every control.** Hover over (or tab to) any field, checkbox,
dropdown or button and a tooltip appears with a long explanation: what it is,
how it works (typical values, what happens if it is too big or too small, the
effect on RAM and time) and a "New to AI?" paragraph that defines the jargon
(token, epoch, batch size, learning rate, perplexity, vocabulary, context
window, temperature, top-k/top-p, checkpoint, quantization, GGUF, BPE,
embedding, heads, blocks, seed...). Press Esc to dismiss it. Inside a modal dialog the bubble is moved into the dialog, because a modal dialog sits above everything else on the page. The text lives in
`ui/core/help.js` as plain data, one entry per element id, so it can be edited
without touching any logic; a Node test fails if a control has no entry or too
short a one. Screen readers get the same text through `aria-describedby`.

**Tool-tips on everything else, too.** The section headings, box
titles, the introduction (hint) paragraphs, status lines, progress bars, error lines, Evaluate column headers,
charts, result and output areas, the top-bar figures (hardware line, CPU, MEM,
THREADS, connection dot), the logs and the dialogs each carry a `data-tip`
attribute in `ui/index.html`, shown in the same bubble on hover. Every tip has
at least 30 words of real information; `ui/tests/tooltips_guard.test.js` fails for any
element that lacks one, and for a native `title` attribute, which would open a
second bubble. Elements that are not controls are not added to the Tab order, so
their tip shows on hover only (their text is also linked by
`aria-describedby`). The hardware line's tip ends with the full current line,
which the top bar may cut short. How to add a tip, and the exact list of exempt
elements (options, inline text, wrappers), is in the tutorial
[docs/GUI-TOOLTIPS.md](docs/GUI-TOOLTIPS.md).

**Beginner and Expert mode.** The top bar's *Mode* selector (`#uiMode`) switches
the window between *Beginner* (the default on first start) and *Expert*
(`ui/core/mode.js`). The choice is stored in the browser's local storage under
`ferrum.ui.mode` (an older stored value `advanced` reads as Expert; if storage
is blocked the app starts in Beginner). In Beginner mode every element with
class `adv-only` is hidden by CSS (`body[data-mode="beginner"] .adv-only`): the
Prepare, Models, Fine-tune, Export, Serve and System tabs, and the detailed
fields on Datasets, Train, Generate, Evaluate and GGUF (on Train: context,
embed dim, heads, blocks, hidden, learning rate, batch, vocab, threads, seed
and the other advanced fields). Nothing is removed; Expert shows it all again.
If an Expert-only tab is open when you switch to Beginner, the app goes to
Datasets. The **Model size preset** box on Train (`#trPreset`: Custom, Tiny
about 0.2M parameters, Small about 1.5M, Medium about 7M, as the labels say)
fills the context, embed, heads, blocks, hidden, vocab and learning-rate fields
with the values of `train --preset` (a Node test pins `mode.js` to
`slm_cli/src/preset.rs`; batch and epochs are left alone, as in the CLI) and
re-runs the pre-flight; editing a field by hand does
not switch the box back to Custom (not implemented).
*Next step* buttons carry a path forward and switch tab: **Continue to Train**
on Datasets (fills the Train corpus from the Save-to or file path),
**Generate text with this model** and **Evaluate this model** on Train (fill
the model path from the Train model field). They are plain always-visible
buttons, not banners shown after a job finishes. The **Engine log** dock at
the bottom has a *Hide log* / *Show log* button (`#btnToggleLog`); it starts
collapsed in Beginner and open in Expert, and switching mode resets it.

**Mode-aware tooltips.** A control's bubble shows different sections per
mode (`contentFromHelp` in `ui/core/tooltip_content.js`, re-exported by `tooltip.js`, called from `live.js` with the
body's `data-mode`). Beginner: *New to AI?*, then *What it is* (or *What it
does* for buttons); *How it works* is left out when the entry has beginner
text. Expert: *What it is* (or *What it does*), then *How it works*; *New to
AI?* is left out. The live estimate ("Now") is inserted right after the first
section. Covered by the Node tests `mode.test.js`, `tooltip.test.js` and
`live.test.js`; not verified: the bubble was not opened in a running app.
Each of the last two is a driver plus topic parts (`tooltip_dom.test.js`,
`live_tabs.test.js`, ...) that share a `*_harness.js` helper.

**Live estimates on every button.** A button's tooltip also says what it does
and an *estimated time* and *RAM need* computed by `estimate_job` from your
current form values and hardware, for example "about 4 min on your 8 CPU
threads (likely 2.5 to 6.5 min); 11.2 GB free RAM; GPU detected but not used
by Ferrum", followed by "needs about 450 MB RAM (you have 11.2 GB free)" or a
warning when the job would not fit. The estimates for the visible tab refresh
300 ms after any field changes, when you switch tabs, and when free RAM
changes (hardware is polled every 5 s). The top bar and the System tab show a
"Your hardware" line: CPU threads and cores, RAM total and free, and every GPU
found with its memory and core count ("unknown" when the driver does not say),
always marked "detected, not used by Ferrum". Run the Capable check in the
release app to calibrate the estimates to your CPU.

Every form validates input and shows plain-language errors. If the Rust
backend is unavailable (for example, in a plain web preview), a banner says so.

### 10.4 A first run, click by click

1. **Datasets:** pick *TinyStories (validation)* or load a local file, tick the
   cleaning options, click **Clean & preview**, then **Save corpus**.
2. **Train:** browse to the corpus and an output path. For a first model use
   context 64, embed 64, heads 4, blocks 2, hidden 256, vocab 1024, LR 0.003,
   and a token budget of `2e6`. Tick **Cosine LR** and set a checkpoint file.
   Click **Train** and watch the loss chart.
3. **Generate:** browse to the model, type a prompt, set temperature 0.7, tick
   **stream**.
4. **Evaluate:** add held-out text and compare the perplexity row against the
   baseline column.
5. **Models:** inspect the file you just made.
6. **GGUF → Fine-tune → Export:** the separate "someone else's model" path
   ([§9](#9-gguf-ferrum-models-other-runtimes-serving-and-external-models)).

### 10.5 Platform support

| Feature | Desktop | Android / iOS | Web |
|---|:-:|:-:|:-:|
| Datasets, Train, Generate, Evaluate, Models | ✅ | untested | ❌¹ |
| GGUF run, fine-tune, export | ✅ | untested | ❌¹ |
| Engine log | ✅ | untested | ❌¹ |
| System monitor | ✅ | untested | ❌¹ |

¹ Tauri's Rust backend does not run in a plain browser. To run a *model* in a
browser, use `slm_wasm` ([§11.3](#113-in-the-browser-webassembly)).

**Desktop** means Linux: CI builds, lints and tests it on Ubuntu 22.04 and
starts the built app under a virtual display for 8 seconds (the *Boot smoke
test* step of `.github/workflows/ci.yml`; it checks that the window titled
*Ferrum SLM Studio* opens and the process stays up, not that any tab works or
that the page loaded; it needs a D-Bus session, see Status). macOS and Windows are what Tauri supports; they were
not built here (the icons for their bundles exist, but no job builds or runs them, see Status).

**Platforms.** CI's required jobs run on Linux x86_64. The `portable` job (`.github/workflows/ci.yml`) additionally builds and tests the workspace on macOS (Apple silicon), Windows and Linux aarch64, plus Windows-on-Arm as an experimental entry; it passed on all four runners in CI run 41691008924 (2026-11-03); check its latest run before relying on a platform (Status §5). That covers the workspace build and test suite, not the `ferrum_gui` app, and nothing was run on a physical macOS, Windows or Snapdragon machine. Untested everywhere: the `ferrum_gui` app and its Windows and macOS bundles (not built by the `portable` job or by `release.yml`), and Android and iOS. Off Linux the pre-load RAM guard is inactive (it reads `/proc/meminfo`), and the Ollama / LM Studio exports may need `--bin` to find the tool.

**Packaging.** `tauri.conf.json` has `bundle.active` with every target for the host OS and the
icons generated from the logo `docs/assets/logo.png` (PNGs, `icon.ico`, `icon.icns`).
`.github/workflows/release.yml` builds the Linux bundles, an **AppImage** and a **deb**, with
`cargo tauri build --bundles appimage,deb` and a `tauri-cli` pinned to the same minor as the
`tauri` crate (`TAURI_CLI_VERSION`, cached). Start it by hand with
`gh workflow run release.yml --ref main` (the bundles are uploaded to the run as the artifact
`ferrum-slm-studio-linux`), or push a tag `vX.Y.Z` that equals `version` in `tauri.conf.json`:
the same bundles are then attached to a **draft** GitHub release (nothing is published until you
publish the draft). The bundles are not signed and there is no updater: Windows SmartScreen and
macOS Gatekeeper will warn, and a signing key, a notarization account and the updater plugin are
out of scope for now. **Windows** and **macOS** bundles are not built by CI; by hand, on that
system, the steps are the same (`cargo install tauri-cli --version "^2" --locked`, the WebView2 /
Xcode prerequisites of §10.2, then `cargo tauri build` in `ferrum_gui/`; Windows gives an `.msi`
and an NSIS `.exe`, macOS an `.app` and a `.dmg`). They need `icon.ico` and `icon.icns`, which the
repository now has, but nobody has built or run either bundle here, so treat them as untried.

The Linux workflow was run by hand on `master` (workflow run 40439676923, commit `c9c53f5`): it
built both bundles on the first try, `Ferrum SLM Studio_0.3.0_amd64.AppImage` (83,884,536 bytes) and
`Ferrum SLM Studio_0.3.0_amd64.deb` (5,999,602 bytes), uploaded them as one artifact and took 11
minutes 14 seconds with a cold cache. Neither bundle was installed or started, the draft-release
step has only run as "skipped" (it needs a tag), and the run did not check that the app starts
from the AppImage, so the bundles are built, not tested. The AppImage is built by linuxdeploy,
which the build downloads, so the job needs network access to GitHub; `APPIMAGE_EXTRACT_AND_RUN=1`
lets it run on a runner without FUSE.

**Android / iOS: untested.** Tauri 2 supports mobile, but Ferrum SLM Studio has
not been built or run for it. The crate has the mobile entry point and a
library target, nothing more: there is no `gen/android` or `gen/apple` project,
CI builds no mobile target, and nothing has been tried on a phone. Whether the
features work there (memory for GGUF run and fine-tune, `sysinfo` on mobile,
the file dialogs) is unknown.

### 10.6 Architecture

```text
ui/               index.html, styles.css and logo.png (frontendDist = "ui"), and three folders:
ui/core/          app.js (wires the page: Tauri bindings, the shared env, backend events, start-up) and the shared plain scripts, each `window.FerrumXxx.create(env)` with a `module.exports` twin for Node: shell.js (tabs, Browse, Stop buttons, terminal), common.js (toasts, field readers; formatters, loss chart and progress bars in common_format.js, error lines in common_errline.js), a11y.js (tab-bar keys, modal dialog focus), settings.js (remembered form values; the field rules in settings_fields.js), errors.js (reads a command error, truncates it, builds the copy-details text), escape.js, stream.js, gguf_budget.js (the over-budget dialog), help.js (the help text of every field and button, as data), tooltip.js (accessible tooltips; pure content and placement in tooltip_content.js, the bubble in tooltip_bubble.js), estimate_view.js (formats hardware and estimates), live.js (wires tooltips and estimates to the page; per-button parameters in live_params.js, the estimate requests in live_estimate.js)
ui/tabs/          one module per tab, a few with sibling parts loaded before them: datasets_tab.js (datasets_bar.js, datasets_catalog.js), prepare_tab.js, tokenize_tab.js, train_tab.js (pre-flight; the form in train_params.js, the run and chart in train_run.js), generate_tab.js, evaluate_tab.js, models_tab.js, capable_tab.js, gguf_tab.js, finetune_tab.js, runtime_tab.js (the Ollama / LM Studio block), export_tab.js, serve_tab.js (serve_form.js, serve_output.js), system_tab.js
ui/tests/         the *.test.js files run with plain `node` (the tab modules are tested through app_flows.test.js, a driver plus app_flows_*.test.js topic parts; the larger suites share a `*_harness.js` setup helper), the dependency-free DOM stand-in testdom.js, the app loader testapp.js, testhtml.js, and the two pinned argument fixtures
src/lib.rs        Tauri builder, shared state, verbose → event sink, command registry; re-exports only estimate, estimate_cmd and hardware
src/commands/     #[tauri::command]s calling ferrum_core directly, one file per area: mod.rs (re-exports, shared helpers), text.rs (download, clean, save, read), train.rs, generate.rs, gguf.rs (model_info, gguf_info, run_gguf), guard.rs (quant parsing and the RAM-guard estimates), finetune.rs, export.rs, system.rs; each with its tests
src/evaluate.rs   the Evaluate tab: Ferrum models and imported GGUFs, the `eval --json` numbers
src/sizing/       hardware.rs (hardware_info: CPU, RAM and GPU detection, pure parsers tested with fixtures), estimate/ (pure time/RAM estimates per button, the cost model; tests in estimate/tests/), estimate_cmd.rs (resolves files and serves estimate_job), preflight.rs (the Train tab's pre-flight panel: parameter count, peak RAM, llama.cpp verdict), capable.rs (machine micro-benchmark + capability bounds)
src/data/         datasets/ (corpus catalog + HTTP / Hugging Face / Kaggle downloads), prepare.rs (the Prepare tab: `prepare_dataset` over `slm_cli::prepare`, progress events, cancel), tokenize.rs (Tokenize corpus: `tokenize_corpus` over `slm_cli::tokenize`; `train_slm` itself accepts a token file)
src/serving/      serve.rs (the Serve tab: `serve_start` / `serve_stop` / `serve_status` over `slm_server::bind`, the HTTP server runs in-process, `serve-log` events), runtime_export.rs (the Export tab's Ollama / LM Studio block over `slm_cli::runtime_export`)
src/infra/        error.rs (CmdError {code, message, hint} and the blocking-task helper), jobs.rs (one running slot per kind of long job + the cancel_job command), paths.rs (validation of every file path the webview sends: no empty / NUL / over-long paths, no /dev /proc /sys, no directory or FIFO as a file), http.rs (the one HTTP client every download uses), progress.rs (throttled `download-progress` and Clean progress events)
tauri.conf.json   window + bundle config (frontendDist = "ui") + Content-Security-Policy (no inline script or style)
capabilities/     Tauri v2 permissions (event listen/unlisten + dialog open/save only)
```

Heavy commands run on blocking tasks and stream events back to the UI
(`engine-log`, `train-progress`, `train-done`, `gen-fragment`,
`finetune-progress`, `export-progress`, `prepare-progress`, `tokenize-progress`, and `serve-log` from the Serve tab's server), so the window stays responsive. Under
a token budget, `train-progress` sends `total: null` because the epoch count is
not known in advance.

### 10.7 Testing the GUI

The GUI has no click-through test (it needs a display), so the suite covers
every layer below the glass, all with tiny models so the whole thing runs in a
few seconds:

| Layer | What it checks | Where |
|---|---|---|
| Unit (Rust) | The GPU and `nvidia-smi` parsers against fixture text, including garbled input; the estimate model (more cores are never slower, bigger models are never faster, epochs scale linearly, too little RAM is flagged, the model reproduces the Manual §6.7 rows within 35%) | `src/sizing/hardware.rs`, `src/sizing/estimate/tests.rs` |
| IPC (Rust, headless) | The real command registry driven through Tauri's mock runtime: argument names, `camelCase` results, events, error strings; tiny train, generate, evaluate, GGUF run, fine-tune and export end to end; a training and a fine-tune job cancelled mid-run (stopped result, loadable model, resumable checkpoint, no temp files, a second start refused); `prepare_dataset` end to end (result keys, progress events, the manifest's `args`, a held job slot refusing a second start, errors) and the GUI's output compared byte for byte with the CLI library's for the same options; tokenizing and training from the token file through IPC (the model file byte-identical to training from the text, the ids equal to `encode_docs`, errors, the pre-flight and estimates of a token file); the Ollama / LM Studio commands through IPC with fake tool scripts (preview starts nothing, refusals, the Modelfile the tool received equals the one shown, Modelfile-only, a held job slot); the Serve tab's server started on port 0 with a tiny model and called over a real `std::net::TcpStream` on 127.0.0.1 (`/health`, `/v1/info`, `/v1/generate`, 401 with and without the token, 404, the request counter, the startup banner and request lines in `serve-log`, a second start refused, stop closing the port and a restart), start-up errors (non-loopback host without a token, zero limit, missing or damaged model, a taken port) | `src/ipc_tests/` |
| Integration (Rust) | `hardware::detect` and `estimate_now` with real files and models, no window | `tests/hardware.rs`, `tests/estimate.rs` |
| Contract | The arguments the JavaScript sends are pinned in two fixture files that the Node tests regenerate-or-compare and the Rust tests deserialize into the Rust types | `ui/tests/live_params.fixture.json`, `ui/tests/command_params.fixture.json`, `tests/ui_contract.rs` |
| Regression | The estimate for a tiny job is compared with its measured wall time on training, generation, evaluation, cleaning, preparing a dataset, tokenizing, GGUF run, fine-tune and export; it must stay within 0.05x to 20x of the measurement (a floor of 10 ms applies) | `tests/regression_estimate.rs` |
| Node | Help completeness (every control in `index.html` has an entry of the required length), the 30-word tool-tip guard over every element of `index.html` (`tooltips_guard.test.js`), tooltip positioning and behaviour, estimate formatting, the live wiring, the real `app.js` flows (train, datasets, generate streaming, evaluate, models, GGUF, fine-tune, export, prepare, tokenize, the Ollama / LM Studio block, the Serve tab (validation, generated token, start, poll, copy, stop, a server that dies), the Stop buttons, capability, browse, plain browser) against a stub DOM and a fake backend, `invoke()` names versus `lib.rs`, the CSP, and accessibility (below) | `ui/*.test.js` (`ui/tests/icons.test.js` also checks the bundle icons' PNG, ICO and ICNS structure) |

After changing what `live.js` (`live_params.js`), `app.js` or a tab module (with its
parts, such as `train_params.js` or `serve_form.js`) sends, regenerate the pinned
arguments with `UPDATE_FIXTURE=1 node ui/tests/live.test.js` and
`UPDATE_FIXTURE=1 node ui/tests/app_flows.test.js`, then run `cargo test`.
Each of the two is a driver that runs its topic parts (`live_*.test.js`,
`app_flows_*.test.js`, set up by `*_harness.js`) and keeps the fixture check.

### 10.8 Accessibility

What the page does for keyboard and screen-reader users:

- **Tab bar.** A WAI-ARIA tablist: `role=tab` buttons with `aria-selected` and
  `aria-controls`, `role=tabpanel` panels labelled by their tab, and a roving
  `tabindex` (only the selected tab is in the Tab order). Left and Right move
  to the neighbouring tab (wrapping) and open it, Home and End jump to the
  first and last.
- **Names.** Every field is inside a `<label>` that names it and every button
  has text or an `aria-label`; the loss charts are `role=img` with a label.
- **Announcements.** Toasts live in a polite `aria-live` region (an error toast
  is also `role=alert` and stays 15 s instead of 5). Each tab's status line is
  `role=status` and each inline error line `role=alert`. Progress bars and the
  system meters are `role=progressbar` with a live `aria-valuenow`. The engine
  log is a focusable `role=log` that is not read out as it grows.
- **Focus.** A 2 px yellow `:focus-visible` ring on every control (nothing sets
  `outline: none`). The two dialogs (Capable report, over-budget warning) are
  modal: Tab wraps inside, Esc closes them (the warning then counts as
  "Cancel"), and focus goes back to the button that opened them. Esc also
  hides a tooltip.
- **Colour.** The CSS variables are contrast-checked by `ui/tests/a11y_css.test.js`
  (a pure WCAG ratio function): text is at least 4.5:1 on every surface it sits
  on, field borders and the focus ring at least 3:1. The primary button uses a
  darker orange than the accent for that reason. Nothing relies on colour
  alone: toasts carry a check or cross, the connection dot is filled or hollow
  and has a spoken label, and a RAM figure that is over the limit says so in
  words.
- **Motion.** `prefers-reduced-motion: reduce` switches off the toast slide and
  the bar transitions.

Tests: `ui/tests/a11y_html.test.js` reads `index.html` and fails if a field has no
accessible name, a button has neither text nor a label, a tab does not match
its panel, or a status, error or progress element lacks its role;
`ui/tests/a11y.test.js` drives the tab keys, the roving tabindex, the toast roles,
the progress values, the connection dot and both dialogs' focus handling
against the stub DOM. These checks cannot show how a screen reader reads the
page or how the focus ring looks in the real window; that was not tested.

### 10.9 Remembered settings

The Studio keeps what you typed so the next start looks the way you left it:
every tab's field values (paths, numbers, switches, selects, the sampler
settings), the folder each Browse dialog last used (one for open, one for save,
one for folders) and the Evaluate table. It is stored in the webview's
`localStorage` under one versioned key (`ferrum-slm-studio:settings`, version
1), written 0.4 s after the last change and again when the window is hidden.

- **Never stored:** the raw, preview and held-out text boxes and the generated
  Modelfile (file contents), the Hugging Face token, and the "try anyway"
  switches that skip a safety check. A new text box or token field has to be
  added to the list in `ui/core/settings_fields.js` on purpose; `ui/tests/settings.test.js` fails
  until it is.
- **Evaluate table:** the result rows are stored, not HTML, and are rendered
  again through the escaping builder, so a hand-edited entry cannot inject
  markup.
- **Bad storage:** blocked, full or missing storage, damaged JSON, another
  version, wrong types, unknown fields and options that no longer exist are all
  ignored field by field; the page then simply shows its defaults.
- **Reset settings** (top bar) deletes the stored data, puts every field back to
  its starting value and empties the Evaluate table. Nothing on disk is touched.

`ui/tests/settings.test.js` (a driver plus `settings_module`, `settings_store` and
`settings_page.test.js`, set up by `settings_harness.js`) covers the round trip, the debounce and the flush on
hide, the folders, the never-stored fields (a leaked marker string is searched
for in the stored text), junk and throwing storage, and the whole flow through
the real page. A real webview's `localStorage` was not exercised.

### 10.10 Errors

Every command that fails rejects with one object, `{ code, message, hint }`
(`src/error.rs`):

| Field | What |
|---|---|
| `code` | `cancelled`, `busy`, `memory`, `not_found`, `path`, `network`, `invalid`, `model`, `io`, `internal` or `error` |
| `message` | The text the command always produced (it names the field and the value) |
| `hint` | One sentence on what to try next, the same for every message of a code |

The functions behind the commands still return plain strings; the wrapper
turns one into a `CmdError` and picks the code from what the message says
(`error::classify`, covered by a test over real messages). That keeps the
change at the IPC boundary, so a new message needs no new code: it falls under
`error` until a rule names it. The webview also accepts a plain string (an
argument error from Tauri itself, or a page running outside Tauri) and shows it
without a hint.

In the UI an error line shows the message, the hint under it and a
*Copy details* button (code, message, hint and time; the async clipboard API,
else a hidden textarea and `execCommand("copy")`). A message longer than 300
characters is cut with an ellipsis and a *Show full message* button; error
toasts are cut at 240. Long calls show a small spinner next to the status line:
Inspect and Run on the GGUF tab, Export, Fine-tune, Evaluate, Generate and the
Capable check (which stops with `prefers-reduced-motion`, the status text
carries the meaning). Downloads and *Clean* report progress (`download-progress`, `clean-progress`); the
*Source URL* box does not. With *Strip Project Gutenberg boilerplate* ticked, *Clean*
counts the bytes left after the strip while the bar's total is the raw text, so the bar
stops short and jumps to 100 % when the command finishes. The progress bar and the
other GUI additions were tested against the stub DOM and the mock runtime, not
click-tested in a window.

`ui/tests/errors.test.js` covers the reading, truncation, details text, both copy
paths, and the whole display through the real page; `src/error.rs` and the
headless IPC tests cover the wire shape and the codes. The clipboard and the
spinner were not seen in a real window.

---

## 11. Deploying models

A trained model is one self-contained `.gguf` file (GGUF v3, `gpt2`
architecture). It carries weights, metadata, and, for BPE models, the
tokenizer. There is nothing else to ship, and the same file runs in Ferrum
(native and WASM), in llama.cpp, in Ollama, and in LM Studio
([§9.5](#95-running-ferrum-models-in-llamacpp-ollama-and-lm-studio)).

### 11.1 Native (server, desktop, edge box)

```bash
cargo build --release -p slm_cli
scp target/release/train_transformer model.gguf user@host:/opt/ferrum/
ssh user@host /opt/ferrum/train_transformer generate /opt/ferrum/model.gguf "prompt" --chars 200
```

To embed inference in your own service, depend on `ferrum_core` and call
`GenerativeSLM::load` and `generate`, with no model server, or run
`ferrum-serve` ([§9.7](#97-serving-ferrum-serve)) for an HTTP interface (it serves
imported Llama/Qwen GGUFs too). Set
`FERRUM_NUM_THREADS` to bound CPU use per process.

### 11.2 Embedded and constrained targets

- int8 models are typically tens of kilobytes for sub-megabyte parameter
  counts. Use `to_bytes_quantized_int4()` to halve that again.
- Build with the workspace `release` profile (LTO, one codegen unit).
- On single-core or timing-sensitive targets, set `FERRUM_NUM_THREADS=1` for
  fully serial, predictable execution.

### 11.3 In the browser (WebAssembly)

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.122
bash scripts/build_wasm.sh        # → slm_wasm/pkg/{slm_wasm.js, slm_wasm_bg.wasm}
```

Serve `pkg/` and your `model.gguf` from any static host. There is no backend,
and the visitor's input never leaves their machine. The bindings load Ferrum's own
models only; an imported Llama/Qwen GGUF runs natively (`run-gguf`, `ferrum-serve`,
[§9.7](#97-serving-ferrum-serve)), not in the browser.

```js
import init, { Slm } from "./pkg/slm_wasm.js";
await init();
const bytes = new Uint8Array(await (await fetch("model.gguf")).arrayBuffer());
const slm = new Slm(bytes);                       // a Ferrum GGUF text model, BPE or character-level
const info = JSON.parse(slm.info());              // { params, vocab, context, quant, tokenizer: "bpe" | "char" }
const ids = slm.encode("the cat");                // Uint32Array, same ids as the CLI
slm.decode(ids);                                  // "the cat"
const out = slm.generate(
  "the cat",   // prompt
  40,          // max_tokens
  0.8,         // temperature (0 = greedy)
  0,           // top_k (0 = off)
  1.0,         // top_p (1 = off)
  1.0,         // repetition_penalty (1 = off)
  42,          // seed (0 to 4294967295: a u32, so a CLI --gen-seed above that has no browser twin)
  ["."],       // stop strings: generation ends before the first one
);
const logp = slm.score("the cat sat");            // rolling log-probability of the whole text
```

`generate` returns only the continuation, and its text equals the CLI's for the
same model and seed: `train_transformer generate model.gguf "the cat"
--max-tokens 40 --temp 0.8 --gen-seed 42 --stop "."` prints the prompt
followed by the same text (a native test compares the two paths on tiny BPE
and character-level models, f32 and int8). Bad arguments (a negative
temperature, `top_p` outside (0, 1], a character the character-level
vocabulary lacks) and a file that is not a Ferrum text model throw an
`Error`. The seed is 32 bits here; the CLI's `--gen-seed` is 64 bits and gives
the same text for values below 2^32.

Streaming. `generate` blocks until it is done, which freezes a page for the
length of the completion. `start` takes the same eight arguments and
`next_chunk` hands back the text piece by piece (`undefined` at the end), so
the caller can show it as it arrives or stop:

```js
slm.start("the cat", 40, 0.8, 0, 1.0, 1.0, 42, []);
for (let c; (c = slm.next_chunk()) !== undefined; ) out.textContent += c;
slm.tokens_generated();                           // tokens produced by the latest start
slm.cancel();                                     // abandon a generation early
```

The chunks concatenate to exactly what `generate` returns for the same
arguments, and a stop string is never delivered. A chunk is never empty: a
half-finished UTF-8 character or a possible stop-string prefix waits for the
next one. `start` replaces a generation in progress. WASM has no threads, so
run the model in a Web Worker to keep the page responsive: `slm_wasm/demo/worker.js`
is a plain module worker (no build step) that loads the model, pulls chunks in
30 ms slices so that a `cancel` message gets through, and posts them back. The
messages are documented at the top of the file:

```js
const w = new Worker("worker.js", { type: "module" });   // next to pkg/
w.onmessage = ({ data: m }) => { if (m.type === "chunk") out.textContent += m.text; };
w.postMessage({ type: "load", bytes }, [bytes]);        // bytes: ArrayBuffer of the .gguf
w.postMessage({ type: "generate", id: 1, prompt: "the cat", max_tokens: 40,
  temperature: 0.8, top_k: 0, top_p: 1, repetition_penalty: 1, seed: 42, stop: [] });
w.postMessage({ type: "cancel" });
```

**Testing the wasm module.** The unit tests run the same Rust natively against
the library. `slm_wasm/tests/node.rs` runs the compiled `.wasm` itself under
Node with `wasm-bindgen-test`: it loads a tiny model built inside the test (random weights: training needs a clock, which the target lacks),
and checks `encode`, `decode`, `generate`, the streaming calls, `score` and the
`JsError` paths, against the library and against values a native run gave. It
needs `wasm-bindgen-cli` 0.2.122 (the runner must match the crate version) and
is skipped by `cargo test --workspace`, which builds it as an empty file:

```bash
cargo install wasm-bindgen-cli --version 0.2.122            # once; optional
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
  cargo test -p slm_wasm --target wasm32-unknown-unknown --release --test node
```

**Demo page.** `slm_wasm/demo/` is a complete page with no framework and no
build step beyond `build_wasm.sh`: `index.html`, `demo.js`, `style.css` and the
worker. `build_wasm.sh` copies the built `pkg/` to `slm_wasm/demo/pkg/`; serve
the folder over http (a module worker does not load from `file://`):

```bash
bash scripts/build_wasm.sh
python3 -m http.server -d slm_wasm/demo 8000      # http://localhost:8000/
```

Pick or drop a Ferrum `.gguf` (or open `/?model=model.gguf` for a file on the
same server), write a prompt, set temperature, top-k, top-p, max tokens and
seed, and press Generate. The text streams in; Stop cancels. The page shows
the model's size, the token count and tokens per second when the run ends, and
any error. The page carries a strict Content-Security-Policy
(`default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; ...`): no inline
script, style or handler, which `slm_wasm/demo/demo.test.js` guards. If you
serve it with your own CSP header, the worker needs `'wasm-unsafe-eval'` too.
`node slm_wasm/demo/demo.test.js` and `worker.test.js` need nothing installed.

`TransformerSLMModel` is the low-level class for token ids, for example to draw
attention heat-maps. It takes and returns ids only:

```js
import init, { TransformerSLMModel } from "./pkg/slm_wasm.js";
const model = new TransformerSLMModel(bytes);
let probs = model.prime(new Float32Array(contextIds)); // KV-cached: prime once…
const next = model.sample_from_probs(probs, 0.7, Math.random());
probs = model.predict_next_cached(next);               // …then one token at a time
const attn = model.get_last_attention_weights();       // [heads × T × T] for visualization
```

Its other methods are `predict_next` (full forward), `metadata`, `num_heads`,
`vocab_size`, `context_len`, `num_layers`, `cached_len`, `entropy`, and
`top_k_indices`. WASM runs single-threaded but is otherwise the same engine. An id in the `Float32Array` is rounded to the nearest integer; a negative, NaN or
out-of-vocabulary id is an error (before 2026-11-05 a negative or NaN id silently read as
token 0).

### 11.4 Air-gapped deployment

Train on a connected machine, then carry the single `model.gguf` and the static
binary in on physical media. Nothing is fetched at runtime, so there is nothing
to update in the field.

### 11.5 Versioning and compatibility

- FINF `.bin` files do not load. Retrain, or convert with an older Ferrum
  release. Status §7 has the full list of breaking changes.
- Models are GGUF v3 with `ferrum.format = 1`. A future format change will bump
  that number.
- `TransformerConfig` grows only by fields with defaults. Use
  `..TransformerConfig::default()`.
- The file fully determines architecture, vocabulary, and tokenizer, so there
  is no version skew between a model and its config.

---

# Part III — Reference

## 12. Library API reference

### 12.1 Tensors, ops, and parallelism

`Tensor` is a flat `Vec<f32>` plus a shape (`Tensor::row`, `Tensor::matrix`,
`matrix_dims()`). The `ops` module provides matmul, a fused cache-tiled
`linear_forward`, packed `qlinear` (int8/int4), `softmax_rows`, and
`argmax_rows`.

The matmul kernels split output rows across a **persistent worker pool**
(`parallel`). It is built only on `std` threads, channels, and `Arc`, with no
`unsafe`. Workers are spawned once and reused, so generation pays no per-call
thread-creation cost. A matmul of 20 million multiply-adds or more skips the
pool: it runs on scoped threads that borrow the operands and write straight
into the output (`run_scoped`), which saves the operand copies
([§2.2.1](#221-what-is-used-and-what-was-tried-and-not-kept)). Single-token decode (`m = 1`) cannot be split by rows,
so the quantized path splits the GEMV **by output column** (`run_1d`). The
worker count comes from `std::thread::available_parallelism()`; override it
with `FERRUM_NUM_THREADS` and query it with `ferrum_core::num_threads()`. Small
workloads and `wasm32` run serially. Splitting never changes per-element
arithmetic, so results are bit-identical at any thread count.

### 12.2 Layers

All layers implement `Layer` (`forward`, `name`, `as_any`) and compose into
`Sequential`.

| Layer | Forward |
|---|---|
| `Linear` | `y = xW + b`; may hold a packed `Arc<QWeight>` consumed by `qlinear` without f32 expansion |
| `ActivationLayer` | element-wise ReLU, Softmax, … |
| `LayerNorm` | per-row normalization with learned γ/β |
| `Embedding` | token + positional lookup |
| `Flatten` | `[T, D]` → `[1, T·D]` |
| `TransformerBlock` | causal multi-head self-attention + FFN |

`KvCache` stores past keys and values per block for O(context)-per-token
generation.

### 12.3 Training primitives

- **`TransformerNet`**: the trainable causal transformer.
  - Setters: `set_qat`, `set_weight_decay`, `set_dropout`, `set_grad_clip`,
    `set_lr_schedule`, `set_weight_tying`, `set_window_stride`.
  - `save_checkpoint(&rng)` and `load_checkpoint(bytes)` serialize the full
    training state.
  - `to_inference()` returns a `Sequential`.
- **Epoch drivers**:
  - `train_transformer_epoch(net, tokens, batch, &adam, rng)` runs serially.
  - `train_transformer_epoch_threaded(…, threads)` shards each minibatch
    across threads.
  - `train_transformer_steps(…, threads, max_steps, &mut on_step)` runs one
    epoch capped at `max_steps` optimizer steps and calls
    `on_step(&net, &rng)` after each step (the hook used for budgets and
    checkpoints).
- **Optimizers**: `Sgd` (optional momentum), `Adam`, AdamW decay
  (`Adam::with_weight_decay`), `clip_grad_norm`, and `LrSchedule::{warmup_cosine,
  warmup_linear}` with `LrDecay`.
- **Losses**: `softmax_cross_entropy`, `mse`.

### 12.4 `GenerativeSLM`

`GenerativeSLM` wraps a `Sequential`, a `Normalizer`, and `ModelMetadata`.

| Group | Methods |
|---|---|
| Train | `train_transformer_config`, `train_transformer_config_threaded`, `train_transformer_config_validated`, `load_or_train`; legacy positional `train_transformer[_with_callback / _threaded_with_callback]` |
| Generate | `generate`, `generate_with`, `generate_continuation[_with]`, `generate_stream[_with]`, `generate_until`, `generate_stream_until`, `generate_tokens` (token budget, stop strings, returns the stop reason) |
| Evaluate | `evaluate(text) -> Evaluation { num_predictions, cross_entropy, bits_per_token, perplexity }`; `score(context, continuation)` and `score_rolling(text)` return `Score { logprob, n_tokens, greedy }` (§8.3) |
| Persist | `to_bytes` (f32), `to_bytes_quantized` (int8), `to_bytes_quantized_int4`, `save` (int8), `save_int4`, `load`, `from_bytes` |

`SamplingParams { temperature, top_k, top_p, repetition_penalty, cancel }`
(build it with `..SamplingParams::default()`; `cancel` is the cooperative stop
flag of §7.1, ignored by `==`); `SamplingParams::with_temperature(t)` reproduces
temperature-only sampling. `Generation { text, n_tokens, stop_reason, cancelled }`.

### 12.5 The BPE tokenizer

```rust
use ferrum_core::ByteBpeTokenizer;

let mut tok = ByteBpeTokenizer::train(corpus, 4096)?;   // learns up to vocab-256 merges
let ids  = tok.encode("lowest news");
assert_eq!(tok.decode(&ids), "lowest news");
let state = tok.encode_state();                          // "a,b;c,d;…" (+ "\n" + specials)
let tok2  = ByteBpeTokenizer::from_state(&state)?;
let [bos, eos, pad, unk] = tok.add_standard_special_tokens();
let framed = tok.encode_framed("text", true, true);      // <bos> … <eos>
```

Text is pre-split with the GPT-2 regex that llama.cpp uses
(`tokenizer.ggml.pre = "gpt-2"`), so merges never span a word boundary and
llama.cpp tokenizes prompts exactly as Ferrum does. Encoding is rank-based,
applying the earliest-learned merge first. `<|endoftext|>` is always a
reserved special token, counted in the vocabulary size; the literal string
encodes to that one id.

### 12.6 Quantization

Symmetric int8: `value ≈ i8 × scale`, `scale = max|value| / 127`, per tensor
or **per channel** (one scale per output row).

- `fake_quantize_int8` and `fake_quantize_int8_per_channel` snap values onto
  the grid in place (used by QAT).
- The weight-snapping grid used by Ferrum's own models is GGUF **Q8_0**
  (blocks of 32 along each weight row with an f16 scale, §12.7). Matrices whose
  row length is not a multiple of 32 stay f32, and non-finite tensors are left
  untouched. The per-tensor and per-channel helpers above serve the imported
  Llama stack.
- `QWeight` holds int8 or int4 weights packed in memory. int4 uses a
  **split-half** layout: byte `b`'s low nibble is column `b` and its high
  nibble is column `half + b`. That makes each nibble lane unit-stride, so the
  decode loop autovectorizes like int8. An interleaved layout ran several
  times slower.

### 12.7 The Ferrum GGUF format

Every file Ferrum writes is GGUF v3. There are five kinds.

| Kind | `general.architecture` | Runs in llama.cpp |
|---|---|---|
| BPE transformer SLM (what `train` writes) | `gpt2` | Yes |
| Generic Ferrum model (character-level SLMs, ferrum-ml tabular MLPs) | `ferrum` | No |
| Training checkpoint | `ferrum-checkpoint` (`ferrum-llama-checkpoint` for Llama fine-tunes) | No |
| Reusable tokenizer file | `ferrum-tokenizer` | No |
| Pre-tokenized corpus (`tokenize`) | `ferrum-tokens` | No |

#### The GPT-2 layout

Ferrum's own transformer matches GPT-2: learned absolute positions, pre-LayerNorm
(epsilon 1e-5, with bias), dense multi-head attention with biases, a **GELU**
feed-forward block (the tanh approximation llama.cpp uses as `ggml_gelu`), and
an LM head **without a bias**.

Metadata that llama.cpp reads:

| Key | Type | Value |
|---|---|---|
| `general.architecture` | string | `gpt2` |
| `gpt2.context_length`, `gpt2.embedding_length`, `gpt2.block_count`, `gpt2.feed_forward_length`, `gpt2.attention.head_count` | u32 | model dimensions |
| `gpt2.attention.layer_norm_epsilon` | f32 | 1e-5 |
| `tokenizer.ggml.model` | string | `gpt2` |
| `tokenizer.ggml.pre` | string | `gpt-2` |
| `tokenizer.ggml.tokens`, `.merges`, `.token_type` | arrays | the vocabulary in GPT-2 bytes-to-unicode form |
| `tokenizer.ggml.bos_token_id`, `.eos_token_id` | u32 | both the id of `<|endoftext|>` |
| `tokenizer.ggml.add_bos_token`, `.add_eos_token` | bool | false |
| `general.file_type` | u32 | 0 all F32, 7 mostly Q8_0, 2 mostly Q4_0 |
| `general.quantization_version` | u32 | 2 |

Tensors (GGML dims `[ne0, ne1]`):

| Tensor | Dims |
|---|---|
| `token_embd.weight` | `[n_embd, n_vocab]` |
| `position_embd.weight` | `[n_embd, n_ctx]` |
| `blk.N.attn_norm.{weight,bias}` | `[n_embd]` |
| `blk.N.attn_qkv.{weight,bias}` | `[n_embd, 3·n_embd]` and `[3·n_embd]`, ordered Q, K, V |
| `blk.N.attn_output.{weight,bias}` | `[n_embd, n_embd]` and `[n_embd]` |
| `blk.N.ffn_norm.{weight,bias}` | `[n_embd]` |
| `blk.N.ffn_up.{weight,bias}` | `[n_embd, n_ff]` and `[n_ff]` |
| `blk.N.ffn_down.{weight,bias}` | `[n_ff, n_embd]` and `[n_embd]` |
| `output_norm.{weight,bias}` | `[n_embd]` |
| `output.weight` | `[n_embd, n_vocab]`; **omitted when the head is tied** (llama.cpp falls back to `token_embd`) |

Ferrum stores weights as row-major `[in, out]`, so they are written transposed.
This is why `--tie` shrinks the file as well as the parameter count.

#### Ferrum extras

Keys in the `ferrum.` namespace are ignored by llama.cpp.

| Key | Type | Meaning |
|---|---|---|
| `ferrum.format` | u32 | 1 |
| `ferrum.quant` | string | `f32`, `int8`, or `int4` |
| `ferrum.metadata` | string | `ModelMetadata` JSON: task, class names, dimensions |
| `ferrum.normalizer` | string | Normalizer state (empty for SLMs) |

`train_transformer info` reads these. It also describes a `.fckp` training checkpoint
(vocab, context, embed, heads, hidden, blocks, step), a `.flck` fine-tune checkpoint, a token
file (tokens, documents, vocab, EOS id, tokenizer hash), a tokenizer file (vocab, merges; it
used to be reported as an unrunnable architecture) and an imported llama/qwen GGUF
(architecture, layers, dims, heads, vocab, quantization, parameters, context,
tokenizer) from the header alone, without loading the weights. A GPT-2 GGUF that Ferrum did not write
also loads, with its metadata rebuilt from the `gpt2.*` keys.

#### Quantization rules

| Type | Used for |
|---|---|
| F32 | `quant = f32`; all 1-D tensors (biases, LayerNorm); `position_embd`; and any matrix whose row length (`ne0`) is not a multiple of 32 (stored exactly, never as F16) |
| Q8_0 | `int8`: blocks of 32 values along each weight row, one f16 scale per block |
| Q4_0 | `int4`: same block size, 4 bits per value; lossy |

- Q8_0 and Q4_0 need the row length (`ne0`, the input width) to be a multiple of
  32. Keep `--embed`, `--hidden`, and `--vocab` multiples of 32 so every matrix
  quantizes. The 507,552-parameter reference is built that way.
- `position_embd` stays F32 when quantizing, following llama-quantize.
- Because ineligible tensors are F32, an int8 file reloads bit-identically for
  **every** tensor.
- Loaded Ferrum GGUF weights are dequantized to f32 in memory. The packed
  int8/int4 kernels are for imported Llama models.

#### QAT equals Q8_0

Quantization-aware training simulates **Q8_0 exactly**: 32-element blocks along
each weight row, the scale computed as `max|x| / 127` and rounded to f16, and
values rounded to int8. Because the training step and the file writer share one
encoder, an int8 file reloads **bit-identically** to the model you trained.
`evaluate()` returns the same numbers before and after saving. **QAT is int8
only.** int4 export is lossy and is applied after training.

#### Tokenizer

The tokenizer is byte-level BPE. Text is pre-split with the GPT-2 regex that
llama.cpp uses for `tokenizer.ggml.pre = "gpt-2"`, and tokens and merges are
stored in the GPT-2 bytes-to-unicode form. `<|endoftext|>` is registered as a
special token during BPE training and **is always reserved**, so every model has
a real `eos_token_id`. The literal string `<|endoftext|>` in text encodes to
that one id.

#### The generic codec (not runnable in llama.cpp)

Character-level SLMs and ferrum-ml tabular classifiers do not fit the GPT-2
layout. They use a generic layer list: `ferrum.layer_count`,
`ferrum.layer.{i}.type` (`linear`, `activation`, `flatten`, `embedding`,
`layernorm`, `transformer_block`), per-layer dimension keys, and `l{i}.*`
tensors, with matrices in F32, Q8_0, or Q4_0 under the same 32-wide rule. These
are valid GGUF, so general GGUF tools can read their metadata, but llama.cpp
cannot run them: it has no MLP-classifier architecture and no character-level
tokenizer.

#### Checkpoints and the tokenizer file

A training checkpoint is a GGUF container with `ferrum.ckpt.version = 1`, the
scalar settings (`vocab`, `context`, `embed`, `heads`, `hidden`, `blocks`,
`qat`, `tie`, `step`, `rng`), and three f32 tensors per parameter (`p{i}.data`,
`p{i}.m`, `p{i}.v`: the weights and the two Adam moments). A tokenizer file holds
`tokenizer.ferrum.state`. Both are for Ferrum only. Checkpoints written before
this change (magic `FCKP`) do not load; the error tells you to retrain. Old
tokenizer files in the `256;257...` text form are also rejected.

#### The token file

`tokenize` writes `general.architecture = ferrum-tokens` with `ferrum.tokens.version
= 1`, `vocab_size` (u32), `token_count` and `document_count` (u64), an optional
`eos_id` (u32) and `tokenizer_sha256` (string), and one 1-D tensor `tokens` of
`token_count` ids: GGML type I16 (25) when `vocab_size <= 32768`, else I32 (26). The
reader seeks into the tensor data and reads one window at a time, so the file is
never loaded whole ([§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files)).

Files are written atomically. The loader bounds-checks every dimension before it
allocates, and a file that is valid GGUF but not a Ferrum model (for example a
Llama GGUF), or a truncated file, gives a `Format` error rather than a panic.

### 12.8 GGUF reader, tokenizer, runner, trainer, writer

| Module | Key API | Notes |
|---|---|---|
| `gguf` (directory: `format`, `cursor`, `header`, `tensors`, `dequant`, `llama`) | `Gguf::from_path` (in memory), `Gguf::open` (streamed via `Mutex<File>`, no mmap), `load_llama(QKind)`, `load_llama_prec(None)` | GGUF v2/v3; checked offsets, EOF guards, rejects nested arrays and absurd counts; numeric metadata arrays are held at their on-disk width (`MetaValue::Nums`, 1-8 bytes per element, not 32) and a count beyond the bytes left in the file is rejected before allocating |
| `gguf_tokenizer` | `GgufTokenizer::from_gguf`, `encode`, `decode` | BPE exact; SPM decode exact, encode greedy longest-match |
| `llm` | `LlamaModel::{forward, generate, generate_cancellable, set_rope_scaling}`, `LlamaConfig`, `RopeType`, `RopeScaling` | RMSNorm, RoPE (Norm and Neox; `rope_freqs` factors and linear scaling), GQA + KV cache, SwiGLU; cached decode verified row-for-row against the full forward |
| `llm_train` | `LlamaTrainer::{new, set_lr, set_lr_schedule, set_grad_clip, train_step, train_batch, finetune_epoch_threaded, save_checkpoint, load_checkpoint_into}` | finite-difference-checked backward pass; AdamW; `.flck` checkpoints; rejects quantized weights |
| `gguf_write` | `GgufBuilder`, `write_llama_gguf`, `LlamaModel::write_gguf`, `GgufQuant` | byte-exact GGUF v3; encoders are exact inverses of the decoders (verified round trip) |
| `token_file` | `write_token_file`, `TokenSink::push`, `TokenFile::{open, read_window, len}`, `is_gguf_file`; `GenerativeSLM::{train_transformer_tokens, train_transformer_tokens_validated}` | the `ferrum-tokens` corpus file and streamed training, bit-identical to in-memory training ([§6.11](#611-corpora-larger-than-ram-tokenize-and-token-files)) |
| `chat_format` | `ChatFormat::{ChatMl, Llama3, Llama2Inst, Zephyr}`, `detect`, `render`, `stop_token` | single-turn instruct formatting |

---

## 13. Performance and benchmarks

All numbers were measured on this project on 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz (4 cores / 8 threads, 15 GiB) on
2026-10-26. They are medians of three runs of release builds made with the low-memory
settings (no LTO, 16 codegen units), CPU only, with the desktop session running, so
treat them as indicative; a shipped build and an idle machine are somewhat faster.
The logs behind them, and the earlier builds used for the before and after
comparison, are described in [Samples §9](SAMPLES.md#9-benchmarking).

### 13.1 Determinism (verified)

- `cargo test -p slm_cli --release --test determinism` trains, generates, and
  evaluates through the CLI at `FERRUM_NUM_THREADS=1` and `4` (with `--threads`
  fixed) and requires identical bytes.
- The same training config produced byte-identical models twice (Samples 1, and
  again in Sample 2's lock check). Changing the data-parallel shard count changes
  low bits of the weights ([§6.8](#68-multi-threading-and-determinism)); the
  matmul pool size alone does not.

### 13.2 End-to-end scaling

Measured with `scripts/bench_slm.sh` on the 507,552-parameter reference model
(`FERRUM_NUM_THREADS` sets the matmul pool and, with `--threads` auto, the
number of training workers):

| `FERRUM_NUM_THREADS` | Train tokens/s (range of 3) | Speedup | Eval s | Generate ms/token | Held-out perplexity |
|---|---|---|---|---|---|
| 1 | 2,900 (2,799 to 3,322) | 1.00× | 2.28 | 0.256 | 81.70 |
| 2 | 6,058 (5,351 to 6,256) | 2.09× | 1.71 | 0.260 | 76.46 |
| 4 | 6,764 (5,857 to 7,810) | 2.33× | 1.91 | 0.309 | 78.70 |
| 8 | 7,090 (4,918 to 7,407) | 2.44× | 1.55 | 0.291 | 74.24 |

Small models scale poorly. Much of a training step is serial (softmax, small
per-head matmuls, the optimizer), and generation is a chain of small dependent
matmuls, so eight threads give 2.4× on training, 1.5× on
evaluation, and nothing on generation. The one-thread row runs the serial trainer; two workers
overlap some of its serial work, which is why the step from 1 to 2 threads is
larger than 2×. Larger models, where big matmuls dominate, approach the kernel
ceiling below. For faster generation, prefer a BPE vocabulary (fewer steps per
character) and a smaller network over more cores.

### 13.3 Kernel throughput (synthetic ~1B-class shapes)

| Square GEMM | 8 threads (GFLOP/s) | 1 thread (GFLOP/s) | Speedup |
|---|---|---|---|
| 256² | 69.4 | 21.6 | 3.2× |
| 512² | 51.4 | 17.7 | 2.9× |
| 1024² | 42.0 | 14.2 | 3.0× |
| 2048² | 40.3 | 13.6 | 3.0× |

The cache-tiled kernel with a 4×8 register tile holds about 40 GFLOP/s at 2048²
on 8 threads, and 14 on one. The kernels use no explicit SIMD (`unsafe` is
forbidden, so there are no intrinsics) and rely on what the compiler
auto-vectorizes. Building with `RUSTFLAGS="-C target-cpu=native"` raised the 2048² rate from 32.7 to 54.9 GFLOP/s (median of three back-to-back runs of each build), but it did not speed up the reference model: training ran at 6,004 tokens/s against 6,542 for the default build (medians of three, same perplexity), because its matmuls are small. A native build also ties the binary to one CPU, so the shipped build does not use it.

**f32 decode GEMV** (`m = 1`) runs serially at any thread count, at 8.0 GB/s (2048×2048), 7.5 (2048×8192), 5.2 (8192×2048), 4.6 (2048×32000)
of weights streamed on 8 threads. A synthesized f32 1B decode step reaches
**1.2 tokens/s** at 8 threads and 0.9 at one thread.

### 13.4 Quantized decode and the GGUF runner

| Synthesized 1B decode step | f32 (8 threads) | int4 (8 threads) | int4 (1 thread) |
|---|---|---|---|
| ms/token | 807 | **150** | 253 |
| tokens/s | 1.24 | **6.68** | 3.95 |
| Bytes streamed per token | 3.48 GB | 0.44 GB | 0.44 GB |

- **int4** is the right default for the GGUF runner: about 5.4× f32 on 8 threads, at half
  int8's RAM.
- **int8** is faster per call on three of the four shapes measured (for example
  `ffn up`: 1002 µs int8 against 1335 µs int4, at 8 threads), because there is no nibble
  unpack. Choose it when RAM is ample.
- The column split spreads the `m = 1` GEMV across cores for both.
- Net result for a 1B model: about 6.7 tokens/s decode. Prefill is compute-bound:
  at the measured 40 GFLOP/s, 2 FLOPs per parameter per token comes to about
  25 s for 512 tokens and 102 s for 2,048 (an estimate from the GEMM rate, not a measurement).

### 13.5 Feasibility at 1B and beyond

Two rules of thumb set the limits. A forward pass costs about 2·N FLOPs per
token, and decode streams every weight once per token. A training step costs
about 6·N·T FLOPs and needs about 16 bytes per parameter resident.

| | 1B model on this machine |
|---|---|
| **Load** | Yes for supported quants: about 0.5 GB int4 plus the f32 token embedding; 2–3.5 GB peak during import. 7B F16 sources do not fit the no-mmap path. |
| **Run** | Yes, slowly (above) |
| **Fine-tune / train** | **No.** Optimizer state alone is about 16 GB, and 100M tokens through 1B parameters would take about 172 days at the measured 40 GFLOP/s. |

### 13.6 Reproducing

```bash
cargo build --release -p slm_cli
cargo bench --bench gemm                          # auto threads
FERRUM_NUM_THREADS=1 cargo bench --bench gemm     # serial
cargo bench --bench gemm -- 512 1024 4096         # custom GEMM sizes
scripts/bench_slm.sh data/prepared/train.txt      # train / eval / generate speed (corpus path relative to where you run it)
scripts/coverage.sh --rust --fail-under 98        # line coverage (cargo-llvm-cov); also --gui, --js, --py, --all; reports in target/coverage/
for t in 1 2 4 8; do FERRUM_NUM_THREADS=$t target/release/train_transformer \
  generate model.gguf "a long enough seed text here" --chars 2000 --gen-seed 42 > out_$t.txt; done
md5sum out_*.txt                                  # identical
```

---

## 14. Working with any language

The byte-level tokenizer starts from all 256 byte values, and every UTF-8 text
is made of them. So **any language, script, or emoji round-trips exactly**,
with no `<UNK>` token. This is the same design GPT-2 introduced and GPT-4 still
uses.

- Train on any language. Use BPE (`--vocab ≥ 256`) rather than
  character-level for scripts with large alphabets.
- Mixed scripts, code, and emoji-heavy chat logs all encode cleanly.
  Streaming never shows a half-character.
- Imported GGUF models bring *their own* tokenizer. Their language coverage is
  whatever they were trained on.

**Caveats.** The model learns only what is in the corpus: English text does
not teach French. In some scripts one visible character is several bytes, so a
short corpus may have fewer tokens than expected and hit the "corpus must be
longer than the context window" error. The fix is more text, a smaller
context, or a smaller vocabulary. Languages without spaces benefit from a
larger vocabulary. Right-to-left scripts are stored correctly; how they
display is up to your terminal or app.

---

## 15. Use cases and applications

Ferrum fits wherever a **small, self-contained, predictable model must run
without a GPU, a Python runtime, or a network connection**.

| # | Use case | Why Ferrum fits |
|---|---|---|
| 1 | Offline text generation on edge devices | One `.gguf`, CPU only, about 3× smaller via int8 (30% of the f32 file for the reference model), nothing to install |
| 2 | Running and fine-tuning small open models offline | GGUF import with its own tokenizer, AdamW fine-tune, export back to GGUF; private but slow (a few tokens/s at 1B) |
| 3 | Domain autocomplete (shell history, logs, code, templates) | BPE captures flags, paths, and identifiers; deterministic suggestions; millisecond latency |
| 4 | Privacy-preserving on-device modeling | Nothing leaves the machine; no telemetry; auditable code |
| 5 | In-browser demos (WASM) | `slm_wasm` runs models client-side with no backend or API key |
| 6 | Reproducible research and teaching | Readable forward and backward pass; bit-for-bit reproducible on one platform (not across operating systems) |
| 7 | Embedded and resource-constrained systems | Kilobyte-scale int8/int4 models; serial, predictable timing |
| 8 | Air-gapped and field deployments | One file plus a static binary; nothing to fetch or update |
| 9 | Cheap, horizontally scaled CPU inference | Embed `ferrum_core` in a Rust service with no model server |
| 10 | Rapid prototyping | Compare tokenizers, contexts, and sizes in minutes with identical APIs |

(Tabular classification and regression now live in the sibling **ferrum-ml**
project.)

**A starter project.** Train a small BPE transformer on your own shell history
and you have a private, offline command autocomplete. That exercises every
strength above.

**The decision rule:** use CPU-bound inference when the model is small, the
task is narrow, and the value lies in being local, private, offline, cheap,
deterministic, or embeddable. Do not use it when the value depends on a large
model's breadth, real-time responses from a big model, or reliable open-ended
reasoning.

| Situation | CPU-bound inference? |
|---|:-:|
| Keyword spotting, sensor anomaly detection on a device | ✅ Excellent |
| Private, offline autocomplete or classification | ✅ Excellent |
| Teaching how models work, reproducible research | ✅ Excellent |
| A small open model offline for a private demo | ✅ Workable (slow) |
| Browser "try it yourself" demo | ✅ Good |
| Interactive chat with a ChatGPT-class model | ❌ Use a GPU or cloud |
| High-throughput serving of a large model | ❌ Use accelerators |
| Reliable facts or logic from a tiny model | ❌ Wrong tool entirely |

This niche is real and growing under the names *edge AI* and *TinyML*. One
documented ESP32-S3 deployment ran inference in about 113 ms at about 5.8 mA,
enough for a week on battery.

---

## 16. FAQ

**Does it need a GPU?** No, and it never uses one, even if one is present.

**What dependencies does it have?** `ferrum_core` has two pure-Rust Unicode-table crates
(`unicode-general-category`, `unicode-normalization`); `slm_cli` adds `sha2` and `serde_json`,
`slm_server` adds `axum`/`tokio`/`serde`/`serde_json`/`sha2`. `slm_wasm` uses `wasm-bindgen`, and the GUI uses Tauri plus a few helper crates
([§2.2.1](#221-what-is-used-and-what-was-tried-and-not-kept)).

**Character-level or BPE?** BPE (`--vocab 512–4096`) for real text,
multilingual text, or anything long. Character-level (`--vocab 0`) for tiny
corpora and maximum transparency.

**Where does the tokenizer live?** Inside the model file (the `tokenizer.ggml.*`
keys). With `--tokenizer`, it is also saved to disk as its own GGUF file so
later runs reuse it.

**Is BPE compatible with QAT?** Yes. Tokenization changes only the token
stream. QAT acts on the weights.

**How big are the models?** int8 files are about one byte per parameter plus
small f32 tensors, so a 1M-parameter model is about 1 MB. int4 is about half
that.

**Why does one epoch take so long?** If you passed `--stride 1`, each epoch
trains on every token about `context_len` times. Use the default stride, and
prefer `--tokens` to `--epochs` for real runs.

**Training crashed after hours. Did I lose everything?** Not if you used
`--checkpoint`. Re-run with `--resume <file>`. To stop a long run yourself
without losing it, use `--max-seconds` or create `<model>.stop` (§6.6).

**Can it run models I downloaded?** Llama/Qwen GGUFs, yes
([§9.1](#91-running-run-gguf)). Other architectures are rejected.

**Can llama.cpp, Ollama, or LM Studio run the models I train?** Yes, if they are
BPE models (`--vocab 256` or more): they are `gpt2`-architecture GGUF files
([§9.5](#95-running-ferrum-models-in-llamacpp-ollama-and-lm-studio)).
Character-level models are not.

**Can I get the probabilities of a text, or serve a model?** Yes: the
`score` library API ([§8.3](#83-the-scoring-api)) and `ferrum-serve`
([§9.7](#97-serving-ferrum-serve)).

**Can I fine-tune them?** Yes, with full AdamW at f32. That works up to about
135M parameters comfortably on 16 GB. 1B is out of reach (about 16 GB of
optimizer state alone).

**Can it write GGUF?** Yes: `export-gguf` produces files that run in
llama.cpp, ollama, and LM Studio.

**Does `--chars` count characters or tokens?** Characters, for both
tokenizers.

**"Corpus must be longer than the context window"?** BPE compresses, so a
short or repetitive corpus may have too few tokens. Use more text, a smaller
`--context`, or a smaller `--vocab`.

**Is it deterministic?** Yes. Training, tokenizer learning, and generation are
deterministic for a fixed seed and configuration, and identical across matmul
thread counts.

**Will my old models load?** No. FINF `.bin` files, `FCKP` checkpoints, and
old tokenizer files no longer load (deliberate; retrain). See
[Status §7](STATUS.md#7-backward-compatibility).

**Where did the tabular trainer and the web playground go?** The tabular
trainer is in `../ferrum-ml`. The old one-hot web playground is archived in
`../ferrum-junk`.

**What can it not do?** See the next chapter.

---

## 17. Limits: an honest critique

> This is deliberately the harshest chapter. A tool whose limits you
> understand is one you can trust. Limits are labelled **(Design)** for
> deliberate trade-offs and **(Fundamental)** for what no engineering on a
> project like this can remove.

### 17.1 A teaching-and-edge engine, not an intelligence

Ferrum is not a drop-in replacement for large GPU-trained LLMs. Even when it
runs a downloaded billion-parameter model, it does so at a few tokens per
second. That proves capability; it is not a usable chatbot.

### 17.2 Limits chosen on purpose (Design)

- **The models are small.** Ferrum models range from kilobytes to tens of
  megabytes. Commercial models are gigabytes to terabytes trained on much of
  the internet. A small corpus is memorized more than generalized (seen-text
  perplexity of about 1.0 against about 3.7 unseen in §6.10). Do not expect
  long-form writing, factual Q&A, conversation, or complex
  instruction-following.
- **CPU only is a hard ceiling.** Compute-optimal training tops out around
  5M parameters per day on a laptop, and generation barely speeds up with more
  cores.
- **Writing the kernels ourselves costs peak speed.** Without explicit SIMD or a tuned
  BLAS, much of a modern CPU's vector throughput goes unused.
- **You supply the intelligence ceiling.** Ferrum ships no pretrained weights
  of its own. Quality is bounded by your data and patience
  ([§3](#3-data-decides-garbage-in-garbage-out)).
- **The GUI is verified by compilation and backend tests, not on every
  machine.** Build it yourself before relying on it.

### 17.3 Limits shared by all small models

- **More hallucination, less reasoning.** Smaller models show fewer reasoning
  capabilities and more hallucination, due to scale. Never wire a small
  generative model to anything consequential without a human or a hard rule
  checking its output.
- **Brittle logic.** Rule-following, multi-step reasoning, and cross-step
  consistency are weak. Do not expect arithmetic or long constraint chains.

### 17.4 What language models will never achieve (Fundamental)

- **They predict; they do not understand.** You can read every line of Ferrum
  and confirm there is no understanding module, only weighted guesses about
  the next token. It can find something *probable*; it cannot *know* that it
  is true.
- **Hallucination can be reduced, not eliminated.** Treat every
  factual-sounding output as unverified.
- **No grounding, memory, or goals.** There are no senses, no live
  information, no memory beyond frozen weights and a short context window,
  and no ability to explain *why*.
- **No substitute for thinking.** The fluency is real; the reliability is not.

### 17.5 The fair counterpoint

Most Design limits are the *reasons* to choose Ferrum:

- "Too small to be ChatGPT" is the same property as "small enough to audit
  and run on a Raspberry Pi".
- "CPU-only" is the same property as "no driver stack, runs offline
  anywhere".
- "You train it yourself" is the same property as "your data never leaves
  your machine".
- "Writes its own maths" is the same property as "nothing to vet".

> **Verdict:** Ferrum will never be intelligent, a knowledge source, or
> trustworthy without verification, and that is fine. It was built to be
> small, transparent, private, and yours. Judge it as a precise tool, not a
> substitute brain, and it excels.

---

## Sources

- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/abs/1706.03762
- NVIDIA Research, *Small Language Models Are the Future of Agentic AI* — https://research.nvidia.com/labs/lpr/slm-agents/
- *Small Language Models for Agentic Systems: A Survey* (arXiv 2510.03847) — https://arxiv.org/pdf/2510.03847
- Hugging Face LLM Course, *Byte-Pair Encoding tokenization* — https://huggingface.co/learn/llm-course/en/chapter6/5
- A. Karpathy, *minbpe* — https://github.com/karpathy/minbpe
- Gunasekar et al., *Textbooks Are All You Need* (arXiv 2306.11644) — https://arxiv.org/abs/2306.11644
- Xu et al., *Data-Centric AI in the Age of Large Language Models* (arXiv 2406.14473) — https://arxiv.org/abs/2406.14473
- TechTarget, *What is garbage in, garbage out (GIGO)?* — https://www.techtarget.com/searchsoftwarequality/definition/garbage-in-garbage-out
- Nagle, Redman & Sammon, *Only 3% of Companies' Data Meets Basic Quality Standards*, HBR (2017) — https://hbr.org/2017/09/only-3-of-companies-data-meets-basic-quality-standards
- Krishnamoorthi, *Quantizing deep convolutional networks for efficient inference* (arXiv 1806.08342) — https://arxiv.org/pdf/1806.08342
- NVIDIA Technical Blog, *Improving INT8 Accuracy Using Quantization Aware Training* — https://developer.nvidia.com/blog/improving-int8-accuracy-using-quantization-aware-training-and-tao-toolkit/
- Markaicode, *Rust for ML: Building High-Performance Inference Engines in 2025* — https://markaicode.com/rust-ml-Building-high-performance-inference-engines-2025/
- Carnelos et al., *MicroFlow: An Efficient Rust-Based Inference Engine for TinyML* (arXiv 2409.19432) — https://arxiv.org/abs/2409.19432
- Talent500, *What Is TinyML?* — https://talent500.com/blog/what-is-tinyml-introduction/
- *Deploying TinyML for energy-efficient object detection…*, Nature Scientific Reports (2025) — https://www.nature.com/articles/s41598-025-27818-9
- *On the Fundamental Limits of LLMs at Scale* (arXiv 2511.12869) — https://arxiv.org/pdf/2511.12869
- Huang et al., *A Survey on Hallucination in Large Language Models* (arXiv 2311.05232) — https://arxiv.org/pdf/2311.05232
- Tauri — https://tauri.app/
