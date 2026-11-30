<p align="center"><img src="assets/logo.png" width="96" alt="Ferrum logo"></p>

# GPT-2 vs Llama vs Qwen for Ferrum (CPU and GPU)

Written 2026-11-22. The architecture facts come from the public model definitions. The Ferrum rows come from `AGENTS.md`, `STATUS.md` and `../ferrum-gpu/PLAN.md`; the Ferrum numbers were measured on the i5-1135G7 (Manual §6.7 and §13). Quality per parameter of GPT-2 against Llama-style models was **not** measured in Ferrum: those statements are general expectations and are labelled so.

```mermaid
flowchart LR
    G[GPT-2: learned positions<br/>LayerNorm, GELU, MHA]:::gpt --> F[Ferrum own stack<br/>train from scratch]:::ferrum
    L[Llama / Qwen: RoPE<br/>RMSNorm, SwiGLU, GQA]:::llama --> I[Ferrum imported stack<br/>run, serve, fine-tune]:::ferrum
    classDef gpt fill:#fde68a,stroke:#b45309,color:#1f2937
    classDef llama fill:#bfdbfe,stroke:#1d4ed8,color:#1f2937
    classDef ferrum fill:#bbf7d0,stroke:#15803d,color:#1f2937
```

## 1. Architecture components

| Component | GPT-2 | Llama (2/3) | Qwen (2/2.5) |
|---|---|---|---|
| Position encoding | Learned absolute table | RoPE (rotary) | RoPE, large base (~1e6) |
| Context behaviour | Fixed at training length; no extrapolation | Extends with RoPE scaling (linear, YaRN, Llama 3 frequency factors) | Same, usually via YaRN |
| Normalization | LayerNorm (mean and variance) | RMSNorm (no mean) | RMSNorm |
| MLP | GELU, two matrices, 4× width | SwiGLU, three matrices, ~8/3× width | SwiGLU |
| Attention heads | Full multi-head (MHA) | GQA (Llama 3, and Llama 2 70B) | GQA |
| Linear biases | Yes | None | Q, K, V only |
| Embeddings and head | Usually tied | Often untied | Tied in small models |
| Vocabulary | 50,257 byte-level BPE | 32k (Llama 2), 128k (Llama 3) | ~151k |
| Newer variant | none | none | Qwen3 adds per-head Q/K RMSNorm |

## 2. What it costs at the same shape (arithmetic, not measured)

KV cache per token = 2 x layers x KV heads x head dim x bytes. Example: 12 layers, 12 heads, head dim 64, f32.

| Variant | KV floats per token | KV bytes per token |
|---|---|---|
| GPT-2 style, 12 KV heads (MHA) | 18,432 | 73,728 |
| Llama-style, 4 KV heads (GQA) | 6,144 | 24,576 (3x smaller) |
| MLP matmuls per layer | GPT-2: 2 | Llama/Qwen: 3 (narrower each) |
| Norm reductions per row | LayerNorm: 2 | RMSNorm: 1 |

## 3. What Ferrum supports for each

| Capability | GPT-2 (Ferrum's own stack) | Llama / Qwen2 (imported stack) |
|---|---|---|
| Train from scratch | Yes: Adam/AdamW, int8 QAT (= Q8_0) | **No**: `LlamaModel::init` is only a roadmap item (Phase 3.5) |
| Fine-tune | Via training | Yes: AdamW, f32 |
| Run in llama.cpp, Ollama, LM Studio | Yes (`general.architecture = "gpt2"`), guarded by a test | Imported files run; Ollama needs a hand-written Modelfile |
| Serve (`ferrum-serve`) | Yes | Yes (since H3) |
| RoPE scaling | not applicable | `rope_freqs.weight` and linear; YaRN and longrope refused |
| Qwen3 | not applicable | Not supported (roadmap 3.9) |
| Measured scale | 20.6M params trains in about 3 GB at 268 tok/s | 1B int4 decodes at 6.7 tok/s; 1B fine-tuning does not fit 15 GB |
| On GPU (`ferrum-gpu`) | Training about 4-5x an 8-thread CPU step on a 23M model | Inference and fine-tuning exist, parity on a tiny Llama |

## 4. Pros and cons of GPT-2 for Ferrum CPU

| | Pros | Cons |
|---|---|---|
| **Simplicity** | Fewest ops (LayerNorm, GELU, plain MHA): the hand-written backward pass and the bit-identical determinism tests stay small | A second stack: the imported Llama/Qwen code (RoPE, RMSNorm, SwiGLU, GQA) cannot be reused for training |
| **Ecosystem** | llama.cpp, Ollama and LM Studio run `gpt2` GGUFs and a runtime-compat test guards it | Modern pretrained checkpoints are Llama/Qwen-style: no pretrained starting point beyond the old GPT-2 weights |
| **Small-model fit** | At 0.2M-25M params with context 64-256, learned positions and full MHA cost almost nothing | Context length is baked in at training time; no RoPE scaling or long-context reuse |
| **Compute** | Two MLP matmuls and cheap norms suit the hand-written 40 GFLOP/s kernel | Full MHA gives a larger KV cache per token than GQA (3x in section 2): matters for long-context decode bandwidth |
| **Quality** (general expectation, not measured here) | Adequate for tiny educational or edge models | Llama-style recipes (RoPE, RMSNorm, SwiGLU) are generally reported ahead at equal size |
| **QAT** | int8 QAT simulates Q8_0 exactly, so a saved file reloads bit-identical | Changing architecture means redoing QAT and the golden tests |

## 5. Pros and cons of GPT-2 for Ferrum GPU

| | Pros | Cons |
|---|---|---|
| **Kernels** | Fewer WGSL shaders to write and test; no rotary kernel | A Llama-style stack needs RoPE, RMSNorm, SwiGLU and GQA kernels anyway, because the GPU engine already runs imported models |
| **Parity** | GPT-2 training is already proven against the CPU reference (about 4-5x) | Parity across devices is by tolerance; fixed-order reductions (for determinism) cost more for LayerNorm's two reductions |
| **Memory** | Tiny models fit the local 2 GB VRAM easily | Full MHA multiplies KV-cache traffic during decode; GQA cuts it 3-8x |
| **Speed** | Dense attention is the simplest to tile | Per the GPU plan, small models can be faster on the CPU anyway (an `auto` device rule, not an architecture issue) |
| **Precision** | f32 only, no f16 needed | f16 and mixed precision are explicitly not planned, so both families pay f32 bandwidth |

## 6. Decision by goal

| Goal | Better choice | Why |
|---|---|---|
| Teach and reproduce from-scratch training on a laptop CPU | **GPT-2** | Smallest correct training stack, proven runtime compatibility |
| Models that run anywhere GGUF runs | **GPT-2** or Llama | Both are supported by llama.cpp; GPT-2 is the one Ferrum trains |
| Long context or context extension | Llama/Qwen | RoPE scaling; learned positions cannot extend |
| Fine-tune an existing pretrained model | Llama/Qwen | Almost all current small checkpoints are this family |
| Decode speed and memory at longer context | Llama/Qwen (GQA) | Smaller KV cache |
| Minimum code to maintain | GPT-2 alone | Only if the imported stack were dropped, which Ferrum does not want |

```mermaid
flowchart TD
    Q{Need long context,<br/>pretrained weights<br/>or GQA?}:::q -->|yes| LQ[Llama / Qwen<br/>imported stack]:::llama
    Q -->|no| S{Train from scratch<br/>on a CPU?}:::q
    S -->|yes| G[GPT-2<br/>Ferrum own stack]:::gpt
    S -->|no| LQ
    classDef q fill:#e9d5ff,stroke:#7e22ce,color:#1f2937
    classDef gpt fill:#fde68a,stroke:#b45309,color:#1f2937
    classDef llama fill:#bfdbfe,stroke:#1d4ed8,color:#1f2937
```

## 7. Recommendation

Keep GPT-2 as the from-scratch stack. The CPU limit is training time, not the architecture: Ferrum's own measurements put compute-optimal training near 4M parameters in a day and about 12M in a week on the reference CPU. At that scale GPT-2's costs (fixed context, full MHA) barely show, and its simplicity and runtime compatibility are real advantages. Ferrum already covers the Llama/Qwen side through the imported stack.

A Llama-style from-scratch trainer (the roadmap's `LlamaModel::init`) is worth weighing as a follow-up, not a replacement, for modern behaviour: context extension and a smaller KV cache. On GPU the question is mostly decode KV traffic, where GQA matters most.
