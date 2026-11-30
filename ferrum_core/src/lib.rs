//! # ferrum_core — Edge Transformer & MLP Engine
//!
//! Pure-Rust library for building, training, and running
//! **hand-crafted causal Transformer models**, Small Language Models, and
//! classical MLPs on CPU-only, edge, and WebAssembly targets. No GPU required.
//! Two pure-Rust Unicode table crates are the only dependencies; everything
//! else (threading, matmul kernels, GGUF, tokenizer) is `std`.
//!
//! ## Architecture at a glance
//!
//! ```text
//! Tensor ──► ops (matmul, softmax, …)  ──► parallel (std-only persistent CPU worker pool)
//!      │
//!      └──► Layer trait
//!             ├── Linear          (y = xW + b)
//!             ├── ActivationLayer (ReLU / Softmax / …)
//!             ├── LayerNorm       (per-row normalisation)
//!             ├── Embedding       (token + positional lookup)
//!             └── TransformerBlock (causal multi-head self-attention + FFN)
//!
//! Sequential ──► ordered pipeline of Layers
//!
//! loader     ──► Ferrum GGUF model files (save / load, int8/int4 quantized)
//! quant      ──► int8 fake-quantization for QAT and serialization
//! tokenizer  ──► ByteBpeTokenizer (byte-level BPE; char-level fallback)
//! meta       ──► ModelMetadata, Normalizer, TaskType
//! train_transformer ──► TransformerNet, train_transformer_epoch
//! loss       ──► softmax_cross_entropy, mse
//! optim      ──► Sgd (with optional momentum), Adam
//! rng        ──► seeded xorshift64* PRNG (deterministic)
//! slm        ──► GenerativeSLM: train_transformer (int8 QAT, BPE) / generate / evaluate
//! ```
//!
//! ## Quick start — Transformer inference
//!
//! ```rust,no_run
//! use ferrum_core::*;
//! use ferrum_core::layer::{Embedding, LayerNorm, TransformerBlock};
//! use ferrum_core::model::Sequential;
//!
//! // Load a pre-trained model from GGUF bytes
//! let bytes = std::fs::read("model.gguf").unwrap();
//! let (model, _norm, meta) = from_bytes(&bytes).unwrap();
//!
//! // Build a context of token IDs and run one forward pass
//! let context = Tensor::matrix(1, meta.input_dim,
//!     vec![0.0f32; meta.input_dim]).unwrap();
//! let logits = model.forward(&context).unwrap();
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[macro_use]
pub mod verbose;
#[cfg(test)]
mod verbose_trace_tests;

pub mod activation;
pub mod chat_format;
mod ckpt;
pub mod dataset;
pub mod error;
mod fs_atomic;
pub mod gguf;
pub mod gguf_tokenizer;
pub mod gguf_write;
pub mod layer;
pub mod llm;
mod llm_score;
pub mod llm_stop;
pub mod llm_train;
pub mod loader;
pub mod loss;
pub mod memory;
pub mod meta;
pub mod model;
pub mod ops;
pub mod optim;
pub mod parallel;
pub mod quant;
mod resume;
pub mod rng;
pub mod slm;
pub mod stop;
pub mod tensor;
pub mod token_file;
pub mod tokenizer;
pub mod train_transformer;

mod exports;
pub use exports::*;
