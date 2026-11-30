//! Training (the backward pass) for the Llama/Qwen decoder in [`crate::llm`].
//!
//! `llm.rs` is forward-only; without gradients the imported architecture cannot
//! be trained or fine-tuned. This module adds hand-derived backprop for every
//! primitive that block uses — **RMSNorm, RoPE, grouped-query attention (with the
//! softmax), the SwiGLU FFN, the token embedding, and the LM head** — plus a
//! next-token cross-entropy loss. Each primitive's gradient is checked against
//! finite differences in the tests, and an end-to-end test shows the loss falling
//! on a memorisable sequence.
//!
//! On top of that bare gradient it provides a full fine-tuning stack that mirrors
//! [`crate::train_transformer`]:
//!
//! - **AdamW** optimizer with bias correction and decoupled weight decay
//!   (matrices only), replacing the original plain SGD.
//! - **Minibatching** over sequence windows ([`LlamaTrainer::train_batch`]) and
//!   true-epoch drivers that shuffle windows without replacement
//!   ([`LlamaTrainer::finetune_epoch`]).
//! - **Data-parallel** epochs on `std::thread::scope`
//!   ([`LlamaTrainer::finetune_epoch_threaded`]) with deterministic shard
//!   reduction; single-shard is bit-identical to the serial path.
//! - **Gradient clipping** (global L2 norm), a **warmup+decay learning-rate
//!   schedule**, and **FFN-hidden dropout** for regularised fine-tuning.
//! - **Quantization-aware training** (straight-through int8) so a fine-tuned
//!   model survives int8 export, and **checkpoint save / resume**
//!   ([`LlamaTrainer::save_checkpoint`] / [`LlamaTrainer::load_checkpoint_into`])
//!   that preserves the optimizer moments, step counter, and RNG state.
//!
//! Training runs in **f32**: the model must hold full-precision weights
//! (`Gguf::load_llama_prec(None)`, or built f32 directly). Quantized (`QWeight`)
//! Linears have no f32 master to update, so [`LlamaTrainer::new`] rejects them.
//!
//! Scope/reality check: this makes the architecture *trainable* and is exercised
//! on small models. It does **not** make training a 1B model on a CPU feasible —
//! that stays bounded by compute and RAM (see Manual.md §13.5). It adds
//! the missing capability (gradients + a real optimizer), not a claim about scale.

mod blocks;
mod buffers;
mod checkpoint;
mod finetune;
mod kernels;
mod optim;
mod params;
mod passes;
mod run;

#[cfg(test)]
mod test_support;

pub use self::checkpoint::apply_checkpoint_weights;
pub use self::run::FinetuneRun;

use crate::error::Result;
use crate::llm::LlamaModel;
use crate::llm_train::buffers::Buffers;
use crate::llm_train::kernels::{check_loss_finite, cross_entropy};
use crate::llm_train::params::{ensure_f32_weights, param_data_ref};
use crate::llm_train::passes::{backward_into, forward_train};
use crate::optim::{Adam, LrSchedule};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
