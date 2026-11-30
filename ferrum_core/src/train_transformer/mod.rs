//! Trainable decoder-only causal Transformer: full backprop through token +
//! positional embeddings, LayerNorm, multi-head self-attention, and the FFN,
//! optimised with Adam. Mirrors the `train.rs` pattern: a dedicated trainable
//! struct (`TransformerNet`) that exports to an inference `Sequential` whose
//! layers (`Embedding`, `TransformerBlock`, `LayerNorm`, `Linear`) serialize
//! to GGUF and run in WASM.

mod backward;
mod block;

pub(crate) mod checkpoint;

mod epoch;
mod export;
mod forward;
mod kernels;
mod limits;
mod optimizer;
mod param;
mod qat;
mod source;
mod step_metrics;

#[cfg(test)]
mod test_support;

mod threaded;
mod tying;

pub use self::checkpoint::CheckpointInfo;

pub(crate) use self::checkpoint::EpochStart;
pub(crate) use self::epoch::steps_over;

pub use self::epoch::{train_transformer_epoch, train_transformer_steps, StepHook};
pub use self::forward::FwdCache;

pub(crate) use self::source::{Prefix, TokenSource};

pub use self::step_metrics::StepMetrics;
pub use self::threaded::train_transformer_epoch_threaded;

use crate::error::{InferError, Result};
use crate::rng::Rng;
use crate::train_transformer::block::BlockT;
use crate::train_transformer::param::Param;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
