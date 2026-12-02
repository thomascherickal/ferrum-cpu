//! Model metadata, task type, and input normalizer — the descriptive half of
//! every GGUF model file.
//!
//! `ModelMetadata` embeds everything a UI needs to build itself dynamically:
//! feature names, ranges, class names, task type, and (for BPE models) the
//! tokenizer state. It serialises to compact JSON and is stored inside the GGUF
//! model file, so a model never needs a separate config file.

mod from_json;
mod json_parse;
mod model;
mod normalizer;
mod normalizer_apply;
mod task;
mod to_json;

pub use self::model::ModelMetadata;
pub use self::normalizer::Normalizer;
pub use self::task::TaskType;

#[cfg(test)]
use crate::tensor::Tensor;

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
