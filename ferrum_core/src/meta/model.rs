//! The model metadata record and its defaults.
use super::TaskType;

// ─────────────────────────────────────────────────────────────────────────────
// Model metadata  (serialised to JSON, embedded in the GGUF file)
// ─────────────────────────────────────────────────────────────────────────────

/// Everything the browser UI needs to build itself for an arbitrary dataset.
#[derive(Clone, Debug)]
pub struct ModelMetadata {
    /// Name of the dataset the model was trained on.
    pub dataset_name: String,
    /// What the model predicts.
    pub task: TaskType,
    /// Input feature names, in column order.
    pub feature_names: Vec<String>,
    /// Per-feature [min, max] in the *raw* (un-normalised) dataset.
    pub feature_ranges: Vec<[f32; 2]>,
    /// Class names in label order (empty for regression).
    pub class_names: Vec<String>,
    /// For regression: the target variable name.
    pub target_name: String,
    /// For regression: [min, max] of raw target values.
    pub target_range: [f32; 2],
    /// Number of input values per example.
    pub input_dim: usize,
    /// Number of output values per example.
    pub output_dim: usize,
    /// Serialized BPE tokenizer state (the merge list from
    /// [`ByteBpeTokenizer::encode_state`](crate::ByteBpeTokenizer::encode_state)).
    /// Empty when the model uses character-level tokenization, in which case
    /// `class_names` carries the per-character vocabulary instead. When set,
    /// generation encodes and decodes text through the tokenizer rather than
    /// through `class_names`.
    pub tokenizer_state: String,
}

impl Default for ModelMetadata {
    fn default() -> Self {
        Self {
            dataset_name: String::new(),
            task: TaskType::Classification,
            feature_names: Vec::new(),
            feature_ranges: Vec::new(),
            class_names: Vec::new(),
            target_name: String::new(),
            target_range: [0.0, 1.0],
            input_dim: 0,
            output_dim: 1,
            tokenizer_state: String::new(),
        }
    }
}
