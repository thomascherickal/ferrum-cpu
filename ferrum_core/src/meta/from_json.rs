//! Parsing `ModelMetadata` back from its JSON.
use super::json_parse::{extract, f32_pair, f32_pairs, str_arr, str_val, usize_val};
use super::{ModelMetadata, TaskType};
use crate::error::{InferError, Result};

impl ModelMetadata {
    /// Parse the JSON produced by `to_json`.
    pub fn from_json(s: &str) -> Result<Self> {
        let task_str = extract(s, "task")
            .and_then(str_val)
            .ok_or_else(|| InferError::Format("missing task".into()))?;
        let task = TaskType::from_str(&task_str)
            .ok_or_else(|| InferError::Format(format!("unknown task: {task_str}")))?;

        let dataset_name = extract(s, "dataset_name")
            .and_then(str_val)
            .unwrap_or_default();
        let target_name = extract(s, "target_name")
            .and_then(str_val)
            .unwrap_or_default();
        let feat_names = extract(s, "feature_names").map(str_arr).unwrap_or_default();
        let feat_ranges = extract(s, "feature_ranges")
            .map(f32_pairs)
            .unwrap_or_default();
        let class_names = extract(s, "class_names").map(str_arr).unwrap_or_default();
        let target_range = extract(s, "target_range")
            .map(f32_pair)
            .unwrap_or([0.0, 1.0]);
        let input_dim = extract(s, "input_dim").and_then(usize_val).unwrap_or(0);
        let output_dim = extract(s, "output_dim").and_then(usize_val).unwrap_or(1);
        // Absent in pre-BPE models → empty (character-level tokenization).
        let tokenizer_state = extract(s, "tokenizer_state")
            .and_then(str_val)
            .unwrap_or_default();

        Ok(Self {
            dataset_name,
            task,
            feature_names: feat_names,
            feature_ranges: feat_ranges,
            class_names,
            target_name,
            target_range,
            input_dim,
            output_dim,
            tokenizer_state,
        })
    }
}
