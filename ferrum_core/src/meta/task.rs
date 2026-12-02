//! The task a model performs.

// ─────────────────────────────────────────────────────────────────────────────
// Task type
// ─────────────────────────────────────────────────────────────────────────────

/// Whether the network predicts a class label, a continuous value, or is a generative small language model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskType {
    /// Predicts a class label (`class_names` gives the labels).
    Classification,
    /// Predicts one continuous value (`target_name`/`target_range` describe it).
    Regression,
    /// Generative small language model.
    TransformerSLM,
}

impl TaskType {
    /// Stable string stored in the model file (`classification`, `regression`, `transformer_slm`).
    pub fn as_str(&self) -> &'static str {
        match self {
            TaskType::Classification => "classification",
            TaskType::Regression => "regression",
            TaskType::TransformerSLM => "transformer_slm",
        }
    }
    #[allow(clippy::should_implement_trait)]
    /// Inverse of [`TaskType::as_str`]; `None` for an unknown string.
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "classification" => Some(Self::Classification),
            "regression" => Some(Self::Regression),
            "transformer_slm" => Some(Self::TransformerSLM),
            _ => None,
        }
    }
}
