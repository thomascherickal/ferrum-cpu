use super::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainParams {
    /// Always "transformer" (the only training method).
    pub method: String,
    pub corpus_path: String,
    pub model_path: String,
    pub context_len: usize,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub num_blocks: usize,
    pub hidden_dim: usize,
    pub epochs: usize,
    pub lr: f32,
    pub batch_size: usize,
    pub vocab_size: usize,
    pub seed: u64,
    pub threads: usize,
    pub verbose: bool,
    /// Transformer pipeline options (see [`TransformerConfig`]); absent fields
    /// take the config defaults.
    #[serde(default)]
    pub window_stride: usize,
    #[serde(default)]
    pub max_tokens: u64,
    #[serde(default)]
    pub weight_decay: f32,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default)]
    pub grad_clip: f32,
    #[serde(default)]
    pub cosine_lr: bool,
    #[serde(default)]
    pub warmup_steps: u64,
    #[serde(default)]
    pub weight_tying: bool,
    #[serde(default = "default_true")]
    pub qat: bool,
    #[serde(default)]
    pub tokenizer_path: String,
    #[serde(default)]
    pub checkpoint_path: String,
    #[serde(default)]
    pub checkpoint_every: u64,
    #[serde(default)]
    pub resume: bool,
    /// Held-out validation fraction (`0` = off); best epoch is kept.
    #[serde(default)]
    pub val_fraction: f32,
    #[serde(default)]
    pub patience: usize,
    /// "I know, try anyway": skip the engine's up-front refusal of a run that would not fit in RAM.
    #[serde(default)]
    pub force: bool,
    /// Saved precision: "f32", "int8" or "int4" (the CLI's `--quant`); absent means int8.
    #[serde(default = "default_quant")]
    pub quant: String,
    /// Stop after the optimizer step that crosses this many seconds (the CLI's `--max-seconds`);
    /// absent = no budget, `0` or a negative or non-finite number is refused.
    #[serde(default)]
    pub max_seconds: Option<f64>,
    /// Per-step CSV log (the CLI's `--metrics-csv`); empty = off.
    #[serde(default)]
    pub metrics_csv: String,
}

fn default_quant() -> String {
    "int8".into()
}

fn default_true() -> bool {
    true
}
