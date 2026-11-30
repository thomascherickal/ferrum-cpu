use super::*;

/// Default scoring window of an imported model (as `eval-gguf`): long enough for useful context,
/// short enough that a 32k-context model is not scored in one enormous forward pass.
pub(super) const DEFAULT_WINDOW: usize = 512;

pub(super) fn f32_quant() -> String {
    "f32".into()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalParams {
    pub model_path: String,
    /// Pasted held-out text; wins over `text_path` when both are given.
    pub text: Option<String>,
    pub text_path: Option<String>,
    /// An optional second file, scored the same way and reported as the "test" row.
    #[serde(default)]
    pub test_path: Option<String>,
    /// Replace invalid UTF-8 in the files instead of refusing them.
    #[serde(default)]
    pub lossy: bool,
    // Imported Llama/Qwen GGUF only (a Ferrum model ignores these):
    /// In-memory precision: `f32` (default), `int8` or `int4`.
    #[serde(default = "f32_quant")]
    pub quant: String,
    /// Scoring window in tokens; `0` = `min(512, the model's context length)`.
    #[serde(default)]
    pub ctx: usize,
    /// A fine-tune checkpoint (`.flck`) to apply first (forces f32).
    #[serde(default)]
    pub resume: Option<String>,
    /// Load even if the memory estimate exceeds available RAM.
    #[serde(default)]
    pub force: bool,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct EvalRow {
    pub model: String,
    /// `held-out` or `test`.
    pub label: String,
    pub num_predictions: usize,
    pub cross_entropy: f32,
    pub bits_per_token: f32,
    pub perplexity: f32,
    /// The perplexity of a model that learned nothing: its vocabulary size.
    pub uniform_baseline: f32,
    pub bits_per_byte: f64,
    /// Bytes of the scored text.
    pub bytes: usize,
    pub seconds: f64,
    /// Exactly what `eval --json` writes: `perplexity`, `cross_entropy_nats`,
    /// `bits_per_token`, `bits_per_byte`, `tokens`, `bytes`, `seconds`.
    pub report: serde_json::Value,
}

/// One table row from the library's numbers. `bits_per_byte` is the CLI's formula:
/// cross-entropy (nats) x tokens / ln 2 / bytes of text.
pub(super) fn row(
    model: &str,
    label: &str,
    s: Stats,
    baseline: usize,
    text_bytes: usize,
    seconds: f64,
) -> EvalRow {
    let bits_per_byte =
        f64::from(s.cross_entropy) * s.tokens as f64 / std::f64::consts::LN_2 / text_bytes as f64;
    let report = serde_json::json!({
        "perplexity": s.perplexity, "cross_entropy_nats": s.cross_entropy,
        "bits_per_token": s.bits_per_token, "bits_per_byte": bits_per_byte,
        "tokens": s.tokens, "bytes": text_bytes, "seconds": seconds,
    });
    EvalRow {
        model: model.into(),
        label: label.into(),
        num_predictions: s.tokens,
        cross_entropy: s.cross_entropy,
        bits_per_token: s.bits_per_token,
        perplexity: s.perplexity,
        uniform_baseline: baseline as f32,
        bits_per_byte,
        bytes: text_bytes,
        seconds,
        report,
    }
}

/// The numbers both scorers end in.
pub(super) struct Stats {
    pub(super) tokens: usize,
    pub(super) cross_entropy: f32,
    pub(super) bits_per_token: f32,
    pub(super) perplexity: f32,
}
