use super::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufRunParams {
    pub model_path: String,
    pub prompt: String,
    pub quant: String,
    pub max_new: usize,
    pub temp: f32,
    pub gen_seed: Option<u64>,
    /// Raw space-separated token IDs (used when the file has no tokenizer).
    pub ids: Option<String>,
    /// Load even if the memory estimate exceeds available RAM.
    pub force: bool,
    /// Optional fine-tune checkpoint (`.flck`) to overlay on the base model.
    /// When set, the model is loaded f32 (a checkpoint holds f32 weights).
    pub resume: Option<String>,
    /// Keep only the `k` highest-probability tokens (`0` disables).
    #[serde(default)]
    pub top_k: usize,
    /// Nucleus sampling threshold (`1.0` disables).
    #[serde(default = "one_f32")]
    pub top_p: f32,
    /// Down-weight already-seen tokens (`1.0` disables).
    #[serde(default = "one_f32")]
    pub rep_penalty: f32,
    /// Disable automatic chat-template formatting for instruct GGUFs.
    #[serde(default)]
    pub raw: bool,
    /// Stop strings, one per entry (as the Generate tab: `\n` `\t` `\\` unescaped, empty
    /// entries dropped); the text ends before the earliest one. Needs a tokenizer.
    #[serde(default)]
    pub stop: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GgufRunResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated: usize,
    pub seconds: f32,
    pub tokens_per_sec: f32,
    /// A cancel ended the run early; `text` is what was produced so far.
    pub stopped: bool,
}

/// Import a llama/qwen2 GGUF and generate from it (mirrors `slm_cli run-gguf`).
/// `cancel_job("run")` stops it before the next prompt or generated token.
#[tauri::command]
pub async fn run_gguf<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: GgufRunParams,
) -> Result<GgufRunResult, CmdError> {
    let job = state.jobs.start(Job::Run)?;
    crate::infra::error::blocking(move || gguf_run_inner(app, params, job)).await
}

/// The error of a run that was cancelled before it produced anything.
pub(super) const CANCELLED_EARLY: &str = "cancelled before any text was produced";

/// Stop a run that was cancelled before it produced anything.
pub(super) fn not_cancelled(job: &JobGuard) -> Result<(), String> {
    if job.cancelled() {
        Err(CANCELLED_EARLY.into())
    } else {
        Ok(())
    }
}
