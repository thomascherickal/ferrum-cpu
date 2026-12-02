use super::*;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FinetuneParams {
    pub model_path: String,
    pub corpus_path: String,
    pub out_path: String,
    pub epochs: usize,
    pub lr: f32,
    pub batch_size: usize,
    pub seq_len: usize,
    pub warmup: u64,
    pub clip: f32,
    pub weight_decay: f32,
    pub dropout: f32,
    pub qat: bool,
    pub seed: u64,
    pub threads: usize,
    pub resume: Option<String>,
    pub force: bool,
    pub verbose: bool,
    /// Stop after the optimizer step that crosses this many seconds (the CLI's `--max-seconds`).
    #[serde(default)]
    pub max_seconds: Option<f64>,
    /// Generate a sample from the tuned model afterwards (the CLI's `--sample`).
    #[serde(default)]
    pub sample: bool,
    /// Sample temperature (`--temp`), used with `sample`.
    #[serde(default = "default_temp")]
    pub temp: f32,
    /// Sample length in tokens (`--max`), used with `sample`.
    #[serde(default = "default_sample_tokens")]
    pub sample_tokens: usize,
}

fn default_temp() -> f32 {
    0.8
}

fn default_sample_tokens() -> usize {
    48
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct FinetuneResult {
    pub out_path: String,
    pub epochs: usize,
    pub first_loss: f32,
    pub final_loss: f32,
    pub seconds: f64,
    pub tokens: usize,
    pub steps: u64,
    pub bytes: u64,
    /// A cancel ended the run early; the checkpoint so far was saved and resumes.
    pub stopped: bool,
    /// The `--sample` text (`None` unless asked for, and not after a Stop).
    pub sample: Option<String>,
}

/// AdamW-fine-tune an imported llama/qwen2 GGUF on a text corpus and write a
/// `.flck` checkpoint that `run_gguf { resume }` can overlay on the base model.
/// Per-epoch progress streams as `finetune-progress` events. `cancel_job("finetune")`
/// ends the run after the current optimizer step and still writes the checkpoint,
/// so it can be resumed.
#[tauri::command]
pub async fn finetune_gguf<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: FinetuneParams,
) -> Result<FinetuneResult, CmdError> {
    let job = state.jobs.start(Job::Finetune)?;
    crate::infra::error::blocking(move || finetune_inner(app, params, job)).await
}

/// Write `bytes` to `path` through `<path>.tmp` and a rename, so a failure never leaves a
/// truncated file at `path` (and never a stray `.tmp`).
pub(super) fn write_atomic(path: &str, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, bytes)
        .and_then(|()| std::fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
}
