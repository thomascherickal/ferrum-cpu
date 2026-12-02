use super::*;

/// The CLI's output checks for the metrics log: it may not be another file the run uses, and it
/// must be writable before hours of training. Empty path = off.
pub(super) fn check_metrics_csv(p: &TrainParams) -> Result<(), String> {
    let csv = p.metrics_csv.trim();
    if csv.is_empty() {
        return Ok(());
    }
    let ck_label = if p.resume { "--resume" } else { "--checkpoint" };
    slm_cli::outputs::check_distinct_paths(&[
        ("the model output", &p.model_path),
        (ck_label, p.checkpoint_path.trim()),
        ("--tokenizer", p.tokenizer_path.trim()),
        ("the corpus", &p.corpus_path),
        ("--metrics-csv", csv),
    ])?;
    slm_cli::outputs::check_writable(csv)
}

/// Save `slm` at the precision `quant` names, as the CLI's `--quant` does.
pub(super) fn save_as(
    slm: &GenerativeSLM,
    path: &str,
    quant: Option<ferrum_core::QKind>,
) -> Result<(), ferrum_core::InferError> {
    match quant {
        Some(ferrum_core::QKind::Int8) => slm.save(path),
        Some(ferrum_core::QKind::Int4) => slm.save_int4(path),
        None => slm.save_f32(path),
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct TrainResult {
    pub model_path: String,
    pub method: String,
    pub seconds: f64,
    pub final_loss: f32,
    pub input_dim: usize,
    pub output_dim: usize,
    pub tokenizer: String,
    pub layers: usize,
    pub bytes: u64,
    /// A cancel ended the run early; the model so far was saved.
    pub stopped: bool,
    /// Optimizer step at which the run stopped (`None` unless `stopped`).
    pub stopped_at_step: Option<u64>,
}

/// Train a transformer SLM in-process, streaming
/// `train-progress` events and (if `verbose`) `engine-log` lines, then save it.
/// `cancel_job("train")` ends the run after the current optimizer step; the
/// model trained so far is still saved (and checkpointed, if a checkpoint path
/// is set), exactly as `train --max-seconds` does.
#[tauri::command]
pub async fn train_slm<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: TrainParams,
) -> Result<TrainResult, CmdError> {
    let job = state.jobs.start(Job::Train)?;
    crate::infra::error::blocking(move || train_inner(app, params, job)).await
}
