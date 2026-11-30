use super::*;

/// Score a model (a Ferrum model or an imported Llama/Qwen GGUF) against held-out text and an
/// optional test file; returns one table row per text.
#[tauri::command]
pub async fn evaluate_slm(
    state: State<'_, AppState>,
    params: EvalParams,
) -> Result<Vec<EvalRow>, CmdError> {
    // One pass of the engine's scorer, which has no stop hook: it can be refused while another
    // evaluation runs, but not cancelled.
    let job = state.jobs.start(Job::Evaluate)?;
    crate::infra::error::blocking(move || {
        let _job = job;
        evaluate_now(&params)
    })
    .await
}
