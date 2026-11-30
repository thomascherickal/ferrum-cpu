use super::*;

/// Encode a corpus with a tokenizer file into a token file that Train can learn from.
/// Progress streams as `tokenize-progress` events; `cancel_job("tokenize")` ends the run
/// between documents and writes no file.
#[tauri::command]
pub async fn tokenize_corpus<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: TokenizeParams,
) -> Result<TokenizeResult, CmdError> {
    let job = state.jobs.start(Job::Tokenize)?;
    crate::infra::error::blocking(move || {
        let mut emit = |p: TokenizeProgress| {
            let _ = app.emit(
                "tokenize-progress",
                serde_json::json!({
                    "file": p.file, "files": p.files, "path": p.path,
                    "bytesDone": p.bytes_done, "bytesTotal": p.bytes_total, "tokens": p.tokens,
                }),
            );
        };
        do_tokenize(&params, job.stop().clone(), &mut emit)
    })
    .await
}
