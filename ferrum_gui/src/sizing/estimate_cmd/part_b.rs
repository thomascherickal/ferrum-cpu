use super::*;

/// Fill in everything the pure estimate needs from the paths in `p`.
pub fn resolve(kind: JobKind, p: &mut JobParams) {
    p.corpus_bytes = file_len(&p.corpus_path).or(p.corpus_bytes);
    p.text_bytes = file_len(&p.text_path).or(p.text_bytes);
    p.test_bytes = file_len(&p.test_path).or(p.test_bytes);
    p.resume_bytes = file_len(&p.resume_path).or(p.resume_bytes);
    if kind == JobKind::Train {
        if let Some((tokens, docs, vocab)) = token_file_facts(&p.corpus_path) {
            p.corpus_tokens = Some(tokens);
            p.corpus_documents = Some(docs);
            p.corpus_vocab = Some(vocab);
        }
    }
    if kind == JobKind::Evaluate && is_imported(&p.model_path) {
        p.gguf = gguf_facts(&p.model_path);
    } else if matches!(
        kind,
        JobKind::Generate
            | JobKind::Evaluate
            | JobKind::ModelInfo
            | JobKind::RuntimeExport
            | JobKind::Serve
    ) {
        p.slm = slm_facts(&p.model_path);
    } else if matches!(
        kind,
        JobKind::GgufRun | JobKind::GgufFinetune | JobKind::GgufExport | JobKind::GgufInfo
    ) {
        p.gguf = gguf_facts(&p.model_path);
    } else if matches!(kind, JobKind::Prepare | JobKind::Tokenize) {
        p.input_bytes = input_bytes(p).or(p.input_bytes);
    }
}

/// Window-free core of [`estimate_job`]: live hardware, resolved files, no Tauri state.
pub fn estimate_now(kind: JobKind, mut params: JobParams, bench: Option<Throughput>) -> Estimate {
    resolve(kind, &mut params);
    estimate(kind, &params, &hardware::detect(), bench.as_ref())
}

/// Tauri command: time and RAM estimate for one button, from the live hardware.
#[tauri::command]
pub async fn estimate_job(
    state: State<'_, AppState>,
    kind: JobKind,
    params: JobParams,
) -> Result<Estimate, CmdError> {
    let bench = *crate::infra::lock(&state.bench);
    crate::infra::error::blocking_ok(move || estimate_now(kind, params, bench)).await
}
