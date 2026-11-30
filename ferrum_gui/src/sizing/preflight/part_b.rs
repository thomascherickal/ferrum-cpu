use super::*;

/// Pure core of [`preflight_train`]: the form values (with corpus facts already resolved) and the
/// hardware in, the panel out.
pub fn preflight(p: &JobParams, hw: &HardwareInfo, bench: Option<&Throughput>) -> Preflight {
    let problems = problems(p);
    let mut out = Preflight {
        params: None,
        peak_ram_mb: None,
        ram_available_mb: hw.ram_available_mb.map(|m| m as f64),
        ram_limit_mb: None,
        fits_in_ram: true,
        seconds: None,
        llama_cpp: llama_cpp(p.corpus_vocab.unwrap_or(p.vocab_size)),
        corpus: p.corpus_tokens.map(|tokens| CorpusInfo {
            tokens,
            documents: p.corpus_documents.unwrap_or(0),
            vocab: p.corpus_vocab.unwrap_or(0),
            ram_scales_with_corpus: false,
            note: "Token file: the ids stay on disk and only the current minibatch's windows are read, so the RAM figure does not depend on how large the corpus is.".into(),
        }).or_else(|| {
            let bytes = p.corpus_bytes.filter(|&b| p.vocab_size >= 256 && b >= ferrum_core::STREAM_CORPUS_THRESHOLD)?;
            let est_tokens = (bytes as f64 / crate::sizing::estimate::bytes_per_token(p.vocab_size)).round() as u64;
            Some(CorpusInfo {
                tokens: est_tokens,
                documents: 0,
                vocab: p.vocab_size,
                ram_scales_with_corpus: false,
                note: "Large text corpus (≥ 8 MB): streamed directly from disk through a temporary token file so RAM does not grow with the corpus size.".into(),
            })
        }),
        problems,
    };
    if !out.problems.is_empty() {
        return out;
    }
    // Character-level models have one token per distinct character; the estimate assumes
    // plain ASCII (128), as `estimate::train` does.
    let vocab = p
        .corpus_vocab
        .unwrap_or(if p.vocab_size == 0 { 128 } else { p.vocab_size });
    match TransformerNet::check_size(
        vocab,
        p.context_len,
        p.embed_dim,
        p.hidden_dim,
        p.num_blocks,
    ) {
        Ok(n) => out.params = Some(n as u64),
        Err(e) => {
            out.problems
                .push(format!("This model is too large to train: {e}"));
            return out;
        }
    }
    let est = estimate(JobKind::Train, p, hw, bench);
    out.peak_ram_mb = est.peak_ram_mb;
    out.ram_limit_mb = est.ram_limit_mb;
    out.fits_in_ram = est.fits_in_ram;
    out.seconds = est.seconds;
    out
}

/// Pre-flight for the Train tab: parameter count, estimated peak RAM against the free RAM, and
/// the llama.cpp badge, from the form values. Reads only file sizes; trains nothing.
#[tauri::command]
pub async fn preflight_train(
    state: State<'_, AppState>,
    params: JobParams,
) -> Result<Preflight, CmdError> {
    let bench = *crate::infra::lock(&state.bench);
    crate::infra::error::blocking_ok(move || {
        let mut params = params;
        resolve(JobKind::Train, &mut params);
        preflight(&params, &hardware::detect(), bench.as_ref())
    })
    .await
}
