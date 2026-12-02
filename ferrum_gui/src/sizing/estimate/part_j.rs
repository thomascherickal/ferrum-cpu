use super::*;

/// The text bytes to tokenize and the tokens trained per epoch, from a token file or a
/// text corpus (a step of [`train`]).
pub(super) fn train_corpus(d: &mut Draft, p: &JobParams) -> (f64, f64) {
    let val = f64::from(p.val_fraction).clamp(0.0, 0.5);
    let stream_text = p.corpus_tokens.is_none()
        && p.vocab_size >= 256
        && p.corpus_bytes
            .is_some_and(|b| b >= ferrum_core::STREAM_CORPUS_THRESHOLD);
    match p.corpus_tokens {
        Some(t) => {
            d.note(format!(
                "Token file: {t} tokens stay on disk and only the current minibatch's windows are read, so RAM does not grow with the corpus size and there is no tokenizing time."
            ));
            (0.0, t as f64 * (1.0 - val))
        }
        None => {
            let corpus = p.corpus_bytes.unwrap_or_else(|| {
                d.note("Corpus not found yet: assuming 100 KB of text.");
                100_000
            }) as f64;
            if stream_text {
                d.note(format!(
                    "Large BPE text corpus ({:.1} MB >= 8 MB): streamed directly from disk through a temporary token file so RAM does not grow with the corpus size.",
                    corpus / 1e6
                ));
            }
            (corpus, corpus / bytes_per_token(p.vocab_size) * (1.0 - val))
        }
    }
}

pub(super) fn slm_or_default(d: &mut Draft, p: &JobParams) -> SlmFacts {
    p.slm.clone().unwrap_or_else(|| {
        d.note("No model chosen yet: assuming a 0.5M-parameter model.");
        SlmFacts {
            params: 507_552,
            matmul_params: 396_960,
            vocab: 1024,
            file_bytes: 0,
        }
    })
}

pub(super) fn generate(mut d: Draft, p: &JobParams, speed: f64) -> Estimate {
    let s = slm_or_default(&mut d, p);
    // A token budget (`max_new`) replaces the character budget, as in `generate_tokens`.
    let tokens = if p.max_new > 0 {
        p.max_new as f64
    } else {
        p.num_chars as f64 / bytes_per_token(s.vocab)
    };
    let per_token = 2.0 * s.matmul_params as f64 / (GEN_GFLOPS * 1e9 * speed);
    d.note(format!(
        "About {} tokens at {:.2} ms each; generation is serial, so extra cores do not help.",
        tokens.round(),
        per_token * 1000.0
    ));
    d.threads = 1;
    let secs = 0.05 + s.file_bytes as f64 / DISK_BYTES_PER_S + tokens * per_token;
    d.note("RAM shown is an upper bound (weights as f32).");
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    d.done(Some(secs), (0.5, 2.0), Some(s.params as f64 * 4.0), limit)
}
