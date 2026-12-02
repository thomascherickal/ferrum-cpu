use super::*;

pub(super) fn train(mut d: Draft, p: &JobParams, speed: f64) -> Estimate {
    let none = |mut d: Draft, why: &str| {
        d.note(why);
        d.done(None, (1.0, 1.0), None, None)
    };
    if p.context_len == 0 || p.embed_dim == 0 || p.num_blocks == 0 || p.hidden_dim == 0 {
        return none(d, "Fill in the model size to get an estimate.");
    }
    if p.num_heads == 0 || !p.embed_dim.is_multiple_of(p.num_heads) {
        return none(
            d,
            "The embedding dimension must be divisible by the number of heads.",
        );
    }
    if p.batch_size == 0 || (p.epochs == 0 && p.max_tokens == 0) {
        return none(d, "Set epochs (or a token budget) and a batch size.");
    }
    // Character-level models (vocab 0) have one token per distinct character; assume plain ASCII.
    // A token file fixes the vocabulary: it is the tokenizer's, whatever the Vocab field says.
    let vocab = p
        .corpus_vocab
        .unwrap_or(if p.vocab_size == 0 { 128 } else { p.vocab_size });
    let n = match TransformerNet::check_size(
        vocab,
        p.context_len,
        p.embed_dim,
        p.hidden_dim,
        p.num_blocks,
    ) {
        Ok(n) => n as u64,
        Err(e) => return none(d, &format!("This model is too large to train: {e}")),
    };
    let (corpus, tokens) = train_corpus(&mut d, p);
    let ctx = p.context_len as f64;
    let stride = if p.window_stride == 0 {
        ctx
    } else {
        p.window_stride as f64
    };
    let per_epoch = tokens * ctx / stride;
    let (total, how) = if p.max_tokens > 0 {
        (p.max_tokens as f64, "token budget".to_string())
    } else {
        (
            per_epoch * p.epochs as f64,
            format!("{} epoch(s)", p.epochs),
        )
    };
    d.threads = effective_threads(p.threads, d.hw).min(p.batch_size);
    let m = matmul_params(n, vocab, p.embed_dim, p.context_len);
    let flops_tok = 6.0 * m + 12.0 * (p.num_blocks * p.context_len * p.embed_dim) as f64;
    let scale = interp(&TRAIN_THREAD_SCALE, d.threads as f64);
    let rate = (train_gflops_8(m) * scale).max(TRAIN_FLOOR_GFLOPS) * 1e9 * speed / flops_tok;
    let tokenize = if p.corpus_tokens.is_none() && p.vocab_size >= 256 {
        corpus / 1024.0 * TOKENIZE_MS_PER_KB / 1000.0 / speed
    } else {
        0.0
    };
    let secs = total / rate + tokenize;
    d.note(format!(
        "{n} parameters, about {} tokens trained ({how}), {} tokens/s on {} thread(s); tokenizer {tokenize:.1} s.",
        total.round(), rate.round(), d.threads
    ));
    if d.threads > 8 {
        d.note("Speed-up beyond 8 threads was not measured; assumed flat.");
    }
    let windows =
        ((tokens as usize).saturating_sub(p.context_len + 1)) / stride.max(1.0) as usize + 1;
    let peak = TransformerNet::estimate_train_peak_bytes(
        vocab,
        p.context_len,
        p.embed_dim,
        p.num_heads,
        p.hidden_dim,
        p.num_blocks,
        windows,
        p.batch_size,
        d.threads,
    )
    .ok()
    .map(|b| b as f64);
    let limit =
        d.hw.ram_available_mb
            .map(|a| (a as f64 * TRAIN_RAM_FRACTION).min(TRAIN_RAM_CAP_MB));
    let mut est = d.done(Some(secs), (0.6, 1.6), peak, limit);
    if !est.fits_in_ram {
        est.notes.push("Training will be refused: it needs more than 3/4 of your free RAM. Lower batch, context, embed or blocks.".into());
    }
    est
}
