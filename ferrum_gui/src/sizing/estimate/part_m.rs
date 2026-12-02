use super::*;

pub(super) fn finetune(mut d: Draft, p: &JobParams, speed: f64) -> Estimate {
    let Some(g) = p.gguf.clone() else {
        d.note("Choose a GGUF file to get an estimate.");
        return d.done(None, (1.0, 1.0), None, None);
    };
    let corpus = p.corpus_bytes.unwrap_or_else(|| {
        d.note("Corpus not found yet: assuming 100 KB of text.");
        100_000
    }) as f64;
    let tokens = corpus / LLAMA_BYTES_PER_TOKEN + 1.0;
    let ctx = if g.context_len == 0 {
        p.seq_len
    } else {
        g.context_len
    };
    let seq = p.seq_len.min(ctx).max(2) as f64;
    if tokens < seq || p.epochs == 0 || p.batch_size == 0 {
        d.note("The corpus is shorter than the sequence length, or epochs/batch are empty: fine-tuning would fail.");
        return d.done(None, (1.0, 1.0), None, None);
    }
    // Every epoch trains on every overlapping window of `seq` tokens.
    let passes = (tokens - seq + 1.0) * seq * p.epochs as f64;
    let non_embd = g.params.saturating_sub(g.embed_params) as f64;
    let head = if g.has_output_head {
        0.0
    } else {
        g.embed_params as f64
    };
    d.threads = effective_threads(p.threads, d.hw).min(p.batch_size);
    let gflops = interp_log(&FT_POINTS, g.params as f64)
        * interp(&FT_THREAD_SCALE, d.threads as f64)
        * speed;
    let train = 6.0 * (non_embd + head) * passes / (gflops * 1e9);
    let load = g.params as f64 / (LOAD_MPARAMS_PER_S * 1e6);
    d.note(format!(
        "{} epoch(s) over about {} windows of {} tokens, {gflops:.1} GFLOP/s on {} thread(s).",
        p.epochs,
        (tokens - seq + 1.0).round(),
        seq,
        d.threads
    ));
    d.note("Rates were measured on a 1M model and derived from a 135M model (3 threads); other sizes are interpolated.");
    d.note("Peak RAM is about 12x the f32 weights (measured); the app's own check only counts 4x.");
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    let peak = (g.params as usize)
        .saturating_mul(4)
        .saturating_mul(FT_PEAK_FACTOR) as f64;
    d.done(Some(load + train), (0.4, 2.5), Some(peak), limit)
}
