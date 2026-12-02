use super::*;

/// Train a transformer SLM on `corpus` (QAT, int8) and save it to
/// `model_path`. Returns the trained model.
pub(crate) fn train_and_save(
    corpus: &str,
    corpus_path: &str,
    model_path: &str,
    args: &Args,
) -> Result<GenerativeSLM, Box<dyn std::error::Error>> {
    train_and_save_input(Input::Text(corpus), corpus_path, model_path, args)
}

/// [`train_and_save`] over either kind of [`Input`].
pub(crate) fn train_and_save_input(
    input: Input,
    corpus_path: &str,
    model_path: &str,
    args: &Args,
) -> Result<GenerativeSLM, Box<dyn std::error::Error>> {
    // Check before spending time training.
    let quant = args.value("quant").unwrap_or("int8");
    if !matches!(quant, "int8" | "int4" | "f32") {
        return Err(format!("--quant must be int8|int4|f32 (got '{quant}')").into());
    }
    let (preset, cfg, resumed) = checked_config(args, corpus_path, model_path)?;
    let seed: u64 = args.get("seed", 1337);
    // 0 = auto-detect the machine's parallelism; 1 = serial.
    let threads: usize = args.get("threads", 0);
    let mut rng = Rng::new(seed);
    print_banner(
        &input,
        &cfg,
        quant,
        preset,
        corpus_path,
        resumed.is_some(),
        seed,
        threads,
    );

    let t0 = Instant::now();
    let reused_tokenizer =
        !cfg.tokenizer_path.is_empty() && std::path::Path::new(&cfg.tokenizer_path).exists();
    let (slm, early) = fit(input, &cfg, args, threads, &mut rng)?;
    finish(slm, &cfg, quant, model_path, reused_tokenizer, t0, &early)
}
