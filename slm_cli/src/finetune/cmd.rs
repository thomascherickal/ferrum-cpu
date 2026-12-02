use super::flags::{check_flags, Hyper};
use super::*;

/// Fine-tune an imported GGUF (f32) with the full AdamW stack and write a
/// checkpoint that `run-gguf --resume` (or a later `finetune-gguf --resume`) can
/// apply back over the base GGUF.
pub(crate) fn cmd_finetune_gguf(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    check_flags(args)?;
    let gguf_path = &args.positional[0];
    let corpus_path = &args.positional[1];
    let out_path = &args.positional[2];
    check_distinct_paths(&[
        ("the output", out_path),
        ("the model", gguf_path),
        ("the corpus", corpus_path),
    ])?;
    check_writable(out_path)?; // before hours of training, not after
    let stop = crate::stop::condition(args, out_path)?;

    // 1. Open + f32-load the base model (training needs full-precision masters).
    let (est, tok, model) = open_model(args, gguf_path)?;
    // 2. Read + tokenize the corpus.
    let (tokens, corpus_id) = corpus_tokens(&tok, corpus_path)?;
    // 3. Hyperparameters.
    let hp = Hyper::from_args(args, model.cfg.context_len, tokens.len())?;
    // 4. Build + configure the trainer (5. resuming its optimizer state if requested).
    let (mut tr, mut rng, base, threads) = trainer(model, &hp, args, est, tokens.len(), corpus_id)?;
    // 6. Train.
    let stopped = train_epochs(&mut tr, &mut rng, &tokens, &hp, base, threads, &stop)?;
    // 7. Save the checkpoint (weights + optimizer moments + RNG + step).
    save_checkpoint(&tr, &rng, gguf_path, out_path)?;
    crate::stop::report(&stop, stopped, Some(out_path));
    // 8. Optional sample generation from the fine-tuned model (not after a Ctrl-C).
    print_sample(args, &tr, &tok, &tokens)
}
