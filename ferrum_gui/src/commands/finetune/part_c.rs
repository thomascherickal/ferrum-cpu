use super::*;

/// [`crate::infra::fmt_err`] that also turns the engine's verbose mode off on an error.
pub(super) fn clean<T, E: std::fmt::Display>(r: Result<T, E>, prefix: &str) -> Result<T, String> {
    if r.is_err() {
        ferrum_core::set_verbose(false);
    }
    crate::infra::fmt_err(r, prefix)
}

/// Turn the engine's verbose mode off again (every error after `set_verbose(p.verbose)`).
pub(super) fn cleanup() {
    ferrum_core::set_verbose(false)
}

/// The checks made before any work (the CLI's checks and messages); returns the stop condition.
pub(super) fn validate_finetune(
    p: &FinetuneParams,
    job: &JobGuard,
) -> Result<StopCondition, String> {
    checked_path("output checkpoint path (.flck)", &p.out_path, false)?;
    checked_path("model path", &p.model_path, true)?;
    checked_path("corpus path", &p.corpus_path, true)?;
    if let Some(r) = p.resume.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        checked_path("resume checkpoint path", r, true)?;
    }
    if p.epochs == 0 {
        return Err("epochs must be ≥ 1".into());
    }
    if !(p.lr.is_finite() && p.lr > 0.0) {
        return Err("learning rate must be a positive number".into());
    }
    // Before hours of training, not after (the CLI's checks and messages).
    let stop = stop_condition(job.stop(), p.max_seconds)?;
    if p.sample && !(p.temp.is_finite() && p.temp >= 0.0) {
        return Err(format!(
            "--temp must be a finite number >= 0 (0 = greedy), got {}",
            p.temp
        ));
    }
    Ok(stop)
}

/// Step 1 of [`finetune_inner`]: open + f32-load the base model behind the RAM guard.
pub(super) fn load_base(p: &FinetuneParams) -> Result<(GgufTokenizer, LlamaModel), String> {
    let g = clean(
        Gguf::open(&p.model_path),
        &format!("cannot open {}", p.model_path),
    )?;
    let est = gguf_resident_bytes(&g, None); // f32
    let train_est = est.saturating_mul(4); // weights + grad + Adam m/v
    let hint = "fine-tune a smaller model or enable 'train anyway'";
    if let Err(e) = ram_guard(
        "training memory",
        "",
        train_est,
        available_memory_bytes(),
        p.force,
        hint,
    ) {
        cleanup();
        return Err(e);
    }
    let tok = GgufTokenizer::from_gguf(&g).map_err(|_| {
        cleanup();
        "this GGUF has no tokenizer; text fine-tuning needs one".to_string()
    })?;
    let model = clean(g.load_llama_prec(None), "cannot load model")?;
    Ok((tok, model))
}
