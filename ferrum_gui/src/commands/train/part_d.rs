use super::*;

pub(super) fn train_inner<R: Runtime>(
    app: AppHandle<R>,
    p: TrainParams,
    job: JobGuard,
) -> Result<TrainResult, String> {
    let (quant, stop) = validate_train(&p, &job)?;
    let (mut token_input, stream_disk, corpus) = load_corpus(&p)?;

    let corpus_id = corpus_id(&p)?;
    ferrum_core::set_verbose(p.verbose);

    // Capture the most recent loss for the result without changing the callback
    // signature.
    let last_loss = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let last_cb = last_loss.clone();
    let app_cb = app.clone();
    // A token budget has no known epoch count: `total` is null then.
    let total = (p.max_tokens == 0).then_some(p.epochs);
    let progress = move |epoch: usize, loss: f32| {
        last_cb.store(loss.to_bits(), std::sync::atomic::Ordering::Relaxed);
        let _ = app_cb.emit(
            "train-progress",
            serde_json::json!({ "epoch": epoch, "total": total, "loss": loss }),
        );
    };

    let mut rng = Rng::new(p.seed);
    let t0 = std::time::Instant::now();

    let slm = match p.method.as_str() {
        "transformer" => {
            let (cfg, val) = transformer_config(&p, stop, corpus_id)?;
            match (token_input.as_mut(), stream_disk, p.val_fraction > 0.0) {
                (Some((file, tok)), _, true) => GenerativeSLM::train_transformer_tokens_validated(
                    file,
                    tok,
                    &cfg,
                    p.threads,
                    &val,
                    &mut rng,
                    |v| progress(v.epoch, v.train_loss),
                ),
                (Some((file, tok)), _, false) => GenerativeSLM::train_transformer_tokens(
                    file, tok, &cfg, p.threads, &mut rng, progress,
                ),
                (None, true, true) => GenerativeSLM::train_transformer_from_path_validated(
                    std::path::Path::new(&p.corpus_path),
                    &cfg,
                    p.threads,
                    &val,
                    &mut rng,
                    |v| progress(v.epoch, v.train_loss),
                ),
                (None, true, false) => GenerativeSLM::train_transformer_from_path(
                    std::path::Path::new(&p.corpus_path),
                    &cfg,
                    p.threads,
                    &mut rng,
                    progress,
                ),
                (None, false, true) => GenerativeSLM::train_transformer_config_validated(
                    &corpus,
                    &cfg,
                    p.threads,
                    &val,
                    &mut rng,
                    |v| progress(v.epoch, v.train_loss),
                ),
                (None, false, false) => GenerativeSLM::train_transformer_config_threaded(
                    &corpus, &cfg, p.threads, &mut rng, progress,
                ),
            }
        }
        other => {
            ferrum_core::set_verbose(false);
            return Err(format!("unknown training method: {other}"));
        }
    }
    .map_err(|e| {
        ferrum_core::set_verbose(false);
        format!("training failed: {e}")
    })?;

    let seconds = t0.elapsed().as_secs_f64();
    let saved = save_as(&slm, &p.model_path, quant);
    // Before the `?`: a failed save must not leave the engine's verbose mode on for later jobs.
    ferrum_core::set_verbose(false);
    saved.map_err(|e| format!("cannot save model {}: {e}", p.model_path))?;

    let result = train_result(&p, &slm, seconds, &last_loss, &job);
    let _ = app.emit("train-done", result.clone());
    Ok(result)
}
