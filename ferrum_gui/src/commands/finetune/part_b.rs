use super::*;

pub(super) fn finetune_inner<R: Runtime>(
    app: AppHandle<R>,
    p: FinetuneParams,
    job: JobGuard,
) -> Result<FinetuneResult, String> {
    let stop = validate_finetune(&p, &job)?;
    ferrum_core::set_verbose(p.verbose);

    // 1. Open + f32-load the base model.
    let (tok, model) = load_base(&p)?;

    // 2. Read + tokenize the corpus.
    let (tokens, corpus_id, seq, batch) = read_corpus(&p, &tok, model.cfg.context_len)?;

    // 3. Build + configure the trainer.
    let (mut tr, mut rng, base, steps_per_epoch) =
        build_trainer(&p, model, &tokens, seq, batch, corpus_id)?;

    let threads = thread_count(p.threads);

    // 5. Train, streaming per-epoch progress.
    let t0 = std::time::Instant::now();
    let mut first_loss = f32::NAN;
    let mut final_loss = f32::NAN;
    let total_steps = base + steps_per_epoch * p.epochs as u64;
    let mut epochs_run = 0;
    let mut stopped = false;
    let mut cancelled = false;
    for e in 0..p.epochs {
        // A cancel ends the epoch after a step (never the last step of the run).
        let (loss, halted) =
            match tr.finetune_epoch_until(&tokens, seq, batch, &mut rng, threads, &mut |step| {
                let cause = if step < total_steps {
                    stop.should_stop()
                } else {
                    None
                };
                cancelled |= cause == Some(StopCause::Cancelled);
                cause.is_some()
            }) {
                Ok(r) => r,
                Err(err) => {
                    cleanup();
                    return Err(format!("fine-tuning failed: {err}"));
                }
            };
        epochs_run = e + 1;
        stopped = halted;
        if e == 0 {
            first_loss = loss;
        }
        final_loss = loss;
        let _ = app.emit(
            "finetune-progress",
            serde_json::json!({
                "epoch": e + 1, "total": p.epochs, "loss": loss, "ppl": loss.exp(),
            }),
        );
        if halted {
            break;
        }
    }
    let seconds = t0.elapsed().as_secs_f64();

    // Optional sample from the tuned model (not after a Stop), like the CLI.
    let sample = if p.sample && !cancelled {
        Some(draw_sample(&p, &tok, &tokens, &tr)?)
    } else {
        None
    };

    // 6. Save the checkpoint.
    let bytes = tr.save_checkpoint(&rng);
    write_atomic(&p.out_path, &bytes).map_err(|e| {
        cleanup();
        format!("cannot write {}: {e}", p.out_path)
    })?;
    cleanup();

    let result = FinetuneResult {
        out_path: p.out_path.clone(),
        epochs: epochs_run,
        first_loss,
        final_loss,
        seconds,
        tokens: tokens.len(),
        steps: tr.step_count(),
        bytes: bytes.len() as u64,
        stopped,
        sample,
    };
    let _ = app.emit("finetune-done", result.clone());
    Ok(result)
}
