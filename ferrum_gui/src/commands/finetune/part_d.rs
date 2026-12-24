use super::*;

/// Steps 3 and 4 of [`finetune_inner`]: build + configure the trainer, resume optimizer state
/// if requested, and set the LR schedule. Returns the trainer, its RNG, the step this run
/// begins at and the steps per epoch.
pub(super) fn build_trainer(
    p: &FinetuneParams,
    model: LlamaModel,
    tokens: &[usize],
    seq: usize,
    batch: usize,
    corpus_id: String,
) -> Result<(LlamaTrainer, Rng, u64, u64), String> {
    // ponytail: `load_llama_prec(None)` in `load_base` yields f32 weights, the one thing `new`
    // refuses.
    let mut tr = LlamaTrainer::new(model).expect("f32 weights");
    tr.set_optimizer(Adam::new(p.lr));
    tr.set_weight_decay(p.weight_decay.max(0.0));
    tr.set_dropout(p.dropout);
    tr.set_grad_clip(if p.clip > 0.0 { Some(p.clip) } else { None });
    tr.set_qat(p.qat);

    let num_windows = tokens.len() - seq + 1;
    let steps_per_epoch = num_windows.div_ceil(batch) as u64;

    // 4. Resume optimizer state if requested.
    let rng = if let Some(ckpt) = p.resume.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let bytes = std::fs::read(ckpt).map_err(|e| {
            cleanup();
            format!("cannot read checkpoint {ckpt}: {e}")
        })?;
        tr.load_checkpoint_from_vec(bytes).map_err(|e| {
            cleanup();
            format!("cannot resume from {ckpt}: {e}")
        })?
    } else {
        Rng::new(p.seed)
    };
    // Refuses a resume on another corpus, batch or sequence length; notes changed lr settings
    // in the log. The returned step is where this run's first epoch began.
    let run = FinetuneRun {
        corpus_id: Some(corpus_id),
        batch,
        seq,
        lr: p.lr,
        warmup: p.warmup,
        clip: p.clip,
        weight_decay: p.weight_decay.max(0.0),
        dropout: p.dropout,
    };
    let base = tr.begin_run(&run, tokens.len()).map_err(|e| {
        cleanup();
        format!("cannot resume: {e}")
    })?;

    // The schedule spans the *cumulative* step timeline (after any resume), so a
    // resumed run does not start past total_steps — which would pin the LR at 0.
    if p.warmup > 0 {
        let total = base + steps_per_epoch * p.epochs as u64;
        tr.set_lr_schedule(Some(LrSchedule::warmup_cosine(
            p.lr,
            p.warmup,
            total.max(p.warmup + 1),
        )));
    }
    Ok((tr, rng, base, steps_per_epoch))
}

/// The optional sample from the tuned model, like the CLI.
pub(super) fn draw_sample(
    p: &FinetuneParams,
    tok: &GgufTokenizer,
    tokens: &[usize],
    tr: &LlamaTrainer,
) -> Result<String, String> {
    let mut prompt: Vec<usize> = tok.bos().into_iter().collect();
    if prompt.is_empty() {
        prompt.push(tokens[0]);
    }
    let stops: Vec<usize> = tok.eos().into_iter().collect();
    let mut grng = Rng::new(time_seed());
    let params = SamplingParams::with_temperature(p.temp);
    match tr
        .model
        .generate(&prompt, p.sample_tokens, &params, &stops, &mut grng)
    {
        Ok(out) => Ok(tok.decode(&out)),
        Err(e) => {
            cleanup();
            Err(format!("sample generation failed: {e}"))
        }
    }
}
