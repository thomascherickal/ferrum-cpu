use super::*;

/// `eval-gguf` for the GUI: load at the chosen precision (with the same RAM guard), optionally
/// apply a fine-tune checkpoint, then `score_rolling` every text.
pub(super) fn score_llama(
    p: &EvalParams,
    name: &str,
    texts: &[(&str, String)],
) -> Result<Vec<EvalRow>, String> {
    let resume = nonblank(&p.resume);
    if let Some(r) = resume {
        checked_path("checkpoint path", r, true)?;
    }
    // A checkpoint holds f32 weights, so applying one needs an f32 load.
    let prec = if resume.is_some() {
        None
    } else {
        parse_quant(&p.quant)?
    };
    let g = crate::infra::fmt_err(
        Gguf::open(&p.model_path),
        &format!("cannot open {}", p.model_path),
    )?;
    let Ok(tok) = GgufTokenizer::from_gguf(&g) else {
        return Err("this GGUF has no tokenizer; perplexity needs one".to_string());
    };
    let mut est = gguf_resident_bytes(&g, prec);
    if let Some(ckpt) = resume {
        // The model, the checkpoint's bytes and one decoded parameter at a time (as `eval-gguf`).
        let len =
            std::fs::metadata(ckpt).map_or(0, |m| usize::try_from(m.len()).unwrap_or(usize::MAX));
        est = est.saturating_add(len).saturating_add(est / 2);
    }
    let hint = "choose a smaller precision or tick 'load anyway'";
    ram_guard(
        "resident memory",
        "",
        est,
        available_memory_bytes(),
        p.force,
        hint,
    )?;
    let mut model = crate::infra::fmt_err(g.load_llama_prec(prec), "cannot load model")?;
    if let Some(ckpt) = resume {
        let bytes = crate::infra::fmt_err(
            std::fs::read(ckpt),
            &format!("cannot read checkpoint {ckpt}"),
        )?;
        crate::infra::fmt_err(
            apply_checkpoint_weights(&mut model, bytes),
            &format!("cannot apply checkpoint {ckpt}"),
        )?;
    }
    let max_window = model.cfg.context_len;
    let window = if p.ctx == 0 {
        DEFAULT_WINDOW.min(max_window)
    } else {
        p.ctx
    };
    if window < 2 || window > max_window {
        return Err(format!(
            "the scoring window must be between 2 and {max_window} tokens (got {window})"
        ));
    }
    texts
        .iter()
        .map(|(label, text)| {
            // The BOS token (when the tokenizer adds one) lets the first text token be scored too.
            let mut ids: Vec<usize> = tok.prefix_bos().into_iter().collect();
            ids.extend(tok.encode(text));
            if ids.len() < 2 {
                return Err(format!(
                    "the {label} text is too short: scoring needs at least two tokens"
                ));
            }
            let t0 = std::time::Instant::now();
            let score =
                crate::infra::fmt_err(model.score_rolling(&ids, window), "evaluation failed")?;
            let seconds = t0.elapsed().as_secs_f64();
            let s = Stats::from_nll(-score.logprob, score.n_tokens);
            Ok(row(
                name,
                label,
                s,
                model.cfg.vocab_size,
                text.len(),
                seconds,
            ))
        })
        .collect()
}
