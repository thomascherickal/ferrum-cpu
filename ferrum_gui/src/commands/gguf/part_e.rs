use super::*;

/// Check the paths, open the GGUF behind the RAM guard, refuse stop strings without a
/// tokenizer, load the model and overlay a fine-tune checkpoint (a step of
/// [`gguf_run_inner`]).
pub(super) fn load_model(
    p: &GgufRunParams,
    job: &JobGuard,
) -> Result<(Gguf, LlamaModel, Option<GgufTokenizer>, Vec<String>), String> {
    checked_path("model path", &p.model_path, true)?;
    if let Some(r) = p.resume.as_deref().filter(|s| !s.trim().is_empty()) {
        checked_path("checkpoint path", r, true)?;
    }
    // A fine-tune checkpoint holds f32 weights, so applying one forces f32.
    let resume = p.resume.as_ref().filter(|s| !s.trim().is_empty()).cloned();
    let prec = if resume.is_some() {
        None
    } else {
        parse_quant(&p.quant)?
    };
    let g = crate::infra::fmt_err(
        Gguf::open(&p.model_path),
        &format!("cannot open {}", p.model_path),
    )?;

    // Memory guard before the (potentially large) load.
    let est = gguf_resident_bytes(&g, prec);
    let hint = "choose a smaller quant or enable 'load anyway'";
    ram_guard(
        "resident memory",
        "",
        est,
        available_memory_bytes(),
        p.force,
        hint,
    )?;

    let tok = GgufTokenizer::from_gguf(&g).ok();
    let text_stops = parse_stops(&p.stop);
    if tok.is_none() && !text_stops.is_empty() {
        return Err("stop strings need a tokenizer; this GGUF has none (enter token IDs without stop strings)".into());
    }
    not_cancelled(job)?;
    let mut model = crate::infra::fmt_err(g.load_llama_prec(prec), "cannot load model")?;
    not_cancelled(job)?;

    // Overlay fine-tuned weights from a checkpoint, if requested.
    if let Some(ckpt) = &resume {
        let bytes = crate::infra::fmt_err(
            std::fs::read(ckpt),
            &format!("cannot read checkpoint {ckpt}"),
        )?;
        let mut tr = crate::infra::fmt_err(LlamaTrainer::new(model), "cannot wrap model")?;
        crate::infra::fmt_err(
            tr.load_checkpoint_from_vec(bytes),
            &format!("cannot apply checkpoint {ckpt}"),
        )?;
        model = tr.model;
    }
    Ok((g, model, tok, text_stops))
}
