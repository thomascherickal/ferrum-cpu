use super::*;

impl Stats {
    /// From a summed negative log-likelihood (nats) over `tokens` predictions, as `eval-gguf`.
    pub(super) fn from_nll(total_nll: f64, tokens: usize) -> Self {
        let cross_entropy = (total_nll / tokens as f64) as f32;
        Stats {
            tokens,
            cross_entropy,
            bits_per_token: cross_entropy / std::f32::consts::LN_2,
            perplexity: cross_entropy.exp(),
        }
    }
}

/// Read a text file for scoring; refuses devices and (unless `lossy`) invalid UTF-8.
pub(super) fn read_text(what: &str, path: &str, lossy: bool) -> Result<String, String> {
    checked_path(what, path, true)?;
    let bytes = crate::infra::fmt_err(std::fs::read(path), &format!("cannot read {path}"))?;
    let text = if lossy {
        String::from_utf8_lossy(&bytes).into_owned()
    } else {
        String::from_utf8(bytes).map_err(|e| {
            format!("cannot read {path}: {e} (tick 'Decode invalid UTF-8 lossily' to replace bad bytes)")
        })?
    };
    if text.trim().is_empty() {
        return Err(format!("{what} {path} is empty"));
    }
    Ok(text)
}

pub(super) fn nonblank(s: &Option<String>) -> Option<&str> {
    s.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

/// Is `path` an imported Llama/Qwen GGUF (as opposed to a Ferrum model)?
pub(super) fn is_imported(path: &str) -> bool {
    Gguf::open(path)
        .ok()
        .and_then(|g| g.architecture().map(|a| a == "llama" || a == "qwen2"))
        .unwrap_or(false)
}

/// The testable core of the Evaluate tab: everything `evaluate_slm` does without the job slot.
pub(crate) fn evaluate_now(p: &EvalParams) -> Result<Vec<EvalRow>, String> {
    checked_path("model path", &p.model_path, true)?;
    let mut texts: Vec<(&str, String)> = Vec::new();
    match (p.text.as_deref(), nonblank(&p.text_path)) {
        (Some(t), _) if !t.trim().is_empty() => texts.push(("held-out", t.to_string())),
        (_, Some(path)) => {
            texts.push(("held-out", read_text("held-out text path", path, p.lossy)?))
        }
        _ => return Err("provide held-out text or a text file to evaluate against".into()),
    }
    if let Some(path) = nonblank(&p.test_path) {
        texts.push(("test", read_text("test text path", path, p.lossy)?));
    }
    let name = file_name(&p.model_path);
    if is_imported(&p.model_path) {
        return score_llama(p, &name, &texts);
    }
    let slm = crate::infra::fmt_err(
        GenerativeSLM::load(&p.model_path),
        &format!("cannot load model {}", p.model_path),
    )?;
    texts
        .iter()
        .map(|(label, text)| {
            let t0 = std::time::Instant::now();
            let ev = crate::infra::fmt_err(slm.evaluate(text), "evaluation failed")?;
            let s = Stats {
                tokens: ev.num_predictions,
                cross_entropy: ev.cross_entropy,
                bits_per_token: ev.bits_per_token,
                perplexity: ev.perplexity,
            };
            let seconds = t0.elapsed().as_secs_f64();
            Ok(row(
                &name,
                label,
                s,
                slm.meta.output_dim,
                text.len(),
                seconds,
            ))
        })
        .collect()
}
