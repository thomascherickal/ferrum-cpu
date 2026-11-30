use super::*;

/// A learning rate must be a positive finite number; anything else trains garbage.
pub(crate) fn check_lr(lr: f32) -> Result<(), Box<dyn std::error::Error>> {
    if lr.is_finite() && lr > 0.0 {
        Ok(())
    } else {
        Err(format!("--lr must be a positive, finite number (got {lr})").into())
    }
}

/// Regularisation / clipping flags: dropout in [0, 1), weight decay and gradient clip finite and
/// >= 0. NaN or out-of-range values otherwise train garbage that is only noticed at the end.
pub(crate) fn check_regularizers(dropout: f32, weight_decay: f32, clip: f32) -> Result<(), String> {
    if !(dropout.is_finite() && (0.0..1.0).contains(&dropout)) {
        return Err(format!("--dropout must be in [0, 1), got {dropout}"));
    }
    if !(weight_decay.is_finite() && weight_decay >= 0.0) {
        return Err(format!(
            "--weight_decay must be a finite number >= 0, got {weight_decay}"
        ));
    }
    if !(clip.is_finite() && clip >= 0.0) {
        return Err(format!("--clip must be a finite number >= 0, got {clip}"));
    }
    Ok(())
}

/// `--tokens` is a budget: a finite number >= 0 (0 = use --epochs). `nan`, `-5` and `inf` parse
/// but would mean "no budget" or "train forever".
pub(crate) fn check_token_budget(tokens: f64) -> Result<(), String> {
    if tokens.is_finite() && tokens >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "--tokens must be a finite number >= 0, got {tokens}"
        ))
    }
}

/// `--temp` must be a finite number >= 0 (0 = greedy). `nan`/`inf` parse as floats, and a
/// negative or NaN value would silently turn into greedy / near-greedy decoding.
pub(crate) fn check_temp(temp: f32) -> Result<(), String> {
    if temp.is_finite() && temp >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "--temp must be a finite number >= 0 (0 = greedy), got {temp}"
        ))
    }
}

/// The sampler flags shared by `generate`/`run` and `run-gguf`, validated: `--temp` (default
/// `temp_default`), `--top-k`, `--top-p` in (0, 1] (as `ferrum-serve`) and a positive finite repetition penalty
/// read from `rep_flag` (a value <= 0 or NaN would silently disable it).
pub(crate) fn sampling_params(
    args: &Args,
    temp_default: f32,
    rep_flag: &str,
) -> Result<ferrum_core::SamplingParams, String> {
    let params = ferrum_core::SamplingParams {
        temperature: args.get("temp", temp_default),
        top_k: args.get("top-k", 0),
        top_p: args.get("top-p", 1.0),
        repetition_penalty: args.get(rep_flag, 1.0),
        ..Default::default()
    };
    check_temp(params.temperature)?;
    if !(params.top_p > 0.0 && params.top_p <= 1.0) {
        return Err(format!(
            "--top-p must be a number in (0, 1], got {}",
            params.top_p
        ));
    }
    if !(params.repetition_penalty.is_finite() && params.repetition_penalty > 0.0) {
        return Err(format!(
            "--{rep_flag} must be a positive, finite number, got {}",
            params.repetition_penalty
        ));
    }
    Ok(params)
}

/// Most data-parallel shards / worker threads a run may ask for; more is never useful.
pub(crate) const MAX_THREADS: usize = 1024;

/// `--epochs 0` trains nothing yet saves a model; with a `--tokens` budget the epoch count is
/// ignored, so `train` only checks it when there is no budget (`hint_tokens`).
pub(crate) fn check_epochs(epochs: usize, hint_tokens: bool) -> Result<(), String> {
    if epochs >= 1 {
        return Ok(());
    }
    let hint = if hint_tokens { ", or set --tokens" } else { "" };
    Err(format!("--epochs must be at least 1{hint} (got {epochs})"))
}
