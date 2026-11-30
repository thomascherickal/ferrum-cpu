use super::*;

/// Generate exactly as `train_transformer generate` does for the same flags:
/// a token budget or stop strings select the token path (`generate_tokens_with`,
/// stop text excluded), otherwise `num_chars` characters. Returns seed +
/// continuation; `on_text` receives only the continuation, as it is produced.
/// Setting `cancel` ends it before the next token, with the text so far.
pub(super) fn generate_once(
    slm: &GenerativeSLM,
    p: &GenParams,
    cancel: Arc<AtomicBool>,
    on_text: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let params = SamplingParams {
        cancel: Some(cancel),
        ..sampling_from(p.temp, p.top_k, p.top_p, p.rep_penalty)?
    };
    let stops = parse_stops(&p.stop);
    let mut rng = Rng::new(p.gen_seed.unwrap_or_else(time_seed));
    let out = if p.max_tokens > 0 || !stops.is_empty() {
        let max_tokens = if p.max_tokens > 0 {
            p.max_tokens
        } else {
            p.num_chars
        };
        slm.generate_tokens_with(&p.seed_text, max_tokens, &stops, &params, &mut rng, on_text)
            .map(|g| format!("{}{}", p.seed_text, g.text))
    } else {
        slm.generate_stream_with(&p.seed_text, p.num_chars, &params, &mut rng, |f| on_text(f))
    };
    crate::infra::fmt_err(out, "generation failed")
}

/// [`generate_once`] that ends as soon as `cancelled()` answers true after a fragment, returning
/// (seed + the text so far, true): the answer sets the engine's cancel flag, which every decode
/// loop checks before its next token.
pub(crate) fn run_generation(
    slm: &GenerativeSLM,
    p: &GenParams,
    cancelled: &dyn Fn() -> bool,
    on_text: &mut dyn FnMut(&str),
) -> Result<(String, bool), String> {
    let flag = Arc::new(AtomicBool::new(false));
    let mut cb = |frag: &str| {
        on_text(frag);
        if cancelled() {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let text = generate_once(slm, p, flag.clone(), &mut cb)?;
    Ok((text, flag.load(Ordering::Relaxed)))
}

/// Load a model and generate text. With `stream = true`, each fragment is
/// emitted as a `gen-fragment` event as it is produced; the full string is also
/// returned. `cancel_job("generate")` ends it after the current fragment and
/// returns the text produced so far.
#[tauri::command]
pub async fn generate_slm<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: GenParams,
) -> Result<String, CmdError> {
    let job = state.jobs.start(Job::Generate)?;
    crate::infra::error::blocking(move || gen_inner(app, params, job)).await
}

pub(super) fn gen_inner<R: Runtime>(
    app: AppHandle<R>,
    p: GenParams,
    job: JobGuard,
) -> Result<String, String> {
    sampling_from(p.temp, p.top_k, p.top_p, p.rep_penalty)?; // fail before the model loads
    checked_path("model path", &p.model_path, true)?;
    let slm = crate::infra::fmt_err(
        GenerativeSLM::load(&p.model_path),
        &format!("cannot load model {}", p.model_path),
    )?;

    ferrum_core::set_verbose(p.verbose);
    let cancelled = || job.cancelled();
    let result = if p.stream {
        run_generation(&slm, &p, &cancelled, &mut |frag| {
            let _ = app.emit("gen-fragment", frag.to_string());
        })
    } else {
        run_generation(&slm, &p, &cancelled, &mut |_| {})
    };
    ferrum_core::set_verbose(false);
    result.map(|(text, _stopped)| text)
}

pub(in super::super) fn one_f32() -> f32 {
    1.0
}
