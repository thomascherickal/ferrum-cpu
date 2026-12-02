use super::*;

pub(super) fn gguf_run_inner<R: Runtime>(
    app: AppHandle<R>,
    p: GgufRunParams,
    job: JobGuard,
) -> Result<GgufRunResult, String> {
    let params = sampling_from(p.temp, p.top_k, p.top_p, p.rep_penalty)?;
    let (g, model, tok, text_stops) = load_model(&p, &job)?;
    let (fmt, prompt_ids) = encode_prompt(&p, &g, &tok)?;

    let mut rng = Rng::new(p.gen_seed.unwrap_or_else(time_seed));
    let mut stops: Vec<usize> = tok
        .as_ref()
        .and_then(GgufTokenizer::eos)
        .into_iter()
        .collect();
    if let Some(f) = fmt {
        if let Some(id) = tok
            .as_ref()
            .and_then(|t| t.token_id(ferrum_core::chat_format::stop_token(f)))
        {
            stops.push(id);
        }
    }
    let t0 = std::time::Instant::now();
    let stopped = std::cell::Cell::new(false);
    // With no stop strings the matcher never fires: `generate_cancellable` bit for bit.
    let mut matcher = tok
        .as_ref()
        .map(|t| StopMatcher::new(t, prompt_ids.last().copied().unwrap_or(0), &text_stops));
    // Live text (`gguf-fragment`) and a step count (`gguf-progress`, throttled); the
    // returned result is unchanged and stays authoritative.
    let mut live = tok.as_ref().map(|t| {
        FragmentStream::new(t, |f| {
            let _ = app.emit("gguf-fragment", f.to_string());
        })
    });
    let mut throttle = crate::infra::progress::Throttle::wall();
    let res = model.generate_until_cancellable(
        &prompt_ids,
        p.max_new,
        &params,
        &stops,
        &mut rng,
        &|| {
            let c = job.cancelled();
            stopped.set(stopped.get() || c);
            c
        },
        &mut |out| {
            let hit = matcher.as_mut().is_some_and(|m| m.check(out));
            if !hit {
                if let Some(l) = live.as_mut() {
                    l.push(out);
                }
            }
            if throttle.ready() {
                let _ = app.emit(
                    "gguf-progress",
                    serde_json::json!({ "generated": out.len(), "total": p.max_new }),
                );
            }
            hit
        },
    );
    let out = crate::infra::fmt_err(res, "generation failed")?;
    let seconds = t0.elapsed().as_secs_f32();

    let text = match &tok {
        Some(t) => match matcher.as_ref().and_then(|m| m.cut()) {
            Some(cut) => format!("{}{cut}", p.prompt),
            None => format!("{}{}", p.prompt, t.decode(&out)),
        },
        None => out
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    };
    Ok(GgufRunResult {
        text,
        prompt_tokens: prompt_ids.len(),
        generated: out.len(),
        tokens_per_sec: out.len() as f32 / seconds.max(1e-6),
        seconds,
        stopped: stopped.get(),
    })
}
