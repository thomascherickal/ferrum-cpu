use super::*;

pub(super) fn gguf_run(mut d: Draft, p: &JobParams, speed: f64, bw_speed: f64) -> Estimate {
    let Some(g) = p.gguf.clone() else {
        d.note("Choose a GGUF file to get an estimate.");
        return d.done(None, (1.0, 1.0), None, None);
    };
    let bpp = if p.resume_path.trim().is_empty() {
        quant_bytes_per_param(&p.quant)
    } else {
        4.0
    };
    let non_embd = g.params.saturating_sub(g.embed_params) as f64;
    let resident = non_embd * bpp + g.embed_params as f64 * 4.0;
    let streamed = non_embd * bpp
        + if g.has_output_head {
            0.0
        } else {
            g.embed_params as f64 * bpp
        };
    let load = g.params as f64 / (LOAD_MPARAMS_PER_S * 1e6);
    let prompt_tokens = p.prompt_chars as f64 / LLAMA_BYTES_PER_TOKEN + 8.0;
    d.threads = effective_threads(p.threads, d.hw);
    let t = d.threads as f64;
    let mut gflops =
        interp_log(&PREFILL_POINTS, g.params as f64) * interp(&GEMM_THREAD_SCALE, t) * speed;
    if bpp >= 4.0 {
        gflops *= PREFILL_F32_FACTOR;
    }
    let prefill = 2.0 * non_embd * prompt_tokens / (gflops * 1e9);
    let bw = interp_log(&DECODE_BYTES_PER_S, g.params as f64)
        * interp(&DECODE_THREAD_SCALE, t)
        * bw_speed;
    let per_tok = streamed / bw;
    let decode = p.max_new as f64 * per_tok;
    d.note(format!(
        "Load {load:.1} s + prompt {prefill:.1} s (about {} tokens) + up to {} new tokens at {:.1} tokens/s.",
        prompt_tokens.round(), p.max_new, 1.0 / per_tok
    ));
    d.note("Generation stops early at an end-of-text token; ~4 characters per token is assumed.");
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    d.done(
        Some(load + prefill + decode),
        (0.4, 2.5),
        Some(resident),
        limit,
    )
}

pub(super) fn export(mut d: Draft, p: &JobParams) -> Estimate {
    let Some(g) = p.gguf.clone() else {
        d.note("Choose a GGUF file to get an estimate.");
        return d.done(None, (1.0, 1.0), None, None);
    };
    let est_model = (g.params as usize).saturating_mul(4);
    let out = match p.quant.as_str() {
        "f32" => est_model,
        "f16" => est_model / 2,
        _ => est_model / 3,
    };
    let write_peak = est_model.saturating_add(out);
    let resume = !p.resume_path.trim().is_empty();
    let peak = if resume {
        est_model.saturating_mul(4).max(write_peak)
    } else {
        write_peak
    };
    let mut secs = g.params as f64 / (EXPORT_MPARAMS_PER_S * 1e6);
    if resume {
        secs += p.resume_bytes.unwrap_or(0) as f64 / DISK_BYTES_PER_S;
        d.note("Applying a fine-tune checkpoint needs weights + gradients + Adam moments (4x).");
    }
    d.note(format!(
        "Load, re-encode and write at about {EXPORT_MPARAMS_PER_S:.0} million parameters/s."
    ));
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    d.done(Some(secs), (0.5, 2.0), Some(peak as f64), limit)
}
