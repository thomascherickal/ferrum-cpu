use super::*;

/// The testable core of the Export tab: everything `export_gguf` does except
/// event emission. `progress` receives one human-readable line per phase
/// (prefixes: "opening", "loading", "applying", "encoding").
pub(crate) fn do_export(
    p: &ExportParams,
    progress: &dyn Fn(&str),
    cancelled: &dyn Fn() -> bool,
) -> Result<ExportResult, String> {
    // Cancel is polled between the phases; the encode-and-write phase is one call into the
    // engine and cannot be interrupted (it writes `<out>.tmp` and renames it when complete).
    let check = || {
        if cancelled() {
            Err(String::from("export cancelled; no file was written"))
        } else {
            Ok(())
        }
    };
    checked_path("output path (.gguf)", &p.out_path, false)?;
    let quant = ferrum_core::GgufQuant::from_str(&p.quant)
        .ok_or_else(|| format!("unknown output type '{}'", p.quant))?;
    checked_path("source GGUF path", &p.model_path, true)?;
    if let Some(r) = p.resume.as_deref().filter(|s| !s.trim().is_empty()) {
        checked_path("checkpoint path", r, true)?;
    }
    // Whitespace-only checkpoint paths mean "none" (parity with `gguf_run_inner`).
    let resume = p.resume.as_deref().map(str::trim).filter(|s| !s.is_empty());

    progress(&format!("opening {} (streamed)…", p.model_path));
    let g = crate::infra::fmt_err(
        Gguf::open(&p.model_path),
        &format!("cannot open {}", p.model_path),
    )?;

    // Memory guard. Two transient peaks, not additive: applying a checkpoint
    // allocates grads + both Adam moments (≈4× the f32 model — freed before the
    // write), and the write itself holds model + encoded output buffer.
    let est_model = gguf_resident_bytes(&g, None);
    let write_peak = est_model.saturating_add(export_output_estimate(est_model, quant));
    let est = if resume.is_some() {
        est_model.saturating_mul(4).max(write_peak)
    } else {
        write_peak
    };
    let detail = if resume.is_some() {
        ": checkpoint apply needs weights + grads + Adam moments"
    } else {
        ": f32 model + output buffer"
    };
    let hint = "pick a smaller output type or tick 'Export anyway'";
    ram_guard(
        "peak memory",
        detail,
        est,
        available_memory_bytes(),
        p.force,
        hint,
    )?;

    check()?;
    let t0 = std::time::Instant::now();
    progress("loading weights (f32)…");
    let mut model = crate::infra::fmt_err(g.load_llama_prec(None), "cannot load model")?;
    check()?;

    if let Some(ckpt) = resume {
        progress(&format!("applying {ckpt}…"));
        let bytes = crate::infra::fmt_err(
            std::fs::read(ckpt),
            &format!("cannot read checkpoint {ckpt}"),
        )?;
        let mut tr = crate::infra::fmt_err(LlamaTrainer::new(model), "cannot wrap model")?;
        crate::infra::fmt_err(
            tr.load_checkpoint_from_vec(bytes),
            "cannot apply checkpoint",
        )?;
        model = tr.model;
        check()?;
    }

    progress(&format!("encoding + writing ({})…", p.quant));
    crate::infra::fmt_err(
        ferrum_core::write_llama_gguf(&model, &g, quant, &p.out_path),
        "export failed",
    )?;

    let tensor_summary = read_tensor_summary(&p.out_path)?;

    let bytes = std::fs::metadata(&p.out_path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportResult {
        out_path: p.out_path.clone(),
        bytes,
        seconds: t0.elapsed().as_secs_f64(),
        tensor_summary,
    })
}
