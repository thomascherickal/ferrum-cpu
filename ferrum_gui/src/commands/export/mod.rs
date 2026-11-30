//! The Export tab: write a loaded, optionally fine-tuned, llama/qwen2 model
//! back out as a runnable GGUF at a chosen quantisation.

use super::guard::{available_memory_bytes, gguf_resident_bytes, ram_guard};
use crate::infra::error::CmdError;
use crate::infra::jobs::Job;
use crate::infra::paths::checked_path;
use crate::AppState;
use ferrum_core::{Gguf, LlamaTrainer};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Runtime, State};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportParams {
    pub model_path: String,
    pub out_path: String,
    /// Output type name, parsed by `GgufQuant::from_str` ("q8_0", "q4_k", "f16", …).
    pub quant: String,
    /// Optional `.flck` fine-tune checkpoint to overlay before export.
    pub resume: Option<String>,
    /// Bypass the RAM guard.
    pub force: bool,
    pub verbose: bool,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    pub out_path: String,
    pub bytes: u64,
    pub seconds: f64,
    /// Per-type tensor counts of the written file, e.g. "42× Q6_K, 19× F32".
    pub tensor_summary: String,
}

/// Output-buffer size estimate for the RAM guard: the whole encoded file is
/// built in memory before the atomic write, so a lossless f32 target costs a
/// second model's worth; f16 half; quantized targets ≤ ~a third (conservative).
fn export_output_estimate(est_model: usize, quant: ferrum_core::GgufQuant) -> usize {
    use ferrum_core::GgufQuant as Q;
    match quant {
        Q::F32 => est_model,
        Q::F16 => est_model / 2,
        _ => est_model / 3,
    }
}

/// Human name for the GGML tensor-type ids the exporter can emit.
fn ggml_type_name(t: u32) -> String {
    match t {
        0 => "F32".into(),
        1 => "F16".into(),
        2 => "Q4_0".into(),
        3 => "Q4_1".into(),
        6 => "Q5_0".into(),
        7 => "Q5_1".into(),
        8 => "Q8_0".into(),
        9 => "Q8_1".into(),
        12 => "Q4_K".into(),
        13 => "Q5_K".into(),
        14 => "Q6_K".into(),
        other => format!("type{other}"),
    }
}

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

    // Per-type summary, read back from the written file (also proves it
    // re-opens as valid GGUF).
    let gout = crate::infra::fmt_err(Gguf::open(&p.out_path), "written file failed to re-open")?;
    let mut counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for t in &gout.tensors {
        *counts.entry(t.ggml_type).or_default() += 1;
    }
    let tensor_summary = counts
        .iter()
        .map(|(ty, n)| format!("{n}× {}", ggml_type_name(*ty)))
        .collect::<Vec<_>>()
        .join(", ");

    let bytes = std::fs::metadata(&p.out_path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportResult {
        out_path: p.out_path.clone(),
        bytes,
        seconds: t0.elapsed().as_secs_f64(),
        tensor_summary,
    })
}

/// Export a llama/qwen2 GGUF (optionally with a fine-tune checkpoint applied)
/// to a new GGUF at the requested quantization. Phase progress streams as
/// `export-progress` events (see [`do_export`] for the phases).
#[tauri::command]
pub async fn export_gguf<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: ExportParams,
) -> Result<ExportResult, CmdError> {
    let job = state.jobs.start(Job::Export)?;
    crate::infra::error::blocking(move || {
        ferrum_core::set_verbose(params.verbose);
        let emit = |m: &str| {
            let _ = app.emit("export-progress", m.to_string());
        };
        let r = do_export(&params, &emit, &|| job.cancelled());
        ferrum_core::set_verbose(false);
        r
    })
    .await
}

#[cfg(test)]
mod tests;
