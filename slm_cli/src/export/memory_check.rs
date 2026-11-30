//! The `export-gguf` peak-memory estimate and RAM guard.

use crate::args::*;
use crate::memory::*;
use ferrum_core::{Gguf, GgufQuant};

/// Print the estimated peak memory of an export (with an optional `--resume` checkpoint) and refuse
/// it when it does not fit in free RAM, unless `--force`.
pub(super) fn check_export_memory(
    args: &Args,
    g: &Gguf,
    quant: GgufQuant,
    resume: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Export loads f32 masters AND builds the whole encoded output in memory
    // before the atomic write, so peak ≈ model + output buffer (which for a
    // lossless f32 target is another full model's worth). Applying a --resume
    // checkpoint has its own, separate transient peak: the checkpoint bytes
    // plus one decoded parameter on top of the model, freed before the write.
    let est_model = estimate_resident_bytes(g, None);
    let est_out = match quant {
        GgufQuant::F32 => est_model,
        GgufQuant::F16 => est_model / 2,
        _ => est_model / 3, // quantized outputs are smaller; /3 is conservative
    };
    let write_peak = est_model.saturating_add(est_out);
    let est = match resume {
        Some(ckpt) => resume_peak_bytes(est_model, file_len(ckpt)).max(write_peak),
        None => write_peak,
    };
    if resume.is_some() {
        println!(
            "  estimated peak ≈ {:.2} GB  (checkpoint apply: model + checkpoint bytes + one parameter)",
            est as f64 / 1e9
        );
    } else {
        println!(
            "  estimated peak ≈ {:.2} GB  (f32 model {:.2} + output buffer {:.2})",
            est as f64 / 1e9,
            est_model as f64 / 1e9,
            est_out as f64 / 1e9
        );
    }
    if let Some(e) = available_memory_bytes().and_then(|avail| {
        memory_error(
            "peak memory",
            est,
            avail,
            args.has("force"),
            "pass --force to attempt it anyway.",
        )
    }) {
        return Err(e.into());
    }
    Ok(())
}
