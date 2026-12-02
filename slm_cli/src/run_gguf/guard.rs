use super::*;
use ferrum_core::{Gguf, QKind};

/// Memory guard before the (potentially multi-GB) load.
pub(super) fn memory_guard(
    args: &Args,
    g: &Gguf,
    resume: &Option<String>,
    quant: &str,
    prec: Option<QKind>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut est = estimate_resident_bytes(g, prec);
    eprintln!(
        "  estimated resident ≈ {:.2} GB  ({})",
        est as f64 / 1e9,
        if resume.is_some() {
            "f32, because --resume applies f32 weights".to_string()
        } else {
            format!("--quant {quant}")
        }
    );
    if let Some(ckpt) = resume {
        // Applying a checkpoint peaks well above the resident model.
        est = est.max(resume_peak_bytes(est, file_len(ckpt)));
        eprintln!(
            "  estimated peak while applying {ckpt} ≈ {:.2} GB",
            est as f64 / 1e9
        );
    }
    if let Some(e) = available_memory_bytes().and_then(|avail| {
        eprintln!("  available memory   ≈ {:.2} GB", avail as f64 / 1e9);
        memory_error(
            "resident memory",
            est,
            avail,
            args.has("force"),
            "try a smaller --quant, or pass --force to attempt it anyway.",
        )
    }) {
        return Err(e.into());
    }
    Ok(())
}
