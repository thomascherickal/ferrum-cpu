use super::fit::EarlyStop;
use super::*;
use ferrum_core::TransformerConfig;

/// After training: report, save at `quant`, reload to verify, and report a stop.
pub(super) fn finish(
    slm: GenerativeSLM,
    cfg: &TransformerConfig,
    quant: &str,
    model_path: &str,
    reused_tokenizer: bool,
    t0: Instant,
    early: &EarlyStop,
) -> Result<GenerativeSLM, Box<dyn std::error::Error>> {
    let EarlyStop {
        last_epoch,
        best_epoch,
        stale,
        patience,
    } = *early;
    println!("\nTrained in {:.2}s.", t0.elapsed().as_secs_f32());
    let stopped = cfg.stop.stopped();
    if patience > 0 && stale >= patience {
        println!("early stop at epoch {last_epoch}, best epoch {best_epoch} kept");
    }
    let vocab_kind = if slm.meta.tokenizer_state.is_empty() {
        "chars"
    } else {
        "BPE tokens"
    };
    println!(
        "  vocab = {} {}   context = {}   output_dim = {}",
        slm.meta.output_dim, vocab_kind, slm.meta.input_dim, slm.meta.output_dim
    );

    if cfg.vocab_size > 0 && slm.meta.output_dim != cfg.vocab_size {
        let why = if reused_tokenizer {
            "fixed by the reused tokenizer"
        } else {
            "limited by the corpus"
        };
        println!(
            "  vocab: {} (requested {}, {why})",
            slm.meta.output_dim, cfg.vocab_size
        );
    }

    crate::util::fmt_err(
        match quant {
            "int8" => slm.save(model_path),
            "int4" => slm.save_int4(model_path),
            _ => slm.save_f32(model_path),
        },
        &format!("cannot write {model_path}"),
    )?;
    let size = std::fs::metadata(model_path)?.len();
    println!("Saved {size} bytes → {model_path} ({quant} GGUF)");
    if let Some(w) = slm_cli::runtime_export::plain_gguf_warning(std::path::Path::new(model_path)) {
        eprintln!("{w}");
    }

    // Verify the file roundtrips.
    let reloaded = GenerativeSLM::load(model_path)?;
    println!("Reload check: OK ({} layers).", reloaded.model.len());
    let ck = Some(cfg.checkpoint_path.as_str()).filter(|p| !p.is_empty());
    crate::stop::report(&cfg.stop, stopped, ck);
    Ok(reloaded)
}
