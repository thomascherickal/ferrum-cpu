use super::*;
use ferrum_core::{Gguf, GgufTokenizer, LlamaModel, QKind};

/// Open `path` streamed, run the memory guard, read the (optional) tokenizer, load the
/// weights at `prec` and overlay the `--resume` checkpoint.
pub(super) fn open_model(
    args: &Args,
    path: &str,
    resume: &Option<String>,
    quant: &str,
    prec: Option<QKind>,
    text_stops: &[String],
) -> Result<(Gguf, Option<GgufTokenizer>, LlamaModel), Box<dyn std::error::Error>> {
    // Streamed open: parse the header without reading the whole file.
    eprintln!("Opening {path} (streamed)…");
    let g = Gguf::open(path).map_err(|e| format!("cannot open GGUF {path}: {e}"))?;
    eprintln!(
        "  GGUF v{}   architecture = {}",
        g.version,
        g.architecture().unwrap_or("?")
    );

    memory_guard(args, &g, resume, quant, prec)?;

    // Tokenizer is optional; without one, the prompt must be raw token IDs.
    let tok = GgufTokenizer::from_gguf(&g).ok();
    match &tok {
        Some(t) => eprintln!("  tokenizer = {:?}  (vocab {})", t.model(), t.vocab_size()),
        None => eprintln!("  tokenizer = none in file — supply --ids \"<token ids>\""),
    }

    if tok.is_none() && !text_stops.is_empty() {
        return Err(
            "--stop needs a tokenizer; this GGUF has none (stop on token ids is not offered)"
                .into(),
        );
    }

    eprintln!("Loading weights…");
    let t0 = Instant::now();
    let mut model = crate::util::fmt_err(g.load_llama_prec(prec), "cannot load model")?;
    eprintln!(
        "  loaded in {:.2}s: {} layers, dim {}, vocab {}, ctx {}",
        t0.elapsed().as_secs_f32(),
        model.cfg.n_layers,
        model.cfg.model_dim,
        model.cfg.vocab_size,
        model.cfg.context_len,
    );

    // Overlay fine-tuned weights from a checkpoint, if requested.
    if let Some(ckpt) = resume {
        let bytes = crate::util::fmt_err(
            std::fs::read(ckpt),
            &format!("cannot read checkpoint {ckpt}"),
        )?;
        crate::util::fmt_err(
            ferrum_core::apply_checkpoint_weights(&mut model, bytes),
            &format!("cannot apply checkpoint {ckpt}"),
        )?;
        eprintln!("  applied fine-tuned checkpoint {ckpt}");
    }
    Ok((g, tok, model))
}
