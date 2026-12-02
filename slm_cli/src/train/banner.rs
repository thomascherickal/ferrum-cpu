use super::*;
use crate::preset::Preset;
use ferrum_core::TransformerConfig;

/// The box `train` prints before training: mode, corpus, sizes, tokenizer and run settings.
#[allow(clippy::too_many_arguments)]
pub(super) fn print_banner(
    input: &Input,
    cfg: &TransformerConfig,
    quant: &str,
    preset: Option<&Preset>,
    corpus_path: &str,
    resumed: bool,
    seed: u64,
    threads: usize,
) {
    let corpus_desc = match &input {
        Input::Text(c) => format!("{} chars", c.chars().filter(|&ch| ch != '\r').count()),
        Input::DiskText(p) => format!(
            "{} bytes, streamed from disk",
            std::fs::metadata(p).map_or(0, |m| m.len())
        ),
        Input::Tokens(f, _) => format!(
            "{} tokens, {} documents, streamed from disk",
            f.len(),
            f.documents()
        ),
    };

    println!("╔══════════════════════════════════════════════════════════╗");
    let mode = match (cfg.qat, quant) {
        (true, "int8") => "int8 QAT".to_string(),
        (true, q) => format!("int8 QAT, saved as {q}"),
        (false, q) => format!("fp32, no QAT, saved as {q}"),
    };
    println!("  ferrum transformer SLM trainer ({mode})");
    if let Some(p) = preset {
        println!("  Preset  : {} (explicit flags override it)", p.name);
    }
    println!("  Corpus  : {corpus_path}  ({corpus_desc})");
    let tok_desc = match &input {
        Input::Tokens(_, tok) => format!("byte-level BPE (vocab {})", tok.vocab_size()),
        Input::Text(_) if cfg.vocab_size == 0 => "character-level".to_string(),
        Input::Text(_) | Input::DiskText(_) => format!("byte-level BPE (vocab {})", cfg.vocab_size),
    };
    println!(
        "  Context : {}   Embed: {}   Hidden: {}",
        cfg.context_len, cfg.embed_dim, cfg.hidden_dim
    );
    println!("  Heads   : {}   Blocks: {}", cfg.num_heads, cfg.num_blocks);
    println!("  Tokenizer: {tok_desc}");
    let epochs_desc = if cfg.max_tokens > 0 {
        "budget".to_string()
    } else {
        cfg.epochs.to_string()
    };
    let seed_desc = if resumed {
        "from checkpoint".to_string()
    } else {
        seed.to_string()
    };
    println!(
        "  Epochs  : {epochs_desc}   LR: {}   Batch: {}   Seed: {seed_desc}",
        cfg.lr, cfg.batch_size
    );
    let resolved_threads = if threads == 0 {
        ferrum_core::num_threads()
    } else {
        threads
    };
    println!("  Threads : {resolved_threads} (data-parallel minibatch training)");
    if cfg.max_tokens > 0 {
        println!("  Budget  : {} tokens (overrides --epochs)", cfg.max_tokens);
    }
    if cfg.resume {
        println!("  Resume  : {}", cfg.checkpoint_path);
    }
    if !cfg.metrics_csv.is_empty() {
        println!("  Metrics : {}", cfg.metrics_csv);
    }
    println!("╚══════════════════════════════════════════════════════════╝\n");
}
