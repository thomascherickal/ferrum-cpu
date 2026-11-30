//! Integration tests for int8 QAT training, quantized save/load, and the
//! train-once / load-from-disk weight cache.

use ferrum_core::{ByteBpeTokenizer, GenerativeSLM, Rng, TaskType, TransformerConfig};

const CORPUS: &str = "the quick brown fox jumps over the lazy dog. \
the quick brown fox jumps over the lazy dog. \
the quick brown fox jumps over the lazy dog. ";

/// Longer, more varied text for BPE tests: byte-pair merges compress repetitive
/// corpora aggressively, so the token stream must stay comfortably longer than
/// the context window after merging.
const BPE_CORPUS: &str = "the quick brown fox jumps over the lazy dog while the \
calm river flows past green hills and quiet villages. travelers walk along the \
winding road, telling stories of distant lands, bright stars, and the slow turning \
of the seasons. morning light spills over the valley as birds begin their song, \
and the old mill wheel creaks against the steady current of the stream. ";

fn tiny_config() -> TransformerConfig {
    TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 3,
        lr: 0.01,
        batch_size: 8,
        vocab_size: 0, // character-level baseline
        weight_decay: 0.0,
        dropout: 0.0,
        ..TransformerConfig::default()
    }
}

/// Same tiny network, but tokenized with a byte-level BPE vocabulary so the
/// QAT / save-load / generation path is exercised on subword tokens.
fn tiny_bpe_config() -> TransformerConfig {
    TransformerConfig {
        vocab_size: 300, // 256 byte base + up to 44 merges
        ..tiny_config()
    }
}

/// Unique temp path per test so parallel test runs don't collide.
fn temp_model_path(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("ferrum_test_{}_{}.gguf", name, std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

// ── Training pipeline: stride, token budget, checkpoint/resume, tokenizer reuse ──
/// Optimizer steps recorded in a training checkpoint.
fn ckpt_steps(path: &std::path::Path) -> u64 {
    let (net, _) =
        ferrum_core::TransformerNet::load_checkpoint(&std::fs::read(path).unwrap()).unwrap();
    net.step_count()
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
