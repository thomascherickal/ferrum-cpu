use super::*;
use crate::sizing::hardware::GpuInfo;

fn hw(threads: usize, avail_mb: Option<u64>) -> HardwareInfo {
    HardwareInfo {
        cpu_model: "test cpu".into(),
        physical_cores: Some(threads.div_ceil(2)),
        logical_cores: threads,
        ferrum_threads: threads,
        ram_total_mb: Some(16_000),
        ram_available_mb: avail_mb,
        gpus: vec![GpuInfo {
            name: "Big GPU".into(),
            memory_mb: Some(80_000),
            cores: Some(10_000),
            used_by_ferrum: false,
        }],
    }
}

/// A training job at the sizes of a Manual §6.7 row, with a 1,000-byte corpus
/// (so tokenizer time is negligible) and a 1M-token budget.
fn row(
    ctx: usize,
    embed: usize,
    heads: usize,
    blocks: usize,
    hidden: usize,
    vocab: usize,
) -> JobParams {
    JobParams {
        context_len: ctx,
        embed_dim: embed,
        num_heads: heads,
        num_blocks: blocks,
        hidden_dim: hidden,
        vocab_size: vocab,
        batch_size: 16,
        max_tokens: 1_000_000,
        corpus_bytes: Some(1000),
        ..JobParams::default()
    }
}

fn secs(e: &Estimate) -> f64 {
    e.seconds.expect("an estimate")
}

fn gguf(params: u64, embed: u64) -> GgufFacts {
    GgufFacts {
        params,
        embed_params: embed,
        has_output_head: true,
        n_layers: 22,
        context_len: 2048,
        file_bytes: params,
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
mod part_h;
mod part_i;
mod part_j;
mod part_k;
