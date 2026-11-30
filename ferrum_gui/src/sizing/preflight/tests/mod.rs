use super::*;
use crate::sizing::hardware::GpuInfo;

fn hw(avail_mb: Option<u64>) -> HardwareInfo {
    HardwareInfo {
        cpu_model: "test cpu".into(),
        physical_cores: Some(2),
        logical_cores: 4,
        ferrum_threads: 4,
        ram_total_mb: Some(16_000),
        ram_available_mb: avail_mb,
        gpus: vec![GpuInfo {
            name: "GPU".into(),
            memory_mb: None,
            cores: None,
            used_by_ferrum: false,
        }],
    }
}

/// The Train tab's defaults, with a 100 KB corpus.
fn defaults() -> JobParams {
    JobParams {
        context_len: 16,
        embed_dim: 32,
        num_heads: 4,
        num_blocks: 2,
        hidden_dim: 64,
        epochs: 100,
        batch_size: 16,
        vocab_size: 512,
        corpus_bytes: Some(100_000),
        ..JobParams::default()
    }
}

fn ferrum_core_bpt(vocab: usize) -> f64 {
    crate::sizing::estimate::bytes_per_token(vocab)
}

mod part_a;
mod part_b;
mod part_c;
