use super::*;

/// A small, genuine decoder-only transformer as an inference `Sequential`
/// (`Embedding → TransformerBlock×2 → LayerNorm → Linear → Softmax`).
pub(in super::super) fn tiny_transformer_model() -> Sequential {
    let mut rng = Rng::new(7);
    // vocab=6, context=8, embed=8, heads=2, hidden=16, 2 blocks
    let net = TransformerNet::new(6, 8, 8, 2, 16, 2, &mut rng).unwrap();
    net.to_inference().unwrap()
}

/// A progress callback that ignores every epoch (a named fn, so it counts as covered when training calls it).
pub(in super::super) fn ignore_progress(_: usize, _: f32) {}

/// [`ignore_progress`] for the validated trainers.
pub(in super::super) fn ignore_validation(_: &crate::slm::ValidationProgress) {}

pub(in super::super) fn t5_cfg(epochs: usize) -> TransformerConfig {
    TransformerConfig {
        context_len: 4,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs,
        lr: 0.02,
        batch_size: 8,
        vocab_size: 0,
        weight_decay: 0.0,
        dropout: 0.0,
        ..TransformerConfig::default()
    }
}

/// A tiny trained BPE transformer SLM for scoring tests (context 8).
pub(in super::super) fn tiny_bpe_slm() -> GenerativeSLM {
    let corpus = "the cat sat on the mat. the dog sat on the log. ".repeat(20);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 2,
        vocab_size: 270,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(3), ignore_progress)
        .unwrap()
}

pub(in super::super) fn tiny_char_slm() -> GenerativeSLM {
    let corpus = "abcabcabc abc\n".repeat(20);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 0,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(1), |_, _| {}).unwrap()
}

/// Reference: score each target with its own full forward over the
/// preceding (<= context_len) tokens, right-padded, reading the row of the
/// last real token. Slow but obviously correct.
pub(in super::super) fn naive_logprobs(
    slm: &GenerativeSLM,
    ids: &[usize],
    from: usize,
) -> Vec<(f64, bool)> {
    let t = slm.meta.input_dim;
    (from..ids.len())
        .map(|i| {
            let start = i.saturating_sub(t);
            let ctx = &ids[start..i];
            let mut row: Vec<f32> = ctx.iter().map(|&x| x as f32).collect();
            row.resize(t, 0.0);
            let out = slm
                .model
                .forward(&Tensor::matrix(1, t, row).unwrap())
                .unwrap();
            let v = out.matrix_dims().unwrap().1;
            let r = &out.data[(ctx.len() - 1) * v..ctx.len() * v];
            let p = r[ids[i]].max(1e-12) as f64;
            let argmax = (0..v).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
            (p.ln(), argmax == ids[i])
        })
        .collect()
}
