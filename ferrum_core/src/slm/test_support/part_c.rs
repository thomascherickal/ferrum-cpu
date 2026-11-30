use super::*;

/// Byte-level BPE model without transformer blocks whose output is a fixed
/// distribution: `Linear` of zero weights plus `bias` over the token ids.
pub(in super::super) fn constant_bpe_slm(
    bias_for: impl Fn(&ByteBpeTokenizer) -> Vec<f32>,
) -> GenerativeSLM {
    let tok = ByteBpeTokenizer::train("the cat sat on the mat. ", 280).unwrap();
    let bias = bias_for(&tok);
    let v = tok.vocab_size();
    let lin = crate::layer::Linear::new(4, v, vec![0.0; 4 * v], bias).unwrap();
    let model =
        Sequential::new()
            .with(Box::new(lin))
            .with(Box::new(crate::layer::ActivationLayer::new(
                crate::activation::Activation::Softmax,
            )));
    let meta = ModelMetadata {
        task: TaskType::TransformerSLM,
        input_dim: 4,
        output_dim: v,
        tokenizer_state: tok.encode_state(),
        ..ModelMetadata::default()
    };
    GenerativeSLM::new(
        model,
        Normalizer {
            means: vec![],
            stds: vec![],
        },
        meta,
    )
}

pub(in super::super) const RESUME_CORPUS: &str = "the cat sat on the mat. the dog sat on the log. ";

pub(in super::super) fn resume_cfg(ckpt: &str) -> TransformerConfig {
    TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 3,
        batch_size: 4,
        vocab_size: 270,
        checkpoint_path: ckpt.to_string(),
        checkpoint_every: 5,
        ..TransformerConfig::default()
    }
}

pub(in super::super) fn scratch_ckpt(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("ferrum_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("r.fckp").to_string_lossy().to_string();
    let _ = std::fs::remove_file(&p);
    p
}

/// Optimizer step counts at the end of every epoch `run_training` reports.
pub(in super::super) fn epoch_ends(corpus: &str, cfg: &TransformerConfig) -> Vec<u64> {
    epoch_ends_threaded(corpus, cfg, 1)
}

/// [`epoch_ends`] with `threads` data-parallel shards.
pub(in super::super) fn epoch_ends_threaded(
    corpus: &str,
    cfg: &TransformerConfig,
    threads: usize,
) -> Vec<u64> {
    let tc = tokenize_for_lm_cfg(corpus, cfg).unwrap();
    let mut rng = Rng::new(1);
    let mut net = prepare_net(cfg, tc.vocab_size, &mut rng).unwrap();
    let mut ends = Vec::new();
    run_training(
        &mut net,
        &mut tc.tokens.as_slice(),
        cfg,
        threads,
        &mut rng,
        &mut |n, _, _| {
            ends.push(n.step_count());
            Ok(true)
        },
    )
    .unwrap();
    ends
}
