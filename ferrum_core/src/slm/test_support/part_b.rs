use super::*;

/// A model with no transformer blocks (just Linear + Softmax) exercises the
/// one-forward-per-target fallback; constant bias gives a closed-form oracle.
pub(in super::super) fn bias_only_slm() -> GenerativeSLM {
    let bias = vec![0.0f32, 1.0, 2.0, 3.0, 4.0];
    let lin = crate::layer::Linear::new(4, 5, vec![0.0; 20], bias.clone()).unwrap();
    let model =
        Sequential::new()
            .with(Box::new(lin))
            .with(Box::new(crate::layer::ActivationLayer::new(
                crate::activation::Activation::Softmax,
            )));
    let meta = ModelMetadata {
        task: TaskType::TransformerSLM,
        class_names: "abcde".chars().map(char_to_hex).collect(),
        input_dim: 4,
        output_dim: 5,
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

/// `p` with a fresh cancel flag, returned so the test can set it.
pub(in super::super) fn cancellable(p: SamplingParams) -> (SamplingParams, Arc<AtomicBool>) {
    let flag = Arc::new(AtomicBool::new(false));
    let p = SamplingParams {
        cancel: Some(flag.clone()),
        ..p
    };
    (p, flag)
}

/// `rng`'s state after `n` draws of one `next_f32` each (what a temperature-only sampler takes
/// per token).
pub(in super::super) fn state_after_draws(seed: u64, n: usize) -> u64 {
    let mut r = Rng::new(seed);
    for _ in 0..n {
        r.next_f32();
    }
    r.state()
}

pub(in super::super) fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    }
}

/// Trained on short documents so greedy decoding reaches EOS.
pub(in super::super) fn tiny_eos_slm() -> GenerativeSLM {
    let corpus = "the cat sat.<|endoftext|>".repeat(25);
    let cfg = TransformerConfig {
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 15,
        lr: 0.02,
        vocab_size: 270,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(5), |_, _| {}).unwrap()
}

/// Byte-level model (no merges) trained on a two-byte UTF-8 character, so
/// generation emits partial UTF-8 sequences token by token.
pub(in super::super) fn tiny_utf8_slm() -> GenerativeSLM {
    let corpus = "\u{e9}".repeat(80);
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 12,
        lr: 0.03,
        vocab_size: 257,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(5), |_, _| {}).unwrap()
}

pub(in super::super) fn feeds() -> usize {
    FEEDS.with(|f| f.get())
}
