use super::*;

#[test]
fn bpe_generation_survives_a_one_token_window() {
    // Context 1: the window may hold one token, never the two `cap.max(2)`
    // would allow (the cache would overflow).
    let corpus = "the cat sat on the mat. ".repeat(30);
    let cfg = TransformerConfig {
        context_len: 1,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 270,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(1), |_, _| {})
        .unwrap();
    let out = slm.generate("the", 40, 0.8, &mut Rng::new(1)).unwrap();
    assert!(
        out.starts_with("the") && out.chars().count() == 43,
        "{out:?}"
    );
    let g = slm
        .generate_tokens(
            "the",
            20,
            &[],
            &SamplingParams::with_temperature(0.8),
            &mut Rng::new(2),
        )
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::MaxTokens, "{g:?}");
}

#[test]
fn bpe_generation_streams_multibyte_text_without_replacement_chars() {
    let slm = tiny_utf8_slm();
    let p = greedy();
    let mut streamed = String::new();
    let out = slm
        .generate_stream_with("\u{e9}", 5, &p, &mut Rng::new(1), |f| streamed.push_str(f))
        .unwrap();
    assert_eq!(out, "\u{e9}".repeat(6));
    assert_eq!(streamed, "\u{e9}".repeat(5));
    // A multi-byte stop string sits on char boundaries.
    let until = slm
        .generate_until("\u{e9}", 20, "\u{e9}\u{e9}", &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(until, "\u{e9}".repeat(3));
}

#[test]
fn bpe_generation_from_an_empty_seed_starts_at_bos() {
    let slm = tiny_eos_slm();
    let out = slm
        .generate_with(
            "",
            6,
            &SamplingParams::with_temperature(0.8),
            &mut Rng::new(2),
        )
        .unwrap();
    assert!(out.chars().count() <= 6);
    let p = greedy();
    let g = slm
        .generate_tokens("", 20, &[], &p, &mut Rng::new(2))
        .unwrap();
    let want: String = g.text.chars().take(6).collect();
    assert_eq!(
        slm.generate_with("", 6, &p, &mut Rng::new(2)).unwrap(),
        want
    );
}
