use super::*;

#[test]
fn transpose_2d_is_correct() {
    // [[1,2,3],[4,5,6]] (2×3) → [[1,4],[2,5],[3,6]] (3×2)
    let m = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_eq!(transpose_2d(&m, 2, 3), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn loads_synthetic_llama_and_runs() {
    let g = Gguf::parse(synth_llama()).unwrap();
    assert_eq!(g.architecture(), Some("llama"));
    let model = g.load_llama(QKind::Int8).unwrap();
    assert_eq!(model.cfg.vocab_size, 10);
    assert_eq!(model.cfg.model_dim, 8);
    assert_eq!(model.blocks.len(), 2);

    // Full forward produces finite [seq, vocab] logits.
    let tokens = [1usize, 4, 2, 7, 0];
    let logits = model.forward_tokens(&tokens).unwrap();
    assert_eq!(logits.shape, vec![tokens.len(), model.cfg.vocab_size]);
    assert!(logits.data.iter().all(|v| v.is_finite()));

    // The imported model's KV-cached decode matches its own full forward.
    let mut cache = crate::llm::LlamaCache::new(model.blocks.len());
    let (_, vocab) = logits.matrix_dims().unwrap();
    for (ti, &tok) in tokens.iter().enumerate() {
        let step = model.forward_one(tok, &mut cache).unwrap();
        for (v, &s) in step.iter().enumerate() {
            assert!(
                (s - logits.data[ti * vocab + v]).abs() < 1e-2,
                "imported model cached vs full mismatch at {ti},{v}"
            );
        }
    }

    // Generation runs end to end.
    let out = model
        .generate(
            &[1, 2],
            6,
            &crate::llm::SamplingParams::with_temperature(0.8),
            &[],
            &mut crate::rng::Rng::new(1),
        )
        .unwrap();
    assert_eq!(out.len(), 6);
    assert!(out.iter().all(|&t| t < model.cfg.vocab_size));
}

#[test]
fn load_llama_without_a_token_embedding_is_refused() {
    llama_err(
        &l_file("token_embd.weight", None, &[]),
        "missing token_embd.weight",
    );
}

#[test]
fn load_llama_rejects_a_rope_dimension_wider_than_the_head() {
    // dim 2 over 2 heads gives head_dim 1; a rope dimension of 2 cannot fit in it.
    let g = l_file(
        "",
        None,
        &[("attention.head_count", 2), ("rope.dimension_count", 2)],
    );
    llama_err(&g, "rope_dim");
}
