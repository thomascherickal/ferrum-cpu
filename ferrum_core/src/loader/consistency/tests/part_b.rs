use super::*;

#[test]
fn slm_consistency_checks_bpe_vocab_head_width_and_block_context() {
    let tok = ByteBpeTokenizer::train(&"abc abd abe ".repeat(30), 270).unwrap();
    let v = tok.vocab_size();
    let emb = |seq: usize| Embedding::new(v, seq, 4, vec![0.1; v * 4], vec![0.1; seq * 4]).unwrap();
    let head = |w: usize| Linear::new(4, w, vec![0.1; 4 * w], vec![0.0; w]).unwrap();
    let meta = ModelMetadata {
        dataset_name: "b".into(),
        task: TaskType::TransformerSLM,
        feature_names: vec![],
        feature_ranges: vec![],
        class_names: vec![],
        target_name: "".into(),
        target_range: [0.0, 0.0],
        input_dim: 4,
        output_dim: v,
        tokenizer_state: tok.encode_state(),
    };
    let seq =
        |layers: Vec<Box<dyn Layer>>| layers.into_iter().fold(Sequential::new(), |m, l| m.with(l));
    check_slm_consistency(&seq(vec![Box::new(emb(4)), Box::new(head(v))]), &meta).unwrap();
    // A tokenizer with a different vocabulary than the layers.
    let mut other = meta.clone();
    other.tokenizer_state = ByteBpeTokenizer::train(&"xyz xyw ".repeat(30), 262)
        .unwrap()
        .encode_state();
    let e =
        check_slm_consistency(&seq(vec![Box::new(emb(4)), Box::new(head(v))]), &other).unwrap_err();
    assert!(e.to_string().contains("tokenizer vocabulary"), "{e}");
    // LM head narrower than the vocabulary.
    let e = check_slm_consistency(&seq(vec![Box::new(emb(4)), Box::new(head(v - 1))]), &meta)
        .unwrap_err();
    assert!(e.to_string().contains("LM head width"), "{e}");
    // No embedding / no output projection.
    let e = check_slm_consistency(&seq(vec![Box::new(head(v))]), &meta).unwrap_err();
    assert!(e.to_string().contains("no embedding"), "{e}");
    let e = check_slm_consistency(&seq(vec![Box::new(emb(4))]), &meta).unwrap_err();
    assert!(e.to_string().contains("no output projection"), "{e}");
    // A block whose context differs from the embedding's.
    let c = 4usize;
    let block = TransformerBlock::new(
        8,
        2,
        c,
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * 8],
        vec![0.0; 8],
        vec![0.1; 8 * c],
        vec![0.0; c],
    )
    .unwrap();
    let e = check_slm_consistency(
        &seq(vec![Box::new(emb(4)), Box::new(block), Box::new(head(v))]),
        &meta,
    )
    .unwrap_err();
    assert!(
        e.to_string().contains("block context 8, layers say 4"),
        "{e}"
    );
}
