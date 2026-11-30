use super::*;

#[test]
fn slm_consistency_accepts_a_matching_model_and_names_each_mismatch() {
    let (m, _, meta) = make_embedding_bundle_big();
    check_slm_consistency(&m, &meta).unwrap();
    // Non-SLM tasks are not checked.
    let (tm, _, tmeta) = make_bundle();
    check_slm_consistency(&tm, &tmeta).unwrap();

    let err = |meta: ModelMetadata| check_slm_consistency(&m, &meta).unwrap_err().to_string();
    let mut bad_meta = meta.clone();
    bad_meta.input_dim = 0;
    assert!(err(bad_meta).contains("input_dim 0, layers say 4"));
    let mut bad_meta = meta.clone();
    bad_meta.input_dim = 100_000_000;
    assert!(err(bad_meta).contains("input_dim"));
    let mut bad_meta = meta.clone();
    bad_meta.output_dim = 11;
    assert!(err(bad_meta).contains("output_dim 11, layers say 10"));
    let mut bad_meta = meta.clone();
    bad_meta.class_names.pop();
    assert!(err(bad_meta).contains("tokenizer vocabulary 9, layers say 10"));
    let mut bad_meta = meta.clone();
    bad_meta.tokenizer_state = "not,a,merge".into();
    assert!(check_slm_consistency(&m, &bad_meta).is_err());
    let mut bpe_meta = meta.clone();
    bpe_meta.tokenizer_state = String::new();
    bpe_meta.class_names.clear();
    assert!(err(bpe_meta).contains("tokenizer vocabulary 0, layers say 10"));
}
