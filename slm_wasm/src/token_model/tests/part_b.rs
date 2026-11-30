use super::*;

#[test]
fn entropy_of_one_hot_is_zero() {
    let (m, _, _) = setup();
    assert_eq!(m.entropy(&[0.0, 1.0, 0.0]), 0.0);
    assert!((m.entropy(&[0.25; 4]) - 4f32.ln()).abs() < 1e-6);
}

#[test]
fn attention_weights_shape_is_heads_x_len() {
    let (m, ctx, _) = setup();
    assert!(m.get_last_attention_weights().is_empty());
    m.predict_next(&ctx).unwrap();
    assert_eq!(
        m.get_last_attention_weights().len(),
        m.num_heads() * 16 * 16
    );
}

#[test]
fn reports_the_trained_models_shape() {
    let (m, _, _) = setup();
    assert_eq!((m.context_len(), m.num_heads(), m.num_layers()), (16, 2, 2));
    assert_eq!(m.cached_len(), 0);
    assert!(m.metadata().contains("\"input_dim\""));
}

#[test]
fn new_rejects_garbage_and_non_text_models() {
    assert!(TokenModel::new(b"CORRUPT").is_err());
    let (_, bytes) = trained(false);
    let (model, norm, mut meta) = from_bytes(&bytes).unwrap();
    meta.task = TaskType::Classification;
    let other = to_bytes(&model, &norm, &meta).unwrap();
    assert_eq!(
        TokenModel::new(&other).err().unwrap(),
        "Expected TransformerSLM task type"
    );
}

#[test]
fn hand_made_model_loads_and_predicts() {
    let bytes = hand_made_bytes();
    let m = TokenModel::new(&bytes).unwrap();
    assert_eq!((m.vocab_size(), m.context_len(), m.num_heads()), (10, 8, 2));
    let probs = m
        .predict_next(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        .unwrap();
    assert_eq!(probs.len(), 10);
    assert!(probs.iter().all(|v| v.is_finite()));
    assert!(TokenModel::new(b"CORRUPT").is_err());
    assert!(TokenModel::new(&[]).is_err());
}

#[test]
fn a_model_without_the_expected_layers_errors_in_the_cached_path() {
    let mut m = TokenModel::new(&hand_made_bytes()).unwrap();
    m.model = Sequential::new();
    assert_eq!(m.prime(&[1.0]).unwrap_err(), "empty model");

    let (_, tb, ln, ..) = hand_made();
    m.model = Sequential::new().with(Box::new(tb));
    assert_eq!(
        m.prime(&[1.0]).unwrap_err(),
        "model has no Embedding before TransformerBlock"
    );
    m.model = Sequential::new().with(Box::new(ln));
    assert_eq!(
        m.prime(&[1.0]).unwrap_err(),
        "model must start with an Embedding layer"
    );
}
