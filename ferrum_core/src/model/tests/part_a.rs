use super::*;

#[test]
fn forward_threads_through_layers() {
    let model = two_layer_model();
    let x = Tensor::row(vec![3.0, 1.0]).unwrap();
    // After linear: [6, 2-10]=[6,-8]; after ReLU: [6, 0]
    assert_eq!(model.forward(&x).unwrap().data, vec![6.0, 0.0]);
}

#[test]
fn len_counts_layers() {
    assert_eq!(two_layer_model().len(), 2);
}

#[test]
fn empty_model_is_noop() {
    let m = Sequential::new();
    let x = Tensor::row(vec![1.0, 2.0]).unwrap();
    assert_eq!(m.forward(&x).unwrap().data, vec![1.0, 2.0]);
}

#[test]
fn summary_contains_layer_names() {
    let s = two_layer_model().summary();
    assert!(s.contains("Linear") && s.contains("Activation"));
}

#[test]
fn push_increases_len() {
    let mut m = Sequential::new();
    assert_eq!(m.len(), 0);
    m.push(Box::new(ActivationLayer::new(Activation::ReLU)));
    assert_eq!(m.len(), 1);
}

#[test]
fn is_empty_on_new() {
    assert!(Sequential::new().is_empty());
}

#[test]
fn not_empty_after_push() {
    let mut m = Sequential::new();
    m.push(Box::new(ActivationLayer::new(Activation::ReLU)));
    assert!(!m.is_empty());
}

#[test]
fn default_is_same_as_new() {
    let d = Sequential::default();
    assert_eq!(d.len(), Sequential::new().len());
}

#[test]
fn layers_slice_has_correct_len() {
    let m = two_layer_model();
    assert_eq!(m.layers().len(), 2);
}

#[test]
fn num_params_sums_the_layers() {
    assert_eq!(Sequential::new().num_params(), 0);
    // Linear(2->2) has 4 weights + 2 biases; the activation has none.
    assert_eq!(two_layer_model().num_params(), 6);
}

#[test]
fn inference_param_count_matches_trainable_net() {
    // The reference 500K config: vocab 1024, ctx 128, embed 96, 4 heads, hidden 320, 3 blocks.
    // tok 1024*96 + pos 128*96
    //   + 3 * (4 projections (96*96 + 96) + 2 norms (2*96) + ffn (96*320 + 320 + 320*96 + 96))
    //   + final norm 2*96 + head 96*1024 = 507,552
    let mut rng = crate::rng::Rng::new(1);
    let net =
        crate::train_transformer::TransformerNet::new(1024, 128, 96, 4, 320, 3, &mut rng).unwrap();
    assert_eq!(net.num_params(), 507_552);
    assert_eq!(net.to_inference().unwrap().num_params(), 507_552);
}

#[test]
fn tied_head_is_counted_once() {
    let mut rng = crate::rng::Rng::new(1);
    let mut net =
        crate::train_transformer::TransformerNet::new(1024, 128, 96, 4, 320, 3, &mut rng).unwrap();
    net.set_weight_tying(true);
    assert_eq!(net.num_params(), 507_552 - 1024 * 96);
    // The inference model built from a tied net reports the same count.
    assert_eq!(
        net.to_inference().unwrap().num_params(),
        507_552 - 1024 * 96
    );
    net.set_weight_tying(false);
    assert_eq!(net.num_params(), 507_552);
}
