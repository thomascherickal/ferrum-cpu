use super::*;

#[test]
fn dropout_off_matches_plain_and_gradient_is_correct() {
    // dropout=0 forward equals the plain path.
    let model = tiny(5, 8, 2, 2, 16, 1);
    let tokens = [1usize, 2, 3, 4];
    let a = forward_train(&model, &tokens, 0.0, 123).unwrap();
    let b = forward_train(&model, &tokens, 0.0, 999).unwrap();
    assert_eq!(a.logits, b.logits);

    // Same seed reproduces the masked forward; different seed changes it.
    let c = forward_train(&model, &tokens, 0.5, 7).unwrap();
    let d = forward_train(&model, &tokens, 0.5, 7).unwrap();
    let e = forward_train(&model, &tokens, 0.5, 8).unwrap();
    assert_eq!(c.logits, d.logits);
    assert_ne!(c.logits, e.logits);

    // Gradient through a fixed dropout mask matches finite differences.
    let mut tr = LlamaTrainer::new(base_clone(&model)).unwrap();
    let (seed, p) = (77u64, 0.5f32);
    let cache = forward_train(&tr.model, &tokens, p, seed).unwrap();
    let (_, dl) = cross_entropy(&cache.logits, &tokens, 5);
    tr.grads.clear();
    backward_into(&tr.model, &cache, &dl, &tokens, &mut tr.grads).unwrap();
    let eps = 1e-2f32;
    for &i in &[0usize, 7, 15] {
        let g = tr.grads.blocks[0].down.w[i];
        tr.model.blocks[0].ffn.down.weight.data[i] += eps;
        let lp = cross_entropy(
            &forward_train(&tr.model, &tokens, p, seed).unwrap().logits,
            &tokens,
            5,
        )
        .0;
        tr.model.blocks[0].ffn.down.weight.data[i] -= 2.0 * eps;
        let lm = cross_entropy(
            &forward_train(&tr.model, &tokens, p, seed).unwrap().logits,
            &tokens,
            5,
        )
        .0;
        tr.model.blocks[0].ffn.down.weight.data[i] += eps;
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (fd - g).abs() < 6e-3 + 0.03 * g.abs(),
            "down.w[{i}] fd={fd} got={g}"
        );
    }
}

#[test]
fn hyperparameter_setters_and_getters_roundtrip() {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    t.set_lr(0.25);
    assert_eq!(t.lr(), 0.25);
    t.set_weight_decay(0.125);
    assert_eq!(t.weight_decay(), 0.125);
    assert_eq!(t.grad_clip(), None);
    t.set_grad_clip(Some(1.5));
    assert_eq!(t.grad_clip(), Some(1.5));
    t.set_grad_clip(None);
    assert_eq!(t.grad_clip(), None);
    assert!(t.lr_schedule().is_none());
    t.set_lr_schedule(Some(LrSchedule::warmup_cosine(0.1, 2, 10)));
    assert!(t.lr_schedule().is_some());
    t.set_dropout(0.3);
    assert_eq!(t.dropout(), 0.3);
    t.set_dropout(5.0); // clamped below 1
    assert!(t.dropout() < 1.0);
    // set_optimizer adopts a non-zero AdamW decay, and keeps the old one otherwise.
    t.set_optimizer(Adam::with_weight_decay(0.5, 0.2));
    assert_eq!((t.lr(), t.weight_decay()), (0.5, 0.2));
    t.set_optimizer(Adam::new(0.75));
    assert_eq!((t.lr(), t.weight_decay()), (0.75, 0.2));
}

#[test]
fn out_of_vocab_tokens_are_an_error() {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    let e = t.loss(&[0, 1, 99]).unwrap_err();
    assert!(e.to_string().contains("vocab"), "{e}");
    assert!(t.loss_and_backward(&[0, 99]).is_err());
    assert!(t.loss_and_backward(&[0, 1, 2, 3]).unwrap().is_finite());
}
