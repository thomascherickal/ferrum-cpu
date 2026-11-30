use super::*;

#[test]
fn neox_rope_models_train_with_finite_loss() {
    let mut m = tiny(6, 8, 2, 2, 16, 1);
    m.cfg.rope_type = RopeType::Neox;
    let mut t = LlamaTrainer::new(m).unwrap();
    t.set_lr(0.02);
    let seq: Vec<usize> = (0..12).map(|i| i % 6).collect();
    let first = t.train_step(&seq).unwrap();
    let mut last = first;
    for _ in 0..20 {
        last = t.train_step(&seq).unwrap();
    }
    assert!(first.is_finite() && last.is_finite());
    assert!(last < first, "{first} -> {last}");
}
