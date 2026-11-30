use crate::llm_train::test_support::tiny;
use crate::llm_train::LlamaTrainer;

#[test]
fn adamw_weight_decay_shrinks_matrices_only() {
    let mut tr = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    tr.set_lr(0.5);
    tr.set_weight_decay(0.1);
    // Zero gradients: only decoupled decay acts.
    for v in tr.model.lm_head.weight.data.iter_mut() {
        *v = 2.0;
    } // matrix
    for v in tr.model.lm_head.bias.data.iter_mut() {
        *v = 2.0;
    } // bias (1-D)
    for v in tr.model.final_norm.weight.iter_mut() {
        *v = 2.0;
    } // norm (1-D)
    tr.grads.clear();
    tr.apply_step();
    // matrix: 2 − 0.5·0.1·2 = 1.9
    assert!(
        (tr.model.lm_head.weight.data[0] - 1.9).abs() < 1e-5,
        "matrix not decayed"
    );
    assert!(
        (tr.model.lm_head.bias.data[0] - 2.0).abs() < 1e-6,
        "bias decayed"
    );
    assert!(
        (tr.model.final_norm.weight[0] - 2.0).abs() < 1e-6,
        "norm decayed"
    );
}

#[test]
fn grad_clip_caps_norm_and_stays_finite() {
    let mut tr = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    let tokens = [1usize, 2, 3, 4];
    tr.loss_and_backward(&tokens).unwrap();
    let pre = tr.clip_grad_norm(0.05);
    let mut sumsq = 0.0f64;
    for s in tr.grads.slices() {
        for &x in s {
            sumsq += (x as f64) * (x as f64);
        }
    }
    let post = sumsq.sqrt() as f32;
    assert!(pre > 0.05, "test needs a larger pre-clip norm: {pre}");
    assert!(post <= 0.05 + 1e-4, "post-clip {post} exceeds budget");
}

#[test]
fn qat_training_reduces_loss_and_survives_quant() {
    let mut tr = LlamaTrainer::new(tiny(6, 16, 4, 2, 32, 2)).unwrap();
    tr.set_qat(true);
    assert!(tr.qat_enabled());
    tr.set_lr(0.01);
    let tokens = [1usize, 2, 3, 4, 5, 0, 1, 2];
    let l0 = tr.loss(&tokens).unwrap();
    let mut last = l0;
    for _ in 0..200 {
        last = tr.train_step(&tokens).unwrap();
    }
    assert!(last < l0 * 0.6, "QAT did not reduce loss: {l0} → {last}");
    assert!(last.is_finite());
}
