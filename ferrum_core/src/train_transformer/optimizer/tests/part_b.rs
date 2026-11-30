use super::*;

/// A warmup+decay schedule is actually applied during training: it drives a
/// different trajectory than the same base LR held fixed, advances the step
/// counter, and still reduces loss.
#[test]
fn lr_schedule_is_applied_and_reduces_loss() {
    use crate::optim::LrSchedule;
    let mut rng0 = Rng::new(7);
    let base = TransformerNet::new(4, 4, 8, 2, 16, 1, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..200).map(|i| i % 4).collect();
    let adam = Adam::new(0.02);

    // Fixed-LR reference.
    let mut fixed = base.clone();
    let mut rf = Rng::new(5);
    for _ in 0..10 {
        train_transformer_epoch(&mut fixed, &tokens, 8, &adam, &mut rf).unwrap();
    }

    // Scheduled run: warmup then cosine decay over the same total steps.
    let steps_per_epoch = (tokens.len() - 4).div_ceil(8) as u64;
    let total = steps_per_epoch * 10;
    let mut sched_net = base.clone();
    sched_net.set_lr_schedule(Some(LrSchedule::warmup_cosine(
        0.02,
        steps_per_epoch * 2,
        total,
    )));
    assert!(sched_net.lr_schedule().is_some());
    let mut rs = Rng::new(5);
    let first = train_transformer_epoch(&mut sched_net, &tokens, 8, &adam, &mut rs).unwrap();
    let mut last = first;
    for _ in 0..9 {
        last = train_transformer_epoch(&mut sched_net, &tokens, 8, &adam, &mut rs).unwrap();
    }

    assert_eq!(
        sched_net.step_count(),
        total,
        "step counter must drive the schedule"
    );
    assert!(
        last < first,
        "scheduled run should reduce loss: {first:.4} → {last:.4}"
    );
    // Warmup means the scheduled run takes a genuinely different path.
    assert_ne!(
        fixed.snapshot_weights(),
        sched_net.snapshot_weights(),
        "schedule had no effect on training"
    );
}

/// `clip_grad_norm` caps the post-backward global gradient norm at the
/// requested budget and returns the (larger) pre-clip norm.
#[test]
fn clip_grad_norm_caps_global_norm() {
    let mut rng = Rng::new(7);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 1, &mut rng).unwrap();
    let tokens = [1usize, 2, 3, 4];
    let targets = [2usize, 3, 4, 5];
    let (logits, cache) = net.forward(&tokens).unwrap();
    let (_, dl) = softmax_cross_entropy(&logits, &targets).unwrap();
    net.zero_grad();
    net.backward(&dl, &cache).unwrap();

    let max_norm = 0.1f32;
    let pre = net.clip_grad_norm(max_norm);
    // Recompute the global norm from the (now clipped) gradients.
    let mut sumsq = 0.0f64;
    for g in net.grad_tensors_mut() {
        for &x in &g.data {
            sumsq += (x as f64) * (x as f64);
        }
    }
    let post = sumsq.sqrt() as f32;
    assert!(
        pre > max_norm,
        "test needs an exploding-enough grad: pre={pre}"
    );
    assert!(
        post <= max_norm + 1e-4,
        "post-clip norm {post} exceeds budget {max_norm}"
    );
}
