use super::*;

#[test]
fn adamw_zero_decay_matches_plain_adam() {
    let wd0 = Adam::with_weight_decay(0.1, 0.0);
    let plain = Adam::new(0.1);
    let run = |opt: &Adam| {
        let mut p = Tensor::vector(vec![1.0]);
        let g = Tensor::vector(vec![3.0]);
        let mut m = Tensor::zeros(vec![1]);
        let mut v = Tensor::zeros(vec![1]);
        opt.step(1, &mut p, &g, &mut m, &mut v).unwrap();
        p.data[0]
    };
    assert_eq!(run(&wd0), run(&plain));
}

#[test]
fn adam_zero_timestep_errors() {
    let opt = Adam::new(0.1);
    let mut p = Tensor::vector(vec![1.0]);
    let g = Tensor::vector(vec![1.0]);
    let mut m = Tensor::zeros(vec![1]);
    let mut v = Tensor::zeros(vec![1]);
    assert!(opt.step(0, &mut p, &g, &mut m, &mut v).is_err());
}

// ── Gradient clipping (T1) ────────────────────────────────────────────────
#[test]
fn clip_reports_global_norm_across_tensors() {
    // Two tensors: [3,4] and [12] → global norm = √(9+16+144) = 13.
    let mut a = Tensor::vector(vec![3.0, 4.0]);
    let mut b = Tensor::vector(vec![12.0]);
    let mut grads: Vec<&mut Tensor> = vec![&mut a, &mut b];
    let norm = clip_grad_norm(&mut grads, 1e9); // budget huge → no scaling
    assert!((norm - 13.0).abs() < 1e-5, "global norm = {norm}");
    // Within budget → untouched.
    assert_eq!(a.data, vec![3.0, 4.0]);
    assert_eq!(b.data, vec![12.0]);
}

#[test]
fn clip_rescales_to_max_norm_preserving_direction() {
    // Global norm 13, clip to 6.5 → every component halved, norm becomes 6.5.
    let mut a = Tensor::vector(vec![3.0, 4.0]);
    let mut b = Tensor::vector(vec![12.0]);
    let mut grads: Vec<&mut Tensor> = vec![&mut a, &mut b];
    let pre = clip_grad_norm(&mut grads, 6.5);
    assert!((pre - 13.0).abs() < 1e-5);
    assert!((a.data[0] - 1.5).abs() < 1e-5);
    assert!((a.data[1] - 2.0).abs() < 1e-5);
    assert!((b.data[0] - 6.0).abs() < 1e-5);
    let post = (a.data[0].powi(2) + a.data[1].powi(2) + b.data[0].powi(2)).sqrt();
    assert!((post - 6.5).abs() < 1e-4, "post-clip norm = {post}");
}

#[test]
fn clip_noop_when_within_budget() {
    let mut a = Tensor::vector(vec![0.3, 0.4]); // norm 0.5
    let mut grads: Vec<&mut Tensor> = vec![&mut a];
    let norm = clip_grad_norm(&mut grads, 1.0);
    assert!((norm - 0.5).abs() < 1e-6);
    assert_eq!(a.data, vec![0.3, 0.4]); // unchanged
}

#[test]
fn clip_disabled_for_nonpositive_max_norm() {
    let mut a = Tensor::vector(vec![3.0, 4.0]); // norm 5
    let mut grads: Vec<&mut Tensor> = vec![&mut a];
    let norm = clip_grad_norm(&mut grads, 0.0);
    assert!((norm - 5.0).abs() < 1e-6);
    assert_eq!(a.data, vec![3.0, 4.0]); // 0 budget disables clipping
}

// ── Learning-rate schedule (T2) ───────────────────────────────────────────
#[test]
fn schedule_warmup_ramps_linearly_to_base() {
    let s = LrSchedule::warmup_cosine(0.1, 10, 100);
    // Linear ramp 0 → base across the warmup; peaks at base at warmup_steps.
    assert!((s.lr_at(1) - 0.01).abs() < 1e-6);
    assert!((s.lr_at(5) - 0.05).abs() < 1e-6);
    assert!((s.lr_at(10) - 0.1).abs() < 1e-6, "peak at warmup end");
    // Just past warmup the LR has begun to decay (≤ base).
    assert!(s.lr_at(11) < 0.1);
}
