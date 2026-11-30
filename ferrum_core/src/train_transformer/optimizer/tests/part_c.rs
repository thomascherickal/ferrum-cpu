use super::*;

/// Gradient clipping is actually wired into the epoch: with the same seed,
/// a clipped run takes a different trajectory than an unclipped one (because
/// the early gradients exceed the budget), and stays finite while still
/// reducing loss.
#[test]
fn grad_clip_changes_trajectory_and_stays_finite() {
    let mut rng0 = Rng::new(7);
    let base = TransformerNet::new(6, 6, 12, 2, 24, 2, &mut rng0).unwrap();
    let tokens: Vec<usize> = (0..300).map(|i| (i * 7) % 6).collect();
    let adam = Adam::new(0.05);

    let finite = |net: &mut TransformerNet| {
        net.snapshot_weights()
            .iter()
            .all(|t| t.iter().all(|v| v.is_finite()))
    };

    let mut unclipped = base.clone();
    let mut r1 = Rng::new(1);
    for _ in 0..5 {
        train_transformer_epoch(&mut unclipped, &tokens, 16, &adam, &mut r1).unwrap();
    }

    let mut clipped = base.clone();
    clipped.set_grad_clip(Some(0.01)); // tiny budget → clips most steps
    assert_eq!(clipped.grad_clip(), Some(0.01));
    let mut r2 = Rng::new(1);
    let first = train_transformer_epoch(&mut clipped, &tokens, 16, &adam, &mut r2).unwrap();
    let mut last = first;
    for _ in 0..4 {
        last = train_transformer_epoch(&mut clipped, &tokens, 16, &adam, &mut r2).unwrap();
    }

    assert!(finite(&mut clipped), "clipped run must stay finite");
    assert!(
        last < first,
        "clipped run should still reduce loss: {first:.4} → {last:.4}"
    );
    // The clip threshold changed the optimization path.
    assert_ne!(
        unclipped.snapshot_weights(),
        clipped.snapshot_weights(),
        "grad clipping had no effect on the weights"
    );
}
