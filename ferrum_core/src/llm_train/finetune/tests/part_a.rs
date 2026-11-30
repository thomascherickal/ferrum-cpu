use super::*;

#[test]
fn batch_equals_accumulated_singletons() {
    // One step over a 2-sequence batch == manual average of the two
    // per-sequence gradients fed through the same optimizer.
    let base = tiny(6, 8, 2, 2, 16, 1);
    let s0 = [1usize, 2, 3, 4];
    let s1 = [5usize, 0, 1, 2];

    let mut a = LlamaTrainer::new(base_clone(&base)).unwrap();
    a.set_lr(0.05);
    a.train_batch(&[&s0, &s1]).unwrap();

    // Reference: build the averaged grad by hand then step once.
    let mut b = LlamaTrainer::new(base_clone(&base)).unwrap();
    b.set_lr(0.05);
    let (_, g0) = seq_grad_flat(&b.model, &s0, 0.0, 0).unwrap();
    let (_, g1) = seq_grad_flat(&b.model, &s1, 0.0, 0).unwrap();
    let avg: Vec<f32> = g0.iter().zip(&g1).map(|(x, y)| 0.5 * (x + y)).collect();
    b.grads.load_flat(&avg);
    b.apply_step();

    for (x, y) in a
        .model
        .lm_head
        .weight
        .data
        .iter()
        .zip(&b.model.lm_head.weight.data)
    {
        assert!((x - y).abs() < 1e-6, "batch != hand-averaged: {x} vs {y}");
    }
}

#[test]
fn finetune_epoch_until_stops_after_the_asked_step_and_never_stopping_matches() {
    let tokens: Vec<usize> = (0..120).map(|i| (i * 5 + i / 7) % 5).collect();
    let base = tiny(5, 16, 4, 2, 32, 2);
    let mk = || LlamaTrainer::new(base_clone(&base)).unwrap();
    let (mut a, mut b) = (mk(), mk());
    let (mut ra, mut rb) = (Rng::new(3), Rng::new(3));
    let plain = a
        .finetune_epoch_threaded(&tokens, 8, 8, &mut ra, 1)
        .unwrap();
    let (loss, stopped) = b
        .finetune_epoch_until(&tokens, 8, 8, &mut rb, 1, &mut |_| false)
        .unwrap();
    assert!(!stopped && loss.to_bits() == plain.to_bits());
    assert_eq!(a.save_checkpoint(&ra), b.save_checkpoint(&rb));

    let mut c = mk();
    let mut seen = Vec::new();
    let (_, stopped) = c
        .finetune_epoch_until(&tokens, 8, 8, &mut Rng::new(3), 1, &mut |s| {
            seen.push(s);
            s >= 2
        })
        .unwrap();
    assert!(stopped);
    assert_eq!((seen, c.step_count()), (vec![1, 2], 2));
}

#[test]
fn finetune_epoch_reduces_loss() {
    let mut tr = LlamaTrainer::new(tiny(5, 16, 4, 2, 32, 2)).unwrap();
    tr.set_lr(0.01);
    let tokens: Vec<usize> = (0..120).map(|i| i % 5).collect();
    let mut rng = Rng::new(7);
    let first = tr.finetune_epoch(&tokens, 8, 8, &mut rng).unwrap();
    let mut last = first;
    for _ in 0..15 {
        last = tr.finetune_epoch(&tokens, 8, 8, &mut rng).unwrap();
    }
    assert!(
        last < first * 0.7,
        "epoch training did not reduce loss: {first:.4} → {last:.4}"
    );
}
