use super::*;

/// The dropout backward is correct: against a fixed mask (fixed seed), the
/// analytic gradient matches central differences both for the FFN-2 weight
/// (directly downstream of dropout) and the FFN-1 weight (upstream, so the
/// mask must propagate back through GELU).
#[test]
fn dropout_gradient_is_correct_for_fixed_mask() {
    let mut rng = Rng::new(3);
    let mut net = TransformerNet::new(5, 3, 4, 2, 8, 1, &mut rng).unwrap();
    let tokens = [1usize, 2, 3];
    let targets = [2usize, 3, 4];
    let (seed, p) = (77u64, 0.5f32);

    let (logits, cache) = net.forward_train(&tokens, p, seed).unwrap();
    let (_, dl) = softmax_cross_entropy(&logits, &targets).unwrap();
    net.zero_grad();
    net.backward(&dl, &cache).unwrap();

    let eps = 1e-2f32;
    macro_rules! check {
        ($field:ident, $idx:expr) => {
            for &i in $idx {
                let analytic = net.blocks[0].$field.grad.data[i];
                net.blocks[0].$field.data.data[i] += eps;
                let lp = softmax_cross_entropy(
                    &net.forward_train(&tokens, p, seed).unwrap().0,
                    &targets,
                )
                .unwrap()
                .0;
                net.blocks[0].$field.data.data[i] -= 2.0 * eps;
                let lm = softmax_cross_entropy(
                    &net.forward_train(&tokens, p, seed).unwrap().0,
                    &targets,
                )
                .unwrap()
                .0;
                net.blocks[0].$field.data.data[i] += eps;
                let numeric = (lp - lm) / (2.0 * eps);
                assert!(
                    (numeric - analytic).abs() < 6e-3 + 0.03 * analytic.abs(),
                    "{}[{i}]: analytic={analytic:.6} numeric={numeric:.6}",
                    stringify!($field)
                );
            }
        };
    }
    check!(f2_w, &[0usize, 5, 11]);
    check!(f1_w, &[0usize, 7, 15]);
}

/// `backward_grads(&self)` returns exactly the gradients the in-place
/// `backward` stores, and leaves the network unmodified. This purity is what
/// lets the data-parallel workers borrow the master weights read-only
/// instead of deep-cloning the whole network per shard.
#[test]
fn backward_grads_matches_inplace_backward_and_leaves_weights_intact() {
    let mut rng = Rng::new(7);
    let mut net = TransformerNet::new(6, 4, 8, 2, 16, 2, &mut rng).unwrap();
    let tokens = [1usize, 2, 3, 4, 0, 5, 2, 1]; // two windows (T=4)
    let targets = [2usize, 3, 4, 5, 1, 0, 3, 2];
    let (logits, cache) = net.forward(&tokens).unwrap();
    let (_, dl) = softmax_cross_entropy(&logits, &targets).unwrap();

    // Pure: no weight or optimizer-moment mutation.
    let weights_before = net.snapshot_weights();
    let flat = net.backward_grads(&dl, &cache).unwrap();
    assert_eq!(
        net.snapshot_weights(),
        weights_before,
        "backward_grads mutated weights"
    );
    assert_eq!(flat.len(), net.num_params());

    // The in-place wrapper stores exactly those gradients (canonical order).
    net.zero_grad();
    net.backward(&dl, &cache).unwrap();
    let mut stored = Vec::new();
    for g in net.grad_tensors_mut() {
        stored.extend_from_slice(&g.data);
    }
    assert_eq!(
        stored, flat,
        "in-place backward differs from backward_grads"
    );
}
