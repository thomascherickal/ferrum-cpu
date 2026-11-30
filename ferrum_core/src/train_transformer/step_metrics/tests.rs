use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::{train_transformer_steps, TransformerNet};

fn run(track: bool, threads: usize) -> (Vec<f32>, Vec<Option<f32>>, Vec<f32>) {
    let mut net = TransformerNet::new(5, 4, 8, 2, 16, 1, &mut Rng::new(3)).unwrap();
    net.set_window_stride(4);
    net.set_track_grad_norm(track);
    let tokens: Vec<usize> = (0..120).map(|i| (i * 3) % 5).collect();
    let (mut losses, mut norms) = (Vec::new(), Vec::new());
    train_transformer_steps(
        &mut net,
        &tokens,
        4,
        &Adam::new(0.01),
        &mut Rng::new(9),
        threads,
        usize::MAX,
        &mut |n, _| {
            let m = n.last_step_metrics().unwrap();
            losses.push(m.loss);
            norms.push(m.grad_norm);
            Ok(true)
        },
    )
    .unwrap();
    (losses, norms, net.snapshot_weights().concat())
}

#[test]
fn grad_norm_is_measured_only_on_request_and_never_changes_the_weights() {
    for threads in [1, 2] {
        let (l0, n0, w0) = run(false, threads);
        let (l1, n1, w1) = run(true, threads);
        assert!(n0.iter().all(Option::is_none), "off by default");
        assert!(n1
            .iter()
            .all(|n| n.is_some_and(|x| x.is_finite() && x > 0.0)));
        assert_eq!(l0, l1);
        assert_eq!(
            w0, w1,
            "tracking must not change the trained weights (threads {threads})"
        );
        assert!(l1.len() > 3);
    }
}

#[test]
fn clipping_reports_the_pre_clip_norm() {
    let mut net = TransformerNet::new(5, 4, 8, 2, 16, 1, &mut Rng::new(3)).unwrap();
    net.set_grad_clip(Some(1e-4));
    let tokens: Vec<usize> = (0..60).map(|i| i % 5).collect();
    let mut seen = Vec::new();
    train_transformer_steps(
        &mut net,
        &tokens,
        4,
        &Adam::new(0.01),
        &mut Rng::new(1),
        1,
        2,
        &mut |n, _| {
            seen.push(n.last_step_metrics().unwrap().grad_norm.unwrap());
            Ok(true)
        },
    )
    .unwrap();
    assert!(seen.iter().all(|&n| n > 1e-4), "{seen:?}");
}
