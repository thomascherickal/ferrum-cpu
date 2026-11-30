use super::*;

#[test]
fn softmax_activation_rejects_non_matrix() {
    let t = Tensor::vector(vec![1.0, 2.0]);
    assert!(Activation::Softmax.apply(&t).is_err());
}

#[test]
fn relu_clamps_negatives() {
    let t = Tensor::vector(vec![-2.0, 0.0, 3.0]);
    let out = Activation::ReLU.apply(&t).unwrap();
    assert_eq!(out.data, vec![0.0, 0.0, 3.0]);
}

#[test]
fn sigmoid_at_zero_is_half() {
    let t = Tensor::vector(vec![0.0]);
    let out = Activation::Sigmoid.apply(&t).unwrap();
    assert!((out.data[0] - 0.5).abs() < 1e-6);
}

#[test]
fn tanh_at_zero_is_zero() {
    let t = Tensor::vector(vec![0.0]);
    assert!((Activation::Tanh.apply(&t).unwrap().data[0]).abs() < 1e-7);
}

#[test]
fn softmax_sums_to_one() {
    let t = Tensor::matrix(1, 4, vec![1.0, 2.0, -1.0, 0.5]).unwrap();
    let p = Activation::Softmax.apply(&t).unwrap();
    let s: f32 = p.data.iter().sum();
    assert!((s - 1.0).abs() < 1e-6);
}

#[test]
fn identity_is_noop() {
    let t = Tensor::vector(vec![1.0, 2.0, 3.0]);
    assert_eq!(Activation::Identity.apply(&t).unwrap(), t);
}

#[test]
fn tag_roundtrips_all_variants() {
    for a in [
        Activation::Identity,
        Activation::ReLU,
        Activation::Sigmoid,
        Activation::Tanh,
        Activation::Softmax,
        Activation::SiLU,
    ] {
        assert_eq!(Activation::from_tag(a.tag()), Some(a));
    }
}

#[test]
fn gelu_matches_tanh_approximation_and_its_derivative() {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    for &x in &[-6.0f32, -2.0, -0.5, 0.0, 0.3, 1.0, 4.0] {
        let want = 0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh());
        assert!((gelu(x) - want).abs() < 1e-6, "gelu({x})");
        let h = 1e-3;
        let num = (gelu(x + h) - gelu(x - h)) / (2.0 * h);
        let g = gelu_grad(x);
        assert!((g - num).abs() < 1e-3, "gelu'({x}): {g} vs {num}");
    }
    assert_eq!(gelu(0.0), 0.0);
}

#[test]
fn gelu_saturates_cleanly_for_large_magnitudes() {
    for &x in &[10.0f32, 12.5, 30.0, 1e4, 1e10, 1e20, 3e38] {
        assert_eq!(gelu(x), x, "gelu({x}) is identity for large x");
        assert_eq!(gelu_grad(x), 1.0, "gelu'({x})");
        assert_eq!(gelu(-x).abs(), 0.0, "gelu(-{x}) is 0");
        assert_eq!(gelu_grad(-x), 0.0, "gelu'(-{x})");
    }
    // continuity just below the saturation point
    assert!((gelu_grad(9.99) - 1.0).abs() < 1e-6);
    assert!(gelu_grad(-9.99).abs() < 1e-6);
}

#[test]
fn gelu_known_values() {
    // tanh-approximation reference values (computed in f64)
    for &(x, want, wg) in &[
        (1.0f32, 0.841_191_9, 1.082_964_1),
        (-1.0, -0.158_808_1, -0.082_964_1),
        (0.5, 0.345_714, 0.867_369_9),
    ] {
        let (g, gg) = (gelu(x), gelu_grad(x));
        assert!((g - want).abs() < 2e-6, "gelu({x}) = {g}");
        assert!((gg - wg).abs() < 2e-6, "gelu'({x}) = {gg}");
    }
    assert_eq!(gelu_grad(0.0), 0.5);
}
