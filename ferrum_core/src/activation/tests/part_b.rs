use super::*;

#[test]
fn silu_matches_x_times_sigmoid() {
    // SiLU(0) = 0; SiLU(x) = x·σ(x); monotone-ish and smooth.
    let t = Tensor::vector(vec![0.0, 1.0, -1.0, 2.0]);
    let out = Activation::SiLU.apply(&t).unwrap();
    let expect: Vec<f32> = t.data.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    assert_eq!(out.data[0], 0.0);
    for (a, b) in out.data.iter().zip(&expect) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn unknown_tag_returns_none() {
    assert_eq!(Activation::from_tag(99), None);
}
