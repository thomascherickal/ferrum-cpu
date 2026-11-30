use super::*;

#[test]
fn argmax_first_takes_the_first_of_equal_maxima() {
    assert_eq!(argmax_first(&[]), 0);
    assert_eq!(argmax_first(&[1.0]), 0);
    assert_eq!(argmax_first(&[0.1, 2.0, 2.0, 1.0]), 1);
    assert_eq!(argmax_first(&[3.0, 3.0, 3.0]), 0);
    assert_eq!(argmax_first(&[-1.0, -0.5, -0.5]), 1);
    assert_eq!(argmax_first(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
    // Greedy decoding uses it, regardless of the RNG.
    let p = SamplingParams::with_temperature(0.0);
    assert_eq!(
        sample_with_params(&[1.0, 5.0, 5.0], &p, &[], &mut Rng::new(1)),
        1
    );
}

#[test]
fn pick_by_mass_never_returns_a_zeroed_token() {
    // Probabilities summing below r (rounding): the old fallback was the last index.
    assert_eq!(pick_by_mass(&[0.5, 0.4, 0.0, 0.0], 0.95), 1);
    assert_eq!(
        pick_by_mass(&[0.0, 0.0, 0.0], 0.5),
        0,
        "no mass at all: index 0"
    );
    assert_eq!(pick_by_mass(&[0.2, 0.3, 0.5], 0.0), 0);
    assert_eq!(pick_by_mass(&[0.2, 0.3, 0.5], 0.2), 0);
    assert_eq!(pick_by_mass(&[0.2, 0.3, 0.5], 0.21), 1);
    assert_eq!(pick_by_mass(&[0.2, 0.3, 0.5], 1.0), 2);
    // r = 0 must not pick a token with no mass.
    assert_eq!(pick_by_mass(&[0.0, 1.0], 0.0), 1);
}
