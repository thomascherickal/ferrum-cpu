use super::*;

#[test]
fn same_seed_same_sequence() {
    assert_eq!(
        {
            let mut r = Rng::new(42);
            (0..50).map(|_| r.next_u64()).collect::<Vec<_>>()
        },
        {
            let mut r = Rng::new(42);
            (0..50).map(|_| r.next_u64()).collect::<Vec<_>>()
        }
    );
}

#[test]
fn f32_in_unit_interval() {
    let mut r = Rng::new(7);
    for _ in 0..10_000 {
        let x = r.next_f32();
        assert!((0.0..1.0).contains(&x), "out of [0,1): {x}");
    }
}

#[test]
fn zero_seed_remapped() {
    // A zero seed should not lock the generator at 0 forever.
    let mut r = Rng::new(0);
    let vals: Vec<u64> = (0..10).map(|_| r.next_u64()).collect();
    assert!(vals.iter().any(|&v| v != 0));
}

#[test]
fn normal_mean_near_zero() {
    let mut r = Rng::new(99);
    let mean: f32 = (0..50_000).map(|_| r.next_normal()).sum::<f32>() / 50_000.0;
    assert!(mean.abs() < 0.05, "mean = {mean}");
}

#[test]
fn shuffled_indices_is_a_permutation() {
    let mut r = Rng::new(7);
    let n = 100;
    let perm = r.shuffled_indices(n);
    assert_eq!(perm.len(), n);
    let mut seen = perm.clone();
    seen.sort_unstable();
    assert_eq!(
        seen,
        (0..n).collect::<Vec<_>>(),
        "not a permutation of 0..n"
    );
    // Empty / singleton edge cases.
    assert!(Rng::new(1).shuffled_indices(0).is_empty());
    assert_eq!(Rng::new(1).shuffled_indices(1), vec![0]);
}

#[test]
fn shuffled_indices_is_deterministic_and_actually_shuffles() {
    assert_eq!(
        Rng::new(5).shuffled_indices(64),
        Rng::new(5).shuffled_indices(64)
    );
    // Overwhelmingly likely to differ from the identity for n=64.
    assert_ne!(
        Rng::new(5).shuffled_indices(64),
        (0..64).collect::<Vec<_>>()
    );
}

#[test]
fn normal_std_near_one() {
    let mut r = Rng::new(88);
    let xs: Vec<f32> = (0..50_000).map(|_| r.next_normal()).collect();
    let mean = xs.iter().sum::<f32>() / xs.len() as f32;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / xs.len() as f32;
    assert!((var.sqrt() - 1.0).abs() < 0.05, "std = {}", var.sqrt());
}
