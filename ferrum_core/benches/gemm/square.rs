//! Section 1: square GEMM and the reference model's matmul shapes.
use std::hint::black_box;
use std::time::Duration;

use ferrum_core::ops;

use crate::util::{gemm_row, rand_matrix, time_best};

/// Square GEMM: compute-bound, uses the worker pool.
pub(crate) fn square_gemm(args: &[String], budget: Duration, seed: &mut u64) {
    println!("== Square GEMM   C[m×n] = A[m×k]·B[k×n]   (compute-bound; m≥2 ⇒ parallel) ==");
    // Only positive integers are size overrides; ignore anything else (cargo
    // passes harness flags like `--bench` to this binary). Fall back to defaults
    // when no numeric size was given.
    let parsed: Vec<usize> = args
        .iter()
        .filter_map(|a| a.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .collect();
    let sizes: Vec<usize> = if parsed.is_empty() {
        vec![256, 512, 1024, 2048]
    } else {
        parsed
    };
    for &s in &sizes {
        let a = rand_matrix(s, s, seed);
        let b = rand_matrix(s, s, seed);
        let (best, iters) = time_best(budget, || {
            let c = ops::matmul(black_box(&a), black_box(&b)).unwrap();
            black_box(c);
        });
        gemm_row(s, s, s, best, iters);
    }
    println!();
}

/// Reference-model shapes: small enough that per-call overhead shows.
pub(crate) fn reference_shapes(budget: Duration, seed: &mut u64) {
    println!("== Reference-model matmuls   (507,552-param SLM: context 128, embed 96, hidden 320, vocab 1024) ==");
    for &(m, k, n) in &[
        (128usize, 96usize, 288usize), // fused QKV projection
        (128, 96, 320),                // MLP up
        (128, 320, 96),                // MLP down
        (128, 96, 1024),               // LM head
        (512, 96, 320),                // 4 sequences
    ] {
        let a = rand_matrix(m, k, seed);
        let b = rand_matrix(k, n, seed);
        let (best, iters) = time_best(budget, || {
            let c = ops::matmul(black_box(&a), black_box(&b)).unwrap();
            black_box(c);
        });
        gemm_row(m, k, n, best, iters);
    }
    println!();
}
