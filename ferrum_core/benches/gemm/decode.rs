//! Sections 2 and 4: f32 decode GEMV and the quantized (int8/int4) decode GEMV.
use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;

use ferrum_core::ops;
use ferrum_core::{QKind, QWeight};

use crate::util::{gemv_row, qgemv_row, rand_matrix, time_best};

/// The decode GEMV shapes of a ~1B-class model, shared by sections 2 and 4.
const SHAPES: [(usize, usize, &str); 4] = [
    (2048usize, 2048usize, "attn q/k/v/o proj"),
    (2048, 8192, "ffn up"),
    (8192, 2048, "ffn down"),
    (2048, 32000, "output logits"),
];

/// Decode GEMV: m=1 => serial, bandwidth-bound.
pub(crate) fn decode_gemv(budget: Duration, seed: &mut u64) {
    println!(
        "== Decode GEMV   c[1×n] = a[1×k]·W[k×n]   (m=1 ⇒ SERIAL on one core; bandwidth-bound) =="
    );
    for &(k, n, label) in &SHAPES {
        let a = rand_matrix(1, k, seed);
        let w = rand_matrix(k, n, seed);
        let (best, iters) = time_best(budget, || {
            let c = ops::matmul(black_box(&a), black_box(&w)).unwrap();
            black_box(c);
        });
        gemv_row(label, k, n, best, iters);
    }
    println!();
}

// ── 4. Quantized decode: packed weights (Opt#1) + column-split GEMV (Opt#2) ─
// The f32 sections above never touch the int4/int8 kernel that the "runnable
// 1B" claim rests on; this measures it directly. Bandwidth is over the
// **packed** bytes — the quantity that actually bounds quantized decode.
pub(crate) fn quantized_gemv(budget: Duration, seed: &mut u64) {
    println!("== Quantized decode GEMV   c[1×n] = a[1×k]·Wq[k×n]   (int8/int4 packed; m=1 column-split) ==");
    for &(k, n, label) in &SHAPES {
        let wf = rand_matrix(k, n, seed);
        let a = rand_matrix(1, k, seed);
        let bias = vec![0.0f32; n];
        for kind in [QKind::Int8, QKind::Int4] {
            let qw = Arc::new(QWeight::from_f32(&wf.data, k, n, kind));
            let packed = qw.resident_bytes();
            let (best, iters) = time_best(budget, || {
                black_box(ops::qlinear(black_box(&a), black_box(&qw), &bias).unwrap());
            });
            qgemv_row(
                label,
                if kind == QKind::Int8 { "int8" } else { "int4" },
                packed,
                best,
                iters,
            );
        }
    }
    println!();
}
