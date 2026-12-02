//! Section 3: a synthesized ~1B f32 decode step (an estimate).
use std::hint::black_box;
use std::time::Duration;

use ferrum_core::{ops, Tensor};

use crate::util::{rand_matrix, time_best};

// d_model=2048, d_ff=8192, layers=16, vocab=32000. Per token per layer:
// 4 attention projections + FFN up + FFN down, then one output projection.
// Weights from a single layer are replayed across all layers (keeps the
// benchmark's resident set ~0.4 GB instead of ~3 GB); see caveats below.
pub(crate) const D_MODEL: usize = 2048;
pub(crate) const D_FF: usize = 8192;
pub(crate) const LAYERS: usize = 16;
pub(crate) const VOCAB: usize = 32000;

/// The activations and one layer's f32 weights, reused by the int4 step.
pub(crate) struct Synth {
    pub(crate) a_dmodel: Tensor,
    pub(crate) a_dff: Tensor,
    pub(crate) w_proj: Tensor,
    pub(crate) w_up: Tensor,
    pub(crate) w_down: Tensor,
    pub(crate) w_logits: Tensor,
}

/// Time the f32 decode step and print its estimate; returns the weights.
pub(crate) fn f32_step(seed: &mut u64) -> Synth {
    let a_dmodel = rand_matrix(1, D_MODEL, seed);
    let a_dff = rand_matrix(1, D_FF, seed);
    let w_proj = rand_matrix(D_MODEL, D_MODEL, seed);
    let w_up = rand_matrix(D_MODEL, D_FF, seed);
    let w_down = rand_matrix(D_FF, D_MODEL, seed);
    let w_logits = rand_matrix(D_MODEL, VOCAB, seed);

    println!("== Synthesized decode step   d_model={D_MODEL}, d_ff={D_FF}, layers={LAYERS}, vocab={VOCAB} ==");
    let (best, iters) = time_best(Duration::from_millis(2000), || {
        for _ in 0..LAYERS {
            for _ in 0..4 {
                black_box(ops::matmul(black_box(&a_dmodel), black_box(&w_proj)).unwrap());
            }
            black_box(ops::matmul(black_box(&a_dmodel), black_box(&w_up)).unwrap());
            black_box(ops::matmul(black_box(&a_dff), black_box(&w_down)).unwrap());
        }
        black_box(ops::matmul(black_box(&a_dmodel), black_box(&w_logits)).unwrap());
    });
    let s = best.as_secs_f64();
    // Weight bytes streamed per token (the lower bound that sets the decode ceiling).
    let weight_bytes = ((4 * D_MODEL * D_MODEL + D_MODEL * D_FF + D_FF * D_MODEL) * LAYERS
        + D_MODEL * VOCAB) as f64
        * 4.0;
    println!(
        "  {:>8.1} ms/token   {:>6.2} tok/s   {:>6.1} GB/s effective   ({iters} iters)",
        s * 1e3,
        1.0 / s,
        weight_bytes / s / 1e9,
    );
    println!(
        "  weights streamed/token ≈ {:.2} GB  (this is the f32 footprint; int8 ⇒ ¼, int4 ⇒ ⅛)",
        weight_bytes / 1e9,
    );
    println!();
    println!("  NOTE: estimate. Excludes attention score·V matmuls, layernorm, softmax, and");
    println!("  sampling; one layer's weights are replayed, so they may stay warmer in cache");
    println!("  than a true {LAYERS}-layer model. The f32 §2 GEMV does not scale with threads");
    println!("  (m=1, serial); the quantized §4 below does, via the column-split (Opt#2).");
    println!();
    Synth {
        a_dmodel,
        a_dff,
        w_proj,
        w_up,
        w_down,
        w_logits,
    }
}
