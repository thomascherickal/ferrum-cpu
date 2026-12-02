//! The synthesized int4 ~1B decode step, directly comparable to section 3.
use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;

use ferrum_core::{ops, QKind, QWeight};

use crate::synth::{Synth, D_FF, D_MODEL, LAYERS, VOCAB};
use crate::util::time_best;

/// Time the int4 decode step over the section-3 weights and print its estimate.
pub(crate) fn int4_step(w: Synth) {
    let Synth {
        a_dmodel,
        a_dff,
        w_proj,
        w_up,
        w_down,
        w_logits,
    } = w;
    // Synthesized int4 ~1B decode step — directly comparable to §3's f32 figure.
    println!("== Synthesized int4 decode step   d_model={D_MODEL}, d_ff={D_FF}, layers={LAYERS}, vocab={VOCAB} ==");
    let q_proj = Arc::new(QWeight::from_f32(
        &w_proj.data,
        D_MODEL,
        D_MODEL,
        QKind::Int4,
    ));
    let q_up = Arc::new(QWeight::from_f32(&w_up.data, D_MODEL, D_FF, QKind::Int4));
    let q_down = Arc::new(QWeight::from_f32(&w_down.data, D_FF, D_MODEL, QKind::Int4));
    let q_logits = Arc::new(QWeight::from_f32(
        &w_logits.data,
        D_MODEL,
        VOCAB,
        QKind::Int4,
    ));
    let b_dmodel = vec![0.0f32; D_MODEL];
    let b_dff = vec![0.0f32; D_FF];
    let b_vocab = vec![0.0f32; VOCAB];
    let (best, iters) = time_best(Duration::from_millis(2000), || {
        for _ in 0..LAYERS {
            for _ in 0..4 {
                black_box(
                    ops::qlinear(black_box(&a_dmodel), black_box(&q_proj), &b_dmodel).unwrap(),
                );
            }
            black_box(ops::qlinear(black_box(&a_dmodel), black_box(&q_up), &b_dff).unwrap());
            black_box(ops::qlinear(black_box(&a_dff), black_box(&q_down), &b_dmodel).unwrap());
        }
        black_box(ops::qlinear(black_box(&a_dmodel), black_box(&q_logits), &b_vocab).unwrap());
    });
    let s = best.as_secs_f64();
    let packed_per_token =
        (q_proj.resident_bytes() * 4 + q_up.resident_bytes() + q_down.resident_bytes()) * LAYERS
            + q_logits.resident_bytes();
    println!(
        "  {:>8.1} ms/token   {:>6.2} tok/s   {:>6.1} GB/s effective   ({iters} iters)",
        s * 1e3,
        1.0 / s,
        packed_per_token as f64 / s / 1e9,
    );
    println!(
        "  weights streamed/token ≈ {:.2} GB int4  (vs the f32 figure in §3; same caveats apply)",
        packed_per_token as f64 / 1e9,
    );
}
