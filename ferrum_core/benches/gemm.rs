//! Matrix-multiply benchmarks for Ferrum — the kernel that dominates both
//! training and inference. Std-only and `harness = false`, so it pulls in **no**
//! external dependency (no Criterion): it just times [`ferrum_core::ops::matmul`]
//! with [`std::time::Instant`], matching the measured-on-this-project style of
//! Manual.md §13 (Performance and benchmarks).
//!
//! Run:
//!   cargo bench --bench gemm
//!   FERRUM_NUM_THREADS=1 cargo bench --bench gemm   # force serial, for scaling
//!   cargo bench --bench gemm -- 512 1024 4096        # custom square GEMM sizes
//!
//! Three sections, each illustrating a point from the 1B-SLM analysis:
//!   1. Square GEMM   `C[m×n] = A[m×k]·B[k×n]` — compute-bound, crosses the
//!      parallel threshold, so it exercises the persistent worker pool (and, from
//!      about 20 M multiply-adds, the scoped threads). Reported
//!      as GFLOP/s. A second block times the matmul shapes of the 507,552-parameter
//!      reference SLM, small enough that per-call overhead shows.
//!   2. Decode GEMV   `c[1×n] = a[1×k]·W[k×n]` — the autoregressive hot path.
//!      Because `m == 1`, `should_parallelize` returns `false`, so this runs
//!      **serial on one core regardless of `FERRUM_NUM_THREADS`**. It is
//!      bandwidth-bound, so it is reported as GB/s of weight streamed.
//!   3. Synthesized decode step — replays the per-layer GEMVs of a ~1B-class
//!      config to get a measured ms/token and tokens/sec (an estimate; see the
//!      caveats it prints).

#![forbid(unsafe_code)]

// The sections live in `benches/gemm/`; `#[path]` keeps them out of Cargo's
// bench auto-discovery (which would treat `benches/*.rs` as separate benches).
#[path = "gemm/decode.rs"]
mod decode;
#[path = "gemm/square.rs"]
mod square;
#[path = "gemm/synth.rs"]
mod synth;
#[path = "gemm/synth_q.rs"]
mod synth_q;
#[path = "gemm/util.rs"]
mod util;

use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let budget = Duration::from_millis(1200);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;

    println!("Ferrum matmul benchmark — std-only benchmark, no Criterion");
    println!(
        "threads = {}   (FERRUM_NUM_THREADS = {})",
        ferrum_core::num_threads(),
        std::env::var("FERRUM_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
    );
    println!();

    square::square_gemm(&args, budget, &mut seed);
    square::reference_shapes(budget, &mut seed);
    decode::decode_gemv(budget, &mut seed);
    let w = synth::f32_step(&mut seed);
    decode::quantized_gemv(budget, &mut seed);
    synth_q::int4_step(w);
}
