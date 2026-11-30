//! Dynamic CPU parallelism for the hot numeric kernels — built only on `std`.
//!
//! Ferrum adds no threading crates and is `#![forbid(unsafe_code)]`, so
//! there is no `rayon`/`num_cpus` and no `unsafe` lifetime tricks. Instead this
//! module runs a **persistent worker pool**: a fixed set of `'static` threads is
//! spawned once (lazily, on first use) and reused for every matmul, rather than
//! creating fresh OS threads per call. This matters most for autoregressive
//! generation, which issues thousands of small matmuls whose per-call
//! thread-creation cost would otherwise dominate (and even regress at high
//! thread counts).
//!
//! Because safe Rust cannot hand a borrowed closure to threads that outlive the
//! call, kernels share their read-only inputs through [`std::sync::Arc`] (one
//! cheap clone per matmul, not per worker) and each worker computes and returns
//! an **owned** output block; the caller stitches the blocks back together.
//!
//! Large matmuls skip the pool: [`run_scoped`] starts scoped threads that
//! *borrow* the operands and write straight into the output, which is cheaper
//! than copying everything once the multiply dominates the spawn ([`SCOPED_MIN_COST`]).
//!
//! The design is opt-out-safe:
//!
//! * Workloads below a scalar-work threshold run serially on the calling thread
//!   ([`should_parallelize`] returns `false`), so small matmuls pay nothing.
//! * The `wasm32` target, which has no threads, always runs serially and never
//!   spawns the pool.
//! * Splitting the output by rows never changes the per-element arithmetic, so
//!   results are **bit-for-bit identical** regardless of the thread count and
//!   training/inference stay deterministic.
//!
//! GPUs are never used: all parallelism is plain CPU threads.

#[cfg(not(target_arch = "wasm32"))]
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{channel, Sender};

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use std::sync::OnceLock;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
pub use part_d::*;
