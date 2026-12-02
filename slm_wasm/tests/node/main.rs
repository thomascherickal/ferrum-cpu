//! The wasm module itself, run under Node by `wasm-bindgen-test-runner` (CI job `wasm`):
//!
//! ```text
//! CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
//!   cargo test -p slm_wasm --target wasm32-unknown-unknown --release --test node
//! ```
//!
//! On a native target this file is empty, so `cargo test --workspace` is unaffected. The tiny
//! model is built inside the test from fixed seeds (nothing to download or commit); it is not
//! trained, because training reads the clock, which this target lacks. The
//! tokenizer ids are integer-only and pinned to the values a native run gives; the generated
//! texts and the score were also taken from a native run, so a mismatch means wasm and native
//! numerics (libm) differ.

#![cfg(target_arch = "wasm32")]

mod part_a;
mod part_b;
mod support;
