/// BPE training plus encoding the corpus, ms per KB of text (measured on a
/// 84-336 KB corpus: 1.3 + 1.3 ms/KB, independent of the vocabulary size).
pub(super) const TOKENIZE_MS_PER_KB: f64 = 2.6;
/// Imported-GGUF load / export throughput in millions of parameters per second
/// (fresh runs on a 29.4M-parameter llama: load 113-197, export 72-74).
pub(super) const LOAD_MPARAMS_PER_S: f64 = 110.0;
pub(super) const EXPORT_MPARAMS_PER_S: f64 = 70.0;
/// GGUF prefill GFLOP/s (8 threads, int4): 8.3 measured on a 29.4M-parameter
/// llama; 40 for a 1B model is the figure of Manual §13.4 (derived from the
/// GEMM rate, not measured). Interpolated in log(parameters).
pub(super) const PREFILL_POINTS: [(f64, f64); 2] = [(29.4e6, 8.3), (1.0e9, 40.0)];
/// f32 prefill is slower than int4 (75 vs 125-146 tokens/s measured on the 29.4M model).
pub(super) const PREFILL_F32_FACTOR: f64 = 0.6;
/// GEMM thread scaling relative to 8 threads: 14.2 vs 42 GFLOP/s (Manual §13.3).
pub(super) const GEMM_THREAD_SCALE: [(f64, f64); 2] = [(1.0, 0.34), (8.0, 1.0)];
/// Decode streams the non-embedding weights once per token at this effective
/// rate with 8 threads, by model size (interpolated in log(parameters)):
/// 0.8 GB/s for a 29.4M-parameter int4 model (14.7 MB in 18.5 ms, measured) and
/// 2.94 GB/s for a 1B int4 model (0.44 GB in 150 ms, Manual §13.4).
pub(super) const DECODE_BYTES_PER_S: [(f64, f64); 2] = [(29.4e6, 0.8e9), (1.0e9, 2.94e9)];
/// Decode speed relative to 8 threads: 3.95 vs 6.68 tokens/s (Manual §13.4).
pub(super) const DECODE_THREAD_SCALE: [(f64, f64); 2] = [(1.0, 0.59), (8.0, 1.0)];
/// Full-parameter fine-tune: GFLOP/s of `6 * M * token-passes` on one thread,
/// measured 4.83 on a 1.05M llama (3 threads: 10.25, 8: 16.46) and 2.33 derived
/// from Manual §9.2 (6 token-passes/s on 135M with 3 threads = 4.9 GFLOP/s).
/// Interpolated in log(parameters).
pub(super) const FT_POINTS: [(f64, f64); 2] = [(1.05e6, 4.83), (135e6, 2.33)];
/// Fine-tune speed-up over one thread: 1 / 3 / 8 threads = 1 / 2.1 / 3.4.
pub(super) const FT_THREAD_SCALE: [(f64, f64); 3] = [(1.0, 1.0), (3.0, 2.1), (8.0, 3.4)];
/// Peak fine-tune RAM is ~12x the f32 weights (Manual §9.2, measured 6.4 GB on 135M).
pub(super) const FT_PEAK_FACTOR: usize = 12;
/// Cleaning text, bytes/s: 115 MB/s measured on a 1.6 MB text, rounded down.
pub(super) const CLEAN_BYTES_PER_S: f64 = 100e6;
/// `prepare` (clean, NFKC, dedup, hash, split), bytes of input per second on one thread: 22.5 MB
/// of TinyStories took 0.62 s plain, 0.93 s with dedup + NFKC and 1.18 s with lowercase too
/// (release, 2026-10-27); the slowest is rounded down. Its RAM stays near 7 MB on that input.
pub(super) const PREPARE_BYTES_PER_S: f64 = 18e6;
/// `tokenize` (BPE-encode and write a token file), bytes of input per second on one thread: 20.2 MB
/// of TinyStories took 1.49 s and 1.13 MB took 0.08 s with a 1,024-token vocabulary (release,
/// 2026-10-27, 14 MB/s), rounded down. Its RAM stays near 7 MB.
pub(super) const TOKENIZE_BYTES_PER_S: f64 = 13e6;
/// `ollama create` reads and hashes the model file into its store, bytes/s. Assumed, not measured
/// (nothing in this repository starts Ollama while it measures); LM Studio's `import -l` links the
/// file instead and then waits for its listing, up to `LMS_LISTING_WAIT_S`.
pub(super) const OLLAMA_CREATE_BYTES_PER_S: f64 = 200e6;
pub(super) const LMS_LISTING_WAIT_S: f64 = 15.0;
/// SHA-256 of the model file (the server reports it in `/v1/info`), bytes/s. Assumed, not measured.
pub(super) const SHA256_BYTES_PER_S: f64 = 250e6;
/// Reading a file from disk, bytes/s. Assumed, not measured.
pub(super) const DISK_BYTES_PER_S: f64 = 200e6;
/// Download speed assumption, bytes/s, and the range shown around it.
pub(super) const NET_BYTES_PER_S: f64 = 5e6;
/// The app refuses training above 3/4 of available RAM or 16 GiB (`check_train_memory`).
pub(super) const TRAIN_RAM_FRACTION: f64 = 0.75;
pub(super) const TRAIN_RAM_CAP_MB: f64 = 16.0 * 1024.0;
/// Every GGUF guard in the app uses 90% of available RAM.
pub(super) const GGUF_RAM_FRACTION: f64 = 0.9;
