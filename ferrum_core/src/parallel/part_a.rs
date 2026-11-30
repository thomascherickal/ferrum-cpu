use super::*;

pub(super) static NUM_THREADS: OnceLock<usize> = OnceLock::new();

/// The worker-thread count Ferrum uses for parallel kernels, detected once and
/// cached for the lifetime of the process.
///
/// Resolution order:
/// 1. `FERRUM_NUM_THREADS` environment variable, if set to a positive integer.
/// 2. [`std::thread::available_parallelism`] (the CPU's reported parallelism).
/// 3. `1` if neither is available.
///
/// Always `1` on `wasm32`, which has no threads.
pub fn num_threads() -> usize {
    *NUM_THREADS.get_or_init(detect)
}

#[cfg(target_arch = "wasm32")]
pub(super) fn detect() -> usize {
    1
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn detect() -> usize {
    if let Ok(v) = std::env::var("FERRUM_NUM_THREADS") {
        match parse_thread_env(&v) {
            Some(n) => return n,
            None => eprintln!(
                "warning: FERRUM_NUM_THREADS={v:?} is not a positive integer; using the detected core count"
            ),
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// A `FERRUM_NUM_THREADS` value: `Some(n)` for a positive integer, `None` otherwise.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn parse_thread_env(v: &str) -> Option<usize> {
    v.parse::<usize>().ok().filter(|&n| n >= 1)
}

/// Total scalar multiply–add count below which threading is not worth its
/// dispatch cost; smaller outputs are computed serially.
pub(super) const PARALLEL_THRESHOLD: usize = 1 << 16;

/// Whether a row-major output with `rows` rows and an estimated total scalar
/// `cost` (e.g. `m * k * n` for a matmul) is worth splitting across the worker
/// pool. Callers should run the serial path directly when this is `false` to
/// avoid the input `Arc` clone the parallel path needs.
pub fn should_parallelize(rows: usize, cost: usize) -> bool {
    rows >= 2 && cost >= PARALLEL_THRESHOLD && num_threads() > 1
}

// ─────────────────────────────────────────────────────────────────────────────
// Persistent worker pool
// ─────────────────────────────────────────────────────────────────────────────
/// Panic message of a caller whose worker job panicked (see the pool loop).
#[cfg(not(target_arch = "wasm32"))]
pub(super) const WORKER_PANICKED: &str = "ferrum: a parallel worker job panicked";

#[cfg(not(target_arch = "wasm32"))]
pub(super) type Job = Box<dyn FnOnce() + Send + 'static>;

/// A fixed set of long-lived worker threads, each owning one job channel.
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct Pool {
    pub(super) senders: Vec<Sender<Job>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) static POOL: OnceLock<Pool> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        build_pool(num_threads().max(1), |id, rx| {
            std::thread::Builder::new()
                .name(format!("ferrum-worker-{id}"))
                .spawn(move || {
                    // Park on the channel; run jobs until the sender is dropped
                    // (only at process shutdown, since `POOL` is 'static). A
                    // panicking job must not kill its worker: the job's result
                    // sender is dropped by the unwind, so the caller's `recv`
                    // fails (and the caller panics), but the pool stays whole
                    // for every later call.
                    while let Ok(job) = rx.recv() {
                        let _ = catch_unwind(AssertUnwindSafe(job));
                    }
                })
                .map(drop)
        })
    })
}
