#[cfg(not(target_arch = "wasm32"))]
use super::*;

/// Start up to `n` workers with `spawn`. A failed spawn (e.g. `RLIMIT_NPROC`)
/// stops the build and keeps the workers started so far, so the pool degrades
/// to fewer workers - or none, in which case callers run serially - instead of
/// panicking. Results never depend on the worker count.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn build_pool(
    n: usize,
    mut spawn: impl FnMut(usize, std::sync::mpsc::Receiver<Job>) -> std::io::Result<()>,
) -> Pool {
    let mut senders = Vec::with_capacity(n);
    for id in 0..n {
        let (tx, rx) = channel::<Job>();
        if spawn(id, rx).is_err() {
            break;
        }
        senders.push(tx);
    }
    Pool { senders }
}

/// Fill a row-major `[m, n]` output by running `kernel(r0, r1, block)` over
/// contiguous row blocks on the persistent worker pool.
///
/// `kernel` must fill rows `r0..r1` into `block`, a fresh buffer of exactly
/// `(r1 - r0) * n` elements indexed locally (row `i` lives at `(i - r0) * n`).
/// Every row is produced by exactly one call, so the result does not depend on
/// the number of threads. `kernel` is shared across workers via `Arc`, so it
/// must own its inputs (typically `Arc<[f32]>` clones) — that ownership is what
/// lets the work run on threads outliving this call without any `unsafe`.
///
/// Intended to be called only when [`should_parallelize`] is `true`; it is
/// always correct, and on `wasm32` simply runs the kernel serially.
pub fn run<K>(m: usize, n: usize, kernel: K) -> Vec<f32>
where
    K: Fn(usize, usize, &mut [f32]) + Send + Sync + 'static,
{
    #[cfg(target_arch = "wasm32")]
    {
        let mut out = vec![0.0f32; m * n];
        kernel(0, m, &mut out);
        out
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = num_threads().max(1).min(m.max(1));
        // No workers (single thread, or every spawn failed): run serially.
        let pool = (threads > 1).then(pool).filter(|p| !p.senders.is_empty());
        let Some(pool) = pool else {
            let mut out = vec![0.0f32; m * n];
            kernel(0, m, &mut out);
            return out;
        };

        let rows_per = m.div_ceil(threads);
        let kernel = Arc::new(kernel);
        let (tx, rx) = channel::<(usize, Vec<f32>)>();

        let mut blocks = 0usize;
        let mut r0 = 0usize;
        while r0 < m {
            let r1 = (r0 + rows_per).min(m);
            let kernel = Arc::clone(&kernel);
            let tx = tx.clone();
            let job: Job = Box::new(move || {
                let mut block = vec![0.0f32; (r1 - r0) * n];
                kernel(r0, r1, &mut block);
                let _ = tx.send((r0, block));
            });
            // `blocks` never exceeds `threads`; if fewer workers started, they queue.
            let _ = pool.senders[blocks % pool.senders.len()].send(job);
            blocks += 1;
            r0 = r1;
        }
        drop(tx);

        let mut out = vec![0.0f32; m * n];
        for _ in 0..blocks {
            let (r0, block) = rx.recv().expect(WORKER_PANICKED);
            let start = r0 * n;
            out[start..start + block.len()].copy_from_slice(&block);
        }
        out
    }
}
