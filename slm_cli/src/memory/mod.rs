//! Memory estimates and budgets for `run-gguf`, `finetune-gguf` and `export-gguf`.

pub(crate) use ferrum_core::memory::{memory_error, resident_bytes as estimate_resident_bytes};

#[cfg(test)]
thread_local! {
    static TEST_AVAIL_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_available_memory_override<R>(bytes: usize, f: impl FnOnce() -> R) -> R {
    TEST_AVAIL_OVERRIDE.with(|cell| {
        cell.set(Some(bytes));
        let res = f();
        cell.set(None);
        res
    })
}

pub(crate) fn available_memory_bytes() -> Option<usize> {
    #[cfg(test)]
    if let Some(v) = TEST_AVAIL_OVERRIDE.with(|c| c.get()) {
        return Some(v);
    }
    ferrum_core::memory::available_memory_bytes()
}

/// Peak resident bytes of applying a fine-tune checkpoint (`--resume`) to an f32 model of size
/// `est` with `apply_checkpoint_weights`: the model, the checkpoint's raw bytes (parsed in
/// place), and one decoded parameter at a time (the embedding table is the largest, 21-27% of
/// the model for SmolLM2/Qwen2.5; budgeted at half). Measured on SmolLM2-135M (est 0.54 GB,
/// 1.96 GB .flck): 2.70 GB peak, down from 5.77 GB when a LlamaTrainer wrapper (4x the model)
/// and flat f32 copies of the weights and both Adam moments were built (and 7.7 GB before the
/// bytes were handed over instead of copied).
pub(crate) fn resume_peak_bytes(est: usize, ckpt_len: usize) -> usize {
    est.saturating_add(ckpt_len).saturating_add(est / 2)
}

/// Size of the `--resume` checkpoint in bytes (0 if unreadable; the load reports that).
pub(crate) fn file_len(path: &str) -> usize {
    std::fs::metadata(path).map_or(0, |m| usize::try_from(m.len()).unwrap_or(usize::MAX))
}

/// Peak resident bytes of a fine-tune of f32 weights `est`: weights, gradient
/// and two Adam moments (4x), plus the checkpoint save, which serializes the
/// weights and both moments (3x) into the builder and again into the final
/// buffer (measured 6.4 GB for SmolLM2-135M, est 0.54 GB).
pub(crate) fn finetune_peak_bytes(est: usize) -> usize {
    est.saturating_mul(12)
}

/// Worker threads a fine-tune can afford. Every shard holds its own flat f32
/// gradient (about the size of the weights) on top of the weights, shared
/// gradient and two Adam moments (4x the weights), so an 8-thread run of a
/// 135M model peaks near 9 GB. Cap the shards so the total stays within half
/// of the available RAM; always at least one, never above `requested`.
pub(crate) fn finetune_threads(est: usize, avail: Option<usize>, requested: usize) -> usize {
    let Some(avail) = avail else {
        return requested;
    };
    let budget = (avail / 2).saturating_sub(est.saturating_mul(4));
    let per_thread = est.saturating_mul(3) / 2;
    (budget / per_thread.max(1)).clamp(1, requested.max(1))
}

/// The refusal when the fine-tune peak exceeds 90% of the free RAM (unless forced).
pub(crate) fn finetune_memory_error(peak: usize, avail: usize, force: bool) -> Option<String> {
    memory_error(
        "training memory",
        peak,
        avail,
        force,
        "fine-tune a smaller model, or pass --force to attempt it anyway.",
    )
}

/// The notice printed when [`finetune_threads`] lowered the request.
pub(crate) fn thread_cap_note(capped: usize, requested: usize) -> Option<String> {
    (capped < requested).then(|| {
        format!(
            "  note: using {capped} of {requested} threads (each holds a full gradient copy; \
             keeps training under half of the available RAM)"
        )
    })
}

#[cfg(test)]
mod tests;
