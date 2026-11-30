//! Pre-load memory checks for imported GGUFs, shared by every front end that loads one (the
//! CLI's `run-gguf`/`eval-gguf`/`export-gguf`/`finetune-gguf`, `ferrum-serve`, the GUI): the
//! resident-size estimate, the import-precision names, available RAM and the 90 % refusal.

use crate::gguf::Gguf;
use crate::quant::QKind;

/// Estimate the resident bytes of a model loaded from `g` at in-memory precision `prec`
/// (`None` = f32), from the tensor directory alone. The token embedding stays f32 in
/// `LlamaModel` (so it is the single largest array for big-vocab models); every other weight
/// packs to int4/int8/f32. A pre-load guard, not an exact figure; saturates instead of
/// overflowing on a hostile header.
pub fn resident_bytes(g: &Gguf, prec: Option<QKind>) -> usize {
    g.tensors.iter().fold(0usize, |total, t| {
        let n = t.num_elements();
        let bytes = if t.name == "token_embd.weight" {
            n.saturating_mul(4)
        } else {
            match prec {
                Some(QKind::Int4) => n.div_ceil(2),
                Some(QKind::Int8) => n,
                None => n.saturating_mul(4),
            }
        };
        total.saturating_add(bytes)
    })
}

/// The in-memory import precision a name stands for: `int4`/`q4`, `int8`/`q8`, or
/// `f32`/`none` (`Some(None)`, full f32). `None` for any other name; each caller words its
/// own refusal.
pub fn import_precision(name: &str) -> Option<Option<QKind>> {
    match name {
        "int4" | "q4" => Some(Some(QKind::Int4)),
        "int8" | "q8" => Some(Some(QKind::Int8)),
        "f32" | "none" => Some(None),
        _ => None,
    }
}

/// Best-effort available RAM in bytes (Linux `/proc/meminfo` `MemAvailable`); `None` where it
/// cannot be determined (other systems, wasm), in which case callers skip the guard.
pub fn available_memory_bytes() -> Option<usize> {
    available_memory_from(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// `MemAvailable` (bytes) from the text of `/proc/meminfo`.
pub fn available_memory_from(info: &str) -> Option<usize> {
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// The refusal when an estimate of `what` exceeds 90 % of the free RAM `avail` (unless
/// `force`); `advice` is appended after the numbers.
pub fn memory_error(
    what: &str,
    est: usize,
    avail: usize,
    force: bool,
    advice: &str,
) -> Option<String> {
    ((est as f64) > 0.9 * avail as f64 && !force).then(|| {
        format!(
            "estimated {what} ({:.2} GB) exceeds 90% of available ({:.2} GB) — {advice}",
            est as f64 / 1e9,
            avail as f64 / 1e9
        )
    })
}

#[cfg(test)]
mod tests;
