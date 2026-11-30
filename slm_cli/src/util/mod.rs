#![allow(dead_code)]
//! Small helpers shared by several subcommands.

use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) fn fmt_err<T, E: std::fmt::Display>(
    res: Result<T, E>,
    prefix: &str,
) -> Result<T, String> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(format!("{prefix}: {e}")),
    }
}

pub(crate) fn err_str<T, E: std::fmt::Display>(res: Result<T, E>) -> Result<T, String> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(e.to_string()),
    }
}

pub(crate) fn time_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0xC0FFEE, |d| d.as_nanos() as u64)
        | 1
}

pub(crate) fn read_corpus(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let corpus = fmt_err(
        std::fs::read_to_string(path),
        &format!("cannot read corpus {path}"),
    )?;
    if corpus.trim().is_empty() {
        return Err(format!("corpus {path} is empty").into());
    }
    Ok(corpus)
}

/// Read up to `max_bytes` from `path` (truncated cleanly at a UTF-8 char boundary) so `--sample`
/// can pick a seed from a disk-streamed text corpus without loading the whole file into RAM.
pub(crate) fn read_corpus_prefix(
    path: &str,
    max_bytes: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    use std::io::Read;
    let f = fmt_err(
        std::fs::File::open(path),
        &format!("cannot read corpus {path}"),
    )?;
    let mut buf = Vec::with_capacity(max_bytes.min(1 << 16));
    fmt_err(
        f.take(max_bytes as u64).read_to_end(&mut buf),
        &format!("cannot read corpus {path}"),
    )?;
    let valid = match std::str::from_utf8(&buf) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&buf[..e.valid_up_to()]).unwrap_or(""),
    };
    Ok(valid.to_owned())
}

#[cfg(test)]
mod tests;
