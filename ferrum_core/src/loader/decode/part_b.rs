use super::*;

/// [`from_gguf`] taking ownership of the bytes: a file just read from disk is
/// parsed in place instead of copied (the borrowed form peaks one file's size
/// higher).
pub fn from_gguf_vec(bytes: Vec<u8>) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    let g = parse_gguf_vec(bytes)?;
    let r = GgufIn(&g);
    match g.architecture() {
        Some("gpt2") => gpt2_from(&r),
        Some("ferrum") => generic_from(&r),
        other => Err(bad(format!(
            "not a Ferrum-loadable model: architecture {other:?} (need gpt2 or ferrum)"
        ))),
    }
}

/// Parse GGUF bytes, with a pointed error for the removed FINF `.bin` format.
pub(in super::super) fn parse_gguf(bytes: &[u8]) -> Result<Gguf> {
    reject_finf(bytes)?;
    Gguf::parse(bytes.to_vec())
}

pub(super) fn parse_gguf_vec(bytes: Vec<u8>) -> Result<Gguf> {
    reject_finf(&bytes)?;
    Gguf::parse(bytes)
}

pub(super) fn reject_finf(bytes: &[u8]) -> Result<()> {
    if bytes.starts_with(b"FINF") {
        return Err(bad(
            "old Ferrum .bin (FINF) model — this format was removed; retrain to produce a .gguf"
                .into(),
        ));
    }
    Ok(())
}
