use super::*;

/// Multiply two dimension fields read from an untrusted file, rejecting
/// overflow (relevant on 32-bit/wasm targets where usize is 32 bits).
pub(super) fn mul_dims(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| InferError::Format(format!("dimension product {a}×{b} overflows")))
}

/// On-disk weight precision selected at save time. In GGUF, `Int8` is Q8_0
/// and `Int4` is Q4_0 (matrices whose GGML row length is a multiple of 32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QPrec {
    /// Full f32.
    F32,
    /// int8 (GGUF Q8_0).
    Int8,
    /// int4 (GGUF Q4_0, ~8× smaller than f32).
    Int4,
}

/// Serialize with full f32 weights (Ferrum GGUF).
pub fn to_bytes(model: &Sequential, norm: &Normalizer, meta: &ModelMetadata) -> Result<Vec<u8>> {
    to_gguf(model, norm, meta, QPrec::F32)
}

/// Serialize with int8 (Q8_0) matrices, ≈4× smaller.
pub fn to_bytes_quantized(
    model: &Sequential,
    norm: &Normalizer,
    meta: &ModelMetadata,
) -> Result<Vec<u8>> {
    to_gguf(model, norm, meta, QPrec::Int8)
}

/// Serialize with int4 (Q4_0) matrices, ≈8× smaller.
pub fn to_bytes_quantized_int4(
    model: &Sequential,
    norm: &Normalizer,
    meta: &ModelMetadata,
) -> Result<Vec<u8>> {
    to_gguf(model, norm, meta, QPrec::Int4)
}

/// Load a model from GGUF bytes; see [`from_gguf`].
pub fn from_bytes(bytes: &[u8]) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    from_gguf(bytes)
}

/// [`from_bytes`] taking ownership of the bytes (no copy of the file); see [`from_gguf_vec`].
pub fn from_vec(bytes: Vec<u8>) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    from_gguf_vec(bytes)
}

/// Serialize the model, normalizer and metadata to a GGUF file at `path` (f32 matrices).
pub fn save(model: &Sequential, norm: &Normalizer, meta: &ModelMetadata, path: &str) -> Result<()> {
    std::fs::write(path, to_bytes(model, norm, meta)?)?;
    Ok(())
}

/// Like [`save`] with int8 matrices.
pub fn save_quantized(
    model: &Sequential,
    norm: &Normalizer,
    meta: &ModelMetadata,
    path: &str,
) -> Result<()> {
    std::fs::write(path, to_bytes_quantized(model, norm, meta)?)?;
    Ok(())
}

/// Like [`save`] with int4 matrices.
pub fn save_quantized_int4(
    model: &Sequential,
    norm: &Normalizer,
    meta: &ModelMetadata,
    path: &str,
) -> Result<()> {
    std::fs::write(path, to_bytes_quantized_int4(model, norm, meta)?)?;
    Ok(())
}

/// Read the GGUF file at `path` and rebuild the model, normalizer and metadata.
pub fn load(path: &str) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    from_gguf(&std::fs::read(path)?)
}

/// GPT-2's LayerNorm epsilon, which Ferrum's LayerNorm also uses.
pub(super) const LN_EPS: f32 = 1e-5;
