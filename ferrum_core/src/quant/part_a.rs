/// Tensors shorter than this stay f32 both in quantized GGUF files and during
/// QAT: biases and LayerNorm parameters are small (no size win) and
/// accuracy-sensitive.
pub const QUANT_MIN_LEN: usize = 64;

/// The symmetric int8 scale for a tensor: `max|value| / 127`.
pub fn int8_scale(data: &[f32]) -> f32 {
    data.iter().fold(0.0f32, |m, &v| m.max(v.abs())) / 127.0
}

/// Snap `data` onto the symmetric int8 grid in place (quantize → dequantize).
///
/// Mirrors the GGUF serialization rules: tensors shorter than
/// [`QUANT_MIN_LEN`] or containing non-finite values are left untouched.
/// Returns `true` if the tensor was quantized.
pub fn fake_quantize_int8(data: &mut [f32]) -> bool {
    if data.len() < QUANT_MIN_LEN || !data.iter().all(|v| v.is_finite()) {
        return false;
    }
    let scale = int8_scale(data);
    if scale == 0.0 {
        return true; // all zeros: already on the grid
    }
    for v in data.iter_mut() {
        *v = (*v / scale).round().clamp(-127.0, 127.0) * scale;
    }
    true
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-channel quantization (§7)
// ─────────────────────────────────────────────────────────────────────────────
//
// Per-tensor quantization uses a single scale for the whole tensor, so one
// outlier weight inflates the scale and coarsens *every* value. Per-channel
// quantization splits the tensor into `channels` contiguous rows (for a
// row-major `[channels, row_len]` weight matrix this is one scale per row) so an
// outlier only coarsens its own channel. Storage cost is `channels` extra f32
// scales — negligible against `channels × row_len` int8 weights.
/// One symmetric int8 scale per contiguous channel (row) of `data`. `channels`
/// must be non-zero and divide `data.len()`.
pub fn int8_scales_per_channel(data: &[f32], channels: usize) -> Vec<f32> {
    debug_assert!(channels != 0 && data.len().is_multiple_of(channels));
    let row = data.len() / channels.max(1);
    data.chunks(row.max(1)).map(int8_scale).collect()
}

/// Per-channel counterpart of [`fake_quantize_int8`]: snap each of the
/// `channels` contiguous rows of `data` onto its own int8 grid, in place.
///
/// Whole-tensor guards match [`fake_quantize_int8`]: tensors shorter than
/// [`QUANT_MIN_LEN`], non-finite tensors, or a `channels` that does not divide
/// the length are left untouched. With `channels == 1` this is exactly the
/// per-tensor behaviour. Returns `true` if the tensor was quantized.
pub fn fake_quantize_int8_per_channel(data: &mut [f32], channels: usize) -> bool {
    if channels == 0 || data.is_empty() || !data.len().is_multiple_of(channels) {
        return false;
    }
    if data.len() < QUANT_MIN_LEN || !data.iter().all(|v| v.is_finite()) {
        return false;
    }
    let row = data.len() / channels;
    for chunk in data.chunks_mut(row) {
        let scale = int8_scale(chunk);
        if scale > 0.0 {
            for v in chunk.iter_mut() {
                *v = (*v / scale).round().clamp(-127.0, 127.0) * scale;
            }
        }
    }
    true
}

// ─────────────────────────────────────────────────────────────────────────────
// In-memory quantized weights (§Opt#1): keep big weight matrices packed in RAM
// and feed them to the kernels *without* expanding to f32.
// ─────────────────────────────────────────────────────────────────────────────
//
// The decode hot path is bandwidth-bound: each generated token streams every
// weight once. Storing weights as int8 (¼ the bytes) or int4 (⅛) cuts both the
// resident footprint *and* the bytes streamed per token, which is the only lever
// that raises the bandwidth-limited token rate. `QWeight` is the in-memory
// counterpart used for imported Llama models and `qlinear`; it is *not* the
// GGUF on-disk codec (the loader writes/reads GGUF Q8_0/Q4_0 blocks). Symmetric,
// one scale per **input row** of the `[in_features, out_features]` matrix, so
// `value ≈ q × scale[row]`.
/// The 4-bit symmetric grid uses 15 levels (−7..=7); `scale = max|w| / 7`.
pub const INT4_MAX: f32 = 7.0;

/// Bit width of an in-memory quantized weight matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QKind {
    /// One signed byte per weight (`value = i8 × scale`).
    Int8,
    /// Two signed nibbles per byte (`value = nibble × scale`, nibble ∈ −7..=7).
    Int4,
}
