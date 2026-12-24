use super::*;

/// Bytes one tensor of `n` elements of `ggml_type` occupies on disk.
pub(in super::super) fn type_nbytes(ggml_type: u32, n: usize) -> Result<usize> {
    let blocks = || -> Result<usize> {
        if !n.is_multiple_of(QK) {
            return Err(fmt(&format!(
                "quantized tensor element count {n} is not a multiple of {QK}"
            )));
        }
        Ok(n / QK)
    };
    let kblocks = || -> Result<usize> {
        if !n.is_multiple_of(QK_K) {
            return Err(fmt(&format!(
                "k-quant tensor element count {n} is not a multiple of {QK_K}"
            )));
        }
        Ok(n / QK_K)
    };
    // Checked multiplications: a hostile dims table (whose element count
    // saturates in `num_elements`) must produce a clean error, never an
    // overflow panic (debug) or a wrapped size (release).
    let mul = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| fmt("tensor byte size overflows"))
    };
    match ggml_type {
        GGML_F32 | GGML_I32 => mul(n, 4),
        GGML_F16 | GGML_I16 => mul(n, 2),
        GGML_Q8_0 => mul(blocks()?, 2 + QK),     // f16 d + 32×i8
        GGML_Q8_1 => mul(blocks()?, 2 + 2 + QK), // f16 d + f16 s + 32×i8
        GGML_Q4_0 => mul(blocks()?, 2 + QK / 2), // f16 d + 16 bytes
        GGML_Q4_1 => mul(blocks()?, 2 + 2 + QK / 2), // f16 d + f16 m + 16 bytes
        GGML_Q5_0 => mul(blocks()?, 2 + 4 + QK / 2), // f16 d + 4-byte qh + 16 bytes
        GGML_Q5_1 => mul(blocks()?, 2 + 2 + 4 + QK / 2), // f16 d + f16 m + qh + 16 bytes
        GGML_Q2_K => mul(kblocks()?, Q2_K_BLOCK),
        GGML_Q3_K => mul(kblocks()?, Q3_K_BLOCK),
        GGML_Q4_K => mul(kblocks()?, Q4_K_BLOCK),
        GGML_Q5_K => mul(kblocks()?, Q5_K_BLOCK),
        GGML_Q6_K => mul(kblocks()?, Q6_K_BLOCK),
        other => Err(fmt(&format!(
            "GGUF tensor type {other} is unsupported for sizing"
        ))),
    }
}

pub(in super::super) fn align_up(x: usize, a: usize) -> usize {
    if a == 0 {
        x
    } else {
        x.div_ceil(a).saturating_mul(a)
    }
}
