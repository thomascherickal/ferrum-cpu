use super::*;

/// Encode a whole tensor's f32 values into GGUF on-disk bytes for `ggml_type`.
/// Quantized types require the length to be a multiple of their block size.
pub(crate) fn encode_tensor(data: &[f32], ggml_type: u32) -> Result<Vec<u8>> {
    let n = data.len();
    let need_mult = |m: usize| -> Result<()> {
        if !n.is_multiple_of(m) {
            return Err(InferError::Format(format!(
                "tensor length {n} is not a multiple of block size {m} for ggml type {ggml_type}"
            )));
        }
        Ok(())
    };
    Ok(match ggml_type {
        GGML_F32 => enc_f32(data),
        GGML_F16 => enc_f16(data),
        GGML_Q8_0 => {
            need_mult(QK)?;
            enc_q8_0(data)
        }
        GGML_Q8_1 => {
            need_mult(QK)?;
            enc_q8_1(data)
        }
        GGML_Q4_0 => {
            need_mult(QK)?;
            enc_q4_0(data)
        }
        GGML_Q4_1 => {
            need_mult(QK)?;
            enc_q4_1(data)
        }
        GGML_Q4_K => {
            need_mult(QK_K)?;
            enc_q4_k(data)
        }
        GGML_Q5_K => {
            need_mult(QK_K)?;
            enc_q5_k(data)
        }
        GGML_Q6_K => {
            need_mult(QK_K)?;
            enc_q6_k(data)
        }
        other => {
            return Err(InferError::Format(format!(
                "encode_tensor: unsupported ggml type {other}"
            )))
        }
    })
}

pub(super) fn enc_f32(data: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() * 4);
    for &x in data {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o
}

pub(super) fn enc_f16(data: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() * 2);
    for &x in data {
        o.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    o
}

/// Q8_0: per 32-element block, via the shared [`crate::quant::q8_0_block`]
/// (same encoder QAT snaps to). Decode is `d * q`.
pub(super) fn enc_q8_0(data: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(data.len() / QK * (2 + QK));
    for blk in data.chunks_exact(QK) {
        let (d16, q) = crate::quant::q8_0_block(blk);
        o.extend_from_slice(&d16.to_le_bytes());
        o.extend(q.iter().map(|&v| v as u8));
    }
    o
}
