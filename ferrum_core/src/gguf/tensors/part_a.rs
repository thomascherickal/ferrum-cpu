use super::*;

impl Gguf {
    /// Find a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The raw on-disk bytes of one tensor — borrowed from the in-memory buffer,
    /// or read from disk into an owned buffer when streamed.
    pub(crate) fn tensor_bytes(&self, t: &TensorInfo) -> Result<Cow<'_, [u8]>> {
        let n = t.num_elements();
        let len = type_nbytes(t.ggml_type, n)?;
        let start = self
            .data_offset
            .checked_add(to_usize(t.offset))
            .ok_or_else(|| fmt("tensor offset overflow"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| fmt("tensor length overflow"))?;
        match &self.source {
            Source::Memory(bytes) => {
                if end > bytes.len() {
                    return Err(fmt(&format!("tensor '{}' data runs past EOF", t.name)));
                }
                Ok(Cow::Borrowed(&bytes[start..end]))
            }
            Source::Streamed { file, len: flen } => {
                if end > *flen {
                    return Err(fmt(&format!("tensor '{}' data runs past EOF", t.name)));
                }
                let mut f = file.lock().map_err(|_| fmt("GGUF file lock poisoned"))?;
                f.seek(SeekFrom::Start(start as u64))?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf)?;
                Ok(Cow::Owned(buf))
            }
        }
    }

    /// Dequantize a tensor to row-major f32 (in GGML storage order). Handles the
    /// legacy block formats and the common k-quant super-blocks (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K).
    pub fn dequantize(&self, t: &TensorInfo) -> Result<Vec<f32>> {
        let raw = self.tensor_bytes(t)?;
        let raw = raw.as_ref();
        let n = t.num_elements();
        match t.ggml_type {
            GGML_F32 => Ok(raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()),
            GGML_F16 => Ok(raw
                .chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect()),
            GGML_Q8_0 => dequant_q8_0(raw, n),
            GGML_Q8_1 => dequant_q8_1(raw, n),
            GGML_Q4_0 => dequant_q4_0(raw, n),
            GGML_Q4_1 => dequant_q4_1(raw, n),
            GGML_Q5_0 => dequant_q5(raw, n, false),
            GGML_Q5_1 => dequant_q5(raw, n, true),
            GGML_Q2_K => dequant_q2_k(raw, n),
            GGML_Q3_K => dequant_q3_k(raw, n),
            GGML_Q4_K => dequant_q4_k(raw, n),
            GGML_Q5_K => dequant_q5_k(raw, n),
            GGML_Q6_K => dequant_q6_k(raw, n),
            other => Err(fmt(&format!(
                "GGUF tensor type {other} not yet supported for dequant \
                 (the IQ* formats need their own decoders)"
            ))),
        }
    }

    /// Dequantize a tensor by name, then pack it to a Ferrum [`QWeight`] of the
    /// requested in-memory precision (int4/int8). `rows` is the weight's input
    /// dimension (the per-row scale axis); `rows × cols` must equal the tensor's
    /// element count.
    pub fn quantized_weight(&self, name: &str, rows: usize, kind: QKind) -> Result<QWeight> {
        let t = self
            .tensor(name)
            .ok_or_else(|| fmt(&format!("GGUF tensor '{name}' not found")))?;
        let f = self.dequantize(t)?;
        if rows == 0 || f.len() % rows != 0 {
            return Err(fmt(&format!(
                "tensor '{name}' length {} not divisible by rows {rows}",
                f.len()
            )));
        }
        let cols = f.len() / rows;
        Ok(QWeight::from_f32(&f, rows, cols, kind))
    }
}
