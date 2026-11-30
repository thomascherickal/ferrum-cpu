use super::*;

pub(super) fn align_up(x: usize, a: usize) -> usize {
    if a == 0 {
        x
    } else {
        x.div_ceil(a) * a
    }
}

/// A tensor queued for emission: name, dims (GGML order), type id, encoded bytes.
pub(in super::super) struct TensorOut {
    pub(in super::super) name: String,
    pub(in super::super) dims: Vec<u64>,
    pub(in super::super) ggml_type: u32,
    pub(in super::super) data: Vec<u8>,
}

/// Accumulates metadata + tensors, then emits a byte-exact GGUF v3 file.
/// The exact inverse of [`crate::gguf`]'s `parse_header`.
pub struct GgufBuilder {
    pub(in super::super) metadata: Vec<(String, MetaValue)>,
    pub(in super::super) tensors: Vec<TensorOut>,
    pub(in super::super) alignment: usize,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}
