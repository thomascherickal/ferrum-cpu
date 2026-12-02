//! An F32 tensor directory plus data section under construction.
use super::bytes::{put_f32, put_str, put_u32, put_u64};
use crate::gguf::format::GGML_F32;

pub(in crate::gguf) struct TBuf {
    pub(in crate::gguf) infos: Vec<u8>,
    pub(in crate::gguf) data: Vec<u8>,
    pub(in crate::gguf) count: u32,
}

impl TBuf {
    pub(in crate::gguf) fn new() -> Self {
        Self {
            infos: Vec::new(),
            data: Vec::new(),
            count: 0,
        }
    }
    /// Append an F32 tensor with GGUF dims `ne` (fastest axis first) and
    /// row-major values.
    pub(in crate::gguf) fn add(&mut self, name: &str, ne: &[u64], vals: &[f32]) {
        let off = self.data.len() as u64;
        for &v in vals {
            put_f32(&mut self.data, v);
        }
        put_str(&mut self.infos, name);
        put_u32(&mut self.infos, ne.len() as u32);
        for &d in ne {
            put_u64(&mut self.infos, d);
        }
        put_u32(&mut self.infos, GGML_F32);
        put_u64(&mut self.infos, off);
        self.count += 1;
    }
}
