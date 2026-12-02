//! Tensor-info and extents fixtures, and the parse/open pair.
use crate::error::Result;
use crate::gguf::format::GGML_F32;
use crate::gguf::header::check_extents;
use crate::gguf::{Gguf, TensorInfo};

pub(in crate::gguf) fn ti(name: &str, dims: &[u64], ggml_type: u32, offset: u64) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        dims: dims.to_vec(),
        ggml_type,
        offset,
    }
}

pub(in crate::gguf) fn extents_err(ts: &[TensorInfo], avail: usize) -> String {
    check_extents(ts, avail).unwrap_err().to_string()
}

/// `n` equal F32 tensors of `floats` elements, laid out by the writer
/// (aligned, in order). Returns the bytes and the data-section start.
pub(in crate::gguf) fn n_tensor_file(n: usize, floats: usize) -> (Vec<u8>, usize) {
    let mut b = crate::gguf_write::GgufBuilder::new();
    for i in 0..n {
        let data = (0..floats)
            .flat_map(|j| ((i * floats + j) as f32).to_le_bytes())
            .collect();
        b.tensor(&format!("t{i}"), &[floats as u64], GGML_F32, data);
    }
    let bytes = b.into_bytes();
    let stride = (floats * 4).next_multiple_of(32);
    let start = bytes.len() - ((n - 1) * stride + floats * 4);
    (bytes, start)
}

/// Run both header paths (`parse` from memory, `open` streamed from disk).
pub(in crate::gguf) fn parse_and_open(bytes: &[u8]) -> (Result<Gguf>, Result<Gguf>) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "ferrum_gguf_extents_{}_{}.gguf",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes).unwrap();
    let opened = Gguf::open(path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    (Gguf::parse(bytes.to_vec()), opened)
}
