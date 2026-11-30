use super::*;

/// An array count far beyond the file size is rejected by the container
/// parser before anything is reserved or built from it.
#[test]
fn tokenizer_file_array_count_is_bounded_by_file_size() {
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend_from_slice(&3u32.to_le_bytes());
    f.extend_from_slice(&0u64.to_le_bytes()); // tensors
    f.extend_from_slice(&2u64.to_le_bytes()); // kv
    let key = |f: &mut Vec<u8>, k: &str| {
        f.extend_from_slice(&(k.len() as u64).to_le_bytes());
        f.extend_from_slice(k.as_bytes());
    };
    key(&mut f, "general.architecture");
    f.extend_from_slice(&8u32.to_le_bytes());
    f.extend_from_slice(&16u64.to_le_bytes());
    f.extend_from_slice(b"ferrum-tokenizer");
    key(&mut f, "tokenizer.ggml.tokens");
    f.extend_from_slice(&9u32.to_le_bytes()); // array
    f.extend_from_slice(&8u32.to_le_bytes()); // of strings
    f.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
    let e = ByteBpeTokenizer::from_gguf_bytes(&f).err().unwrap();
    assert!(e.to_string().contains("array count exceeds"), "{e}");
}
