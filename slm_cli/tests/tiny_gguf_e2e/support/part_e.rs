use super::*;

/// A stand-in for a model far bigger than any RAM, written as a sparse file: llama metadata, a
/// vocabulary, and one Q8_0 tensor of 2^36 elements (256 GiB as f32). The file only has to be as
/// long as the tensor claims, and a sparse file costs no disk. Commands that size a model from
/// its tensor directory refuse it before reading any weights. Returns `false` (and removes the
/// file) when the temp filesystem cannot make a sparse file that large, so the caller can skip.
#[cfg(target_os = "linux")]
pub(in super::super) fn write_over_budget_llama(path: &str) -> bool {
    const ELEMENTS: u64 = 1 << 36;
    const Q8_0: u32 = 8;
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    for (k, v) in [
        ("embedding_length", 8u32),
        ("block_count", 2),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 2),
        ("feed_forward_length", 16),
        ("context_length", 16),
    ] {
        b.meta(&format!("llama.{k}"), MetaValue::U32(v));
    }
    b.meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()));
    b.meta(
        "tokenizer.ggml.tokens",
        MetaValue::Array(letter_vocab().into_iter().map(MetaValue::String).collect()),
    );
    b.tensor("blk.0.huge.weight", &[ELEMENTS], Q8_0, vec![0; 34]);
    let bytes = b.into_bytes();
    std::fs::write(path, &bytes).unwrap();
    let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    let len = bytes.len() as u64 + ELEMENTS / 32 * 34;
    // A ~73 GB sparse file needs a filesystem with sparse-file support and no file-size limit.
    // Windows (NTFS) would allocate it for real, so there the test is skipped without trying.
    let sparse = cfg!(unix) && f.set_len(len).is_ok() && is_sparse(&f);
    if !sparse {
        let _ = std::fs::remove_file(path);
    }
    sparse
}

/// Fewer than 1 MiB of disk blocks actually allocated.
#[cfg(unix)]
pub(in super::super) fn is_sparse(f: &std::fs::File) -> bool {
    std::os::unix::fs::MetadataExt::blocks(&f.metadata().unwrap()) * 512 < (1 << 20)
}

#[cfg(not(unix))]
pub(in super::super) fn is_sparse(_: &std::fs::File) -> bool {
    false
}

/// A GGUF with an unsupported architecture, no tokenizer, and one tensor of ggml type `ty`.
pub(in super::super) fn bare_gguf(arch: &str, ty: u32) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String(arch.into()));
    b.tensor("w", &[32], ty, vec![0; 128]);
    b.into_bytes()
}
