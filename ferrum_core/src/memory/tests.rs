use super::*;
use crate::gguf_write::GgufBuilder;

#[test]
fn resident_bytes_keeps_the_embedding_f32_and_packs_the_rest() {
    let mut b = GgufBuilder::new();
    b.tensor("token_embd.weight", &[5], 0, vec![0; 20]);
    b.tensor("blk.0.w", &[3], 0, vec![0; 12]);
    let g = Gguf::parse(b.into_bytes()).unwrap();
    assert_eq!(resident_bytes(&g, None), 20 + 12);
    assert_eq!(resident_bytes(&g, Some(QKind::Int8)), 20 + 3);
    assert_eq!(resident_bytes(&g, Some(QKind::Int4)), 20 + 2);
}

#[test]
fn import_precision_names() {
    assert_eq!(import_precision("int4"), Some(Some(QKind::Int4)));
    assert_eq!(import_precision("q4"), Some(Some(QKind::Int4)));
    assert_eq!(import_precision("int8"), Some(Some(QKind::Int8)));
    assert_eq!(import_precision("q8"), Some(Some(QKind::Int8)));
    assert_eq!(import_precision("f32"), Some(None));
    assert_eq!(import_precision("none"), Some(None));
    assert_eq!(import_precision("fp8"), None);
    assert_eq!(import_precision(""), None);
}

#[test]
fn memory_error_formats_the_numbers_and_honours_force() {
    let gb = 1_000_000_000;
    // 9.5 of 10 GB is over the 90% line.
    let e = memory_error("peak memory", 95 * gb / 10, 10 * gb, false, "do X.").unwrap();
    assert_eq!(
        e,
        "estimated peak memory (9.50 GB) exceeds 90% of available (10.00 GB) — do X."
    );
    // Exactly 90% and below passes; force always passes.
    assert_eq!(memory_error("m", 9 * gb, 10 * gb, false, "a"), None);
    assert_eq!(memory_error("m", 100 * gb, 10 * gb, true, "a"), None);
}

#[test]
fn available_memory_is_parsed_from_proc_meminfo_text() {
    let info = "MemTotal:       16000000 kB\nMemFree:  100 kB\nMemAvailable:    2048 kB\n";
    assert_eq!(available_memory_from(info), Some(2048 * 1024));
    assert_eq!(available_memory_from("MemTotal: 1 kB\n"), None);
    assert_eq!(available_memory_from("MemAvailable: lots kB\n"), None);
    assert_eq!(available_memory_from(""), None);
    // The real reader agrees with the parser on this machine's /proc (Linux only).
    #[cfg(target_os = "linux")]
    assert!(available_memory_bytes().is_some_and(|b| b > 0));
}
