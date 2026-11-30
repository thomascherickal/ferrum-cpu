use super::*;

#[test]
fn from_path_reads_a_file_and_open_rejects_a_data_section_past_eof() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();

    // from_path == parse of the same bytes.
    let (bytes, _, _, _) = synth_gguf();
    let ok = dir.join(format!("ferrum_gguf_from_path_{pid}.gguf"));
    std::fs::write(&ok, &bytes).unwrap();
    let g = Gguf::from_path(ok.to_str().unwrap()).unwrap();
    assert_eq!(g.architecture(), Some("ferrum-test"));
    assert!(Gguf::from_path("/nonexistent/ferrum.gguf").is_err());
    let _ = std::fs::remove_file(&ok);

    // A header-only file whose aligned data section starts past EOF: both
    // the in-memory and the streamed reader refuse it.
    let mut short = Vec::new();
    short.extend_from_slice(&0x4655_4747u32.to_le_bytes());
    short.extend_from_slice(&3u32.to_le_bytes());
    short.extend_from_slice(&0u64.to_le_bytes());
    short.extend_from_slice(&0u64.to_le_bytes());
    assert!(Gguf::parse(short.clone()).is_err());
    let p = dir.join(format!("ferrum_gguf_short_{pid}.gguf"));
    std::fs::write(&p, &short).unwrap();
    let err = Gguf::open(p.to_str().unwrap()).err().unwrap();
    let _ = std::fs::remove_file(&p);
    assert!(err.to_string().contains("past EOF"), "{err}");
}
