use super::*;

#[test]
fn round_trips_in_both_widths_and_random_access_matches_the_source() {
    for (vocab, width) in [(300usize, 2usize), (32768, 2), (32769, 4), (50_000, 4)] {
        let path = scratch(&format!("rt{vocab}"));
        let v = ids(5000, vocab);
        let m = meta(vocab, Some(7));
        let st = write(&path, &v, &m).unwrap();
        assert_eq!(st.tokens, 5000);
        assert_eq!(st.bytes, std::fs::metadata(&path).unwrap().len());
        assert!(!std::path::Path::new(&format!("{path}.tmp")).exists());
        let mut f = TokenFile::open(&path).unwrap();
        assert_eq!(
            (f.len(), f.vocab_size(), f.eos_id()),
            (5000, vocab, Some(7))
        );
        assert_eq!(f.tokenizer_sha256(), m.tokenizer_sha256);
        assert_eq!(f.documents(), st.documents);
        assert_eq!(st.bytes, f.data_start + 5000 * width as u64);
        // Sliding, random and edge windows all equal the source slice.
        let mut out = Vec::new();
        let mut s = 99u64;
        let mut starts: Vec<(usize, usize)> =
            vec![(0, 5000), (0, 1), (4999, 1), (4983, 17), (123, 0)];
        for _ in 0..300 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let start = (s >> 33) as usize % 4990;
            starts.push((start, 1 + (s >> 20) as usize % 10));
        }
        for (start, len) in starts {
            f.read_window(start, len, &mut out).unwrap();
            assert_eq!(
                out,
                &v[start..start + len],
                "vocab {vocab} window {start}+{len}"
            );
        }
        assert!(f.read_window(4990, 11, &mut out).is_err(), "past the end");
        assert!(f.read_window(usize::MAX, 2, &mut out).is_err(), "overflow");
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn counts_documents_by_eos() {
    let path = scratch("docs");
    // a EOS b b EOS (trailing EOS = a final empty document, like `encode_docs`).
    let st = write(&path, &[1, 9, 2, 3, 9], &meta(10, Some(9))).unwrap();
    assert_eq!(st.documents, 3);
    assert_eq!(TokenFile::open(&path).unwrap().documents(), 3);
    // No EOS in the tokenizer: one document. Empty: none.
    assert_eq!(
        write(&path, &[1, 2, 3], &meta(10, None)).unwrap().documents,
        1
    );
    let st = write(&path, &[], &meta(10, Some(9))).unwrap();
    assert_eq!((st.tokens, st.documents), (0, 0));
    let f = TokenFile::open(&path).unwrap();
    assert!(f.is_empty() && f.eos_id() == Some(9));
}

#[test]
fn header_length_does_not_depend_on_the_counts() {
    let m = meta(300, Some(1));
    assert_eq!(
        header_bytes(&m, 0, 0).len(),
        header_bytes(&m, u64::MAX, u64::MAX).len()
    );
}

#[test]
fn truncated_file_is_rejected_at_open() {
    let path = scratch("trunc");
    write(&path, &ids(1000, 300), &meta(300, None)).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    for cut in [1, 2, 500, bytes.len() - 100] {
        std::fs::write(&path, &bytes[..bytes.len() - cut.min(bytes.len() - 1)]).unwrap();
        assert!(TokenFile::open(&path).is_err(), "cut {cut}");
    }
    std::fs::write(&path, b"GGUF").unwrap();
    assert!(TokenFile::open(&path).is_err());
}
