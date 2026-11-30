use super::*;

#[test]
fn ids_outside_the_vocabulary_are_rejected_on_write_and_on_read() {
    let path = scratch("range");
    let e = write(&path, &[1, 2, 300, 4], &meta(300, None))
        .unwrap_err()
        .to_string();
    assert!(e.contains("token 2 is id 300"), "{e}");
    assert!(!std::path::Path::new(&path).exists());
    assert!(!std::path::Path::new(&format!("{path}.tmp")).exists());
    // An error from the id source aborts the write too and is passed through.
    let e = write_token_file(&path, &meta(300, None), |sink| {
        sink.push(&[1])?;
        Err(InferError::Io("disk gone".into()))
    })
    .unwrap_err();
    assert_eq!(e, InferError::Io("disk gone".into()));
    assert!(!std::path::Path::new(&path).exists());
    // Bad meta.
    assert!(write(&path, &[], &meta(0, None)).is_err());
    assert!(write(&path, &[], &meta(10, Some(10))).is_err());

    // A corrupt file: the last id overwritten with 0xFFFF.
    write(&path, &[1, 2, 3, 4], &meta(300, None)).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n - 2..].copy_from_slice(&[0xFF, 0xFF]);
    std::fs::write(&path, bytes).unwrap();
    let mut f = TokenFile::open(&path).unwrap();
    let mut out = Vec::new();
    f.read_window(0, 3, &mut out).unwrap();
    let e = f.read_window(0, 4, &mut out).unwrap_err().to_string();
    assert!(e.contains("token 3 is id 65535"), "{e}");
}

#[test]
fn the_reader_streams_it_holds_one_window_not_the_tokens() {
    let path = scratch("mem");
    let n = 200_000;
    write(&path, &ids(n, 300), &meta(300, None)).unwrap();
    let mut f = TokenFile::open(&path).unwrap();
    assert!(std::mem::size_of::<TokenFile>() < 256);
    assert_eq!(f.buffered_bytes(), 0, "nothing is cached at open");
    let mut out = Vec::new();
    for start in [0, 777, 199_000, n - 17] {
        f.read_window(start, 17, &mut out).unwrap();
    }
    assert_eq!(
        f.buffered_bytes(),
        17 * 2,
        "one window of I16 ids, not {n} tokens"
    );
    assert!(out.capacity() < 64);
}

#[test]
fn token_file_reader_rejects_each_malformed_header() {
    let path = scratch("hdr");
    let open_err = |bytes: Vec<u8>| {
        std::fs::write(&path, bytes).unwrap();
        TokenFile::open(&path).unwrap_err().to_string()
    };
    std::fs::write(&path, raw_token_file(1, true, &["tokens"])).unwrap();
    TokenFile::open(&path).unwrap();
    let e = open_err(raw_token_file(2, true, &["tokens"]));
    assert!(e.contains("unsupported token file version"), "{e}");
    let e = open_err(raw_token_file(1, false, &["tokens"]));
    assert!(e.contains("tokenizer_sha256"), "{e}");
    for tensors in [&[][..], &["tokens", "extra"], &["ids"]] {
        let e = open_err(raw_token_file(1, true, tensors));
        assert!(e.contains("expected exactly one 'tokens' tensor"), "{e}");
    }
}
