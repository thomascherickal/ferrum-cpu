use super::*;

#[test]
fn metavalue_accessors() {
    assert_eq!(MetaValue::U8(5).as_usize(), Some(5));
    assert_eq!(MetaValue::U64(7).as_usize(), Some(7));
    assert_eq!(MetaValue::I32(9).as_usize(), Some(9));
    assert_eq!(MetaValue::I32(-1).as_usize(), None);
    assert_eq!(MetaValue::I8(-3).as_usize(), None);
    assert_eq!(MetaValue::F32(2.5).as_f32(), Some(2.5));
    assert_eq!(MetaValue::U16(4).as_f32(), Some(4.0));
    assert_eq!(MetaValue::String("hi".into()).as_str(), Some("hi"));
    assert_eq!(MetaValue::Bool(true).as_usize(), None);
    assert_eq!(MetaValue::Array(vec![MetaValue::U8(1)]).as_f32(), None);
}

#[test]
fn open_grows_its_prefix_past_an_array_longer_than_the_first_read() {
    // 1.1 Mi one-byte elements: more than `open`'s first 1 MiB read, so
    // the count check must ask for more bytes, not reject the file.
    let n = 1_100_000;
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.meta("big", MetaValue::Array(vec![MetaValue::U8(7); n]));
    b.tensor("t", &[2], GGML_F32, vec![0; 8]);
    let bytes = b.into_bytes();
    let (p, o) = parse_and_open(&bytes);
    for g in [p.unwrap(), o.unwrap()] {
        assert_eq!(
            g.meta("big")
                .and_then(MetaValue::as_u8_slice)
                .map(<[u8]>::len),
            Some(n)
        );
        assert_eq!(g.file_len(), bytes.len());
    }
}

#[test]
fn open_rejects_an_absurd_length_claim_without_reading_the_whole_file() {
    // A sparse 64 MiB file whose header claims a 2^40-byte key: rejected from the
    // first 1 MiB read (before this fix `open` doubled its prefix to the file size).
    let path = std::env::temp_dir().join(format!("ferrum_gguf_claim_{}.gguf", std::process::id()));
    let mut hdr = Vec::new();
    put_u32(&mut hdr, GGUF_MAGIC);
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, 0);
    put_u64(&mut hdr, 1);
    put_u64(&mut hdr, 1 << 40);
    {
        use std::io::Write;
        let mut f = File::create(&path).unwrap();
        f.write_all(&hdr).unwrap();
        f.set_len(64 << 20).unwrap();
    }
    let e = Gguf::open(path.to_str().unwrap())
        .err()
        .unwrap()
        .to_string();
    let _ = std::fs::remove_file(&path);
    assert!(e.contains("truncated"), "{e}");
}

#[test]
fn wide_scalar_metadata_roundtrips_and_converts() {
    let mut b = GgufBuilder::new();
    b.meta("t.i16", MetaValue::I16(7))
        .meta("t.i16neg", MetaValue::I16(-1))
        .meta("t.i64", MetaValue::I64(-5))
        .meta("t.f64", MetaValue::F64(1.5));
    let g = Gguf::parse(b.into_bytes()).unwrap();
    assert_eq!(g.meta("t.i16"), Some(&MetaValue::I16(7)));
    assert_eq!(g.meta("t.i64"), Some(&MetaValue::I64(-5)));
    assert_eq!(g.meta("t.f64"), Some(&MetaValue::F64(1.5)));
    assert_eq!(g.meta("t.i16").unwrap().as_usize(), Some(7));
    assert_eq!(g.meta("t.i16neg").unwrap().as_usize(), None);
    assert_eq!(g.meta("t.f64").unwrap().as_f32(), Some(1.5));
}
