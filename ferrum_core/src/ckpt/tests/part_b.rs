use super::*;

#[test]
fn rewrite_edits_metadata_and_drops_tensors() {
    let out = rewrite(
        &sample(),
        |m| {
            m.insert("ferrum.ckpt.dim".into(), MetaValue::U32(9));
        },
        Some("p0.v"),
    );
    let g = open(&out, b"OLDM", ARCH).unwrap();
    assert_eq!(get_usize(&g, "dim").unwrap(), 9);
    assert_eq!(get_f32(&g, "p0.data", 2).unwrap(), vec![1.0, -2.5]);
    assert!(get_f32(&g, "p0.v", 2).is_err());
}

#[test]
fn open_rejects_tensors_past_eof_without_allocating() {
    // A tiny file whose directory claims enormous tensors.
    for dims in [vec![1u64 << 40], vec![u64::MAX], vec![1 << 33, 1 << 33]] {
        let mut b = begin(ARCH);
        b.tensor("p0.data", &dims, GGML_F32, vec![0u8; 4]);
        assert!(open(&b.into_bytes(), b"OLDM", ARCH).is_err(), "{dims:?}");
    }
    // Dropping the tail of a valid file also puts a tensor past EOF.
    let bytes = sample();
    assert!(open(&bytes[..bytes.len() - 4], b"OLDM", ARCH).is_err());
}

#[test]
fn empty_tensor_roundtrips() {
    let mut b = begin(ARCH);
    put_param(&mut b, 0, &[], &[], &[]);
    let g = open(&b.into_bytes(), b"OLDM", ARCH).unwrap();
    assert!(get_f32(&g, "p0.data", 0).unwrap().is_empty());
}

#[test]
fn open_owned_parses_in_place_and_matches_the_copying_open() {
    let bytes = sample();
    let (a, b) = (
        open(&bytes, b"OLDM", ARCH).unwrap(),
        open_owned(bytes.clone(), b"OLDM", ARCH).unwrap(),
    );
    assert_eq!(
        get_f32(&a, "p0.data", 2).unwrap(),
        get_f32(&b, "p0.data", 2).unwrap()
    );
    assert_eq!(get_usize(&a, "dim").unwrap(), get_usize(&b, "dim").unwrap());
    // Same pointed errors.
    let e = open_owned(b"OLDM\x01\x00\x00\x00".to_vec(), b"OLDM", ARCH)
        .err()
        .unwrap();
    assert!(e.to_string().contains("pre-GGUF checkpoint (OLDM)"), "{e}");
    assert!(open_owned(Vec::new(), b"OLDM", ARCH).is_err());
    assert!(open_owned(bytes, b"OLDM", "other").is_err());
}
