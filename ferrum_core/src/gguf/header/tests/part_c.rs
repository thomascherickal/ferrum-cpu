use super::*;

#[test]
fn check_extents_bounds_element_count_even_for_unsizable_tensors() {
    // 16 bytes hold at most 128 elements of any GGML type.
    check_extents(&[ti("ok", &[128], 99, 0)], 16).unwrap();
    for t in [
        ti("unsupported", &[129], 99, 0),
        ti("ragged", &[1 << 40], GGML_Q8_0, 0),
        ti("hostile", &[u64::MAX, 8], GGML_F32, 1000),
    ] {
        assert!(extents_err(&[t], 16).contains("exceeds what the file"));
    }
}

#[test]
fn hostile_header_counts_fail_fast() {
    let header = |n_tensors: u64, n_kv: u64| {
        let mut o = Vec::new();
        put_u32(&mut o, GGUF_MAGIC);
        put_u32(&mut o, 3);
        put_u64(&mut o, n_tensors);
        put_u64(&mut o, n_kv);
        o
    };
    // tensor / kv counts far beyond the bytes present.
    assert!(Gguf::parse(header(u64::MAX, 0)).is_err());
    assert!(Gguf::parse(header(0, u64::MAX)).is_err());
    // An array count larger than the file, and a string length past EOF.
    let mut a = header(0, 1);
    put_str(&mut a, "k");
    put_u32(&mut a, VT_ARRAY);
    put_u32(&mut a, VT_U8);
    put_u64(&mut a, 1 << 40);
    let e = Gguf::parse(a).err().unwrap().to_string();
    assert!(e.contains("array count exceeds"), "{e}");
    let mut s = header(0, 1);
    put_u64(&mut s, u64::MAX);
    assert!(Gguf::parse(s).is_err());
    // More than 8 dims.
    let mut d = header(1, 0);
    put_str(&mut d, "t");
    put_u32(&mut d, 9);
    assert!(Gguf::parse(d).err().unwrap().to_string().contains("9 dims"));
}

#[test]
fn patch_tensor_offset_rewrites_only_the_target_entry() {
    // Two 16-byte tensors at offsets 0 and 32; move the second to 16.
    let (mut bytes, _) = n_tensor_file(2, 4);
    patch_tensor_offset(&mut bytes, 1, 16);
    let g = Gguf::parse(bytes).unwrap();
    assert_eq!(
        g.tensors.iter().map(|t| t.offset).collect::<Vec<_>>(),
        [0, 16]
    );
}

#[test]
fn claims_beyond_the_file_are_final_but_within_it_ask_for_more_bytes() {
    // Header prefix whose first key claims `len` bytes (a 1-byte "k" follows).
    let with_key_len = |len: u64| {
        let mut o = Vec::new();
        put_u32(&mut o, GGUF_MAGIC);
        put_u32(&mut o, 3);
        put_u64(&mut o, 0);
        put_u64(&mut o, 1);
        put_u64(&mut o, len);
        o.push(b'k');
        o
    };
    let prefix = with_key_len(1 << 40);
    // The file is only 1 MiB: the claim can never be satisfied, so `open` must not
    // grow its prefix (it would read the whole file) -- the error is not a "need more".
    let e = parse_header(&prefix, 1 << 20).err().unwrap();
    assert!(!is_truncation(&e), "{e}");
    assert!(e.to_string().contains("truncated"), "{e}");
    // The same claim in a file big enough to hold it is a genuine "read more".
    let e = parse_header(&prefix, 1 << 41).err().unwrap();
    assert!(is_truncation(&e), "{e}");
    // Same split for array counts.
    let arr = |count: u64| {
        let mut o = with_key_len(1);
        put_u32(&mut o, VT_ARRAY);
        put_u32(&mut o, VT_U8);
        put_u64(&mut o, count);
        o
    };
    let e = parse_header(&arr(1 << 40), 1 << 20).err().unwrap();
    assert!(
        !is_truncation(&e) && e.to_string().contains("array count exceeds"),
        "{e}"
    );
    let e = parse_header(&arr(5000), 1 << 20).err().unwrap();
    assert!(is_truncation(&e), "{e}");
}
