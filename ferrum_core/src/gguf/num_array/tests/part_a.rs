use super::*;

#[test]
fn typed_arrays_write_the_same_bytes_as_scalar_arrays_and_roundtrip() {
    let cases: Vec<(NumArray, Vec<MetaValue>)> = vec![
        (
            NumArray::U8(vec![0, 255]),
            vec![MetaValue::U8(0), MetaValue::U8(255)],
        ),
        (
            NumArray::I8(vec![-1, 7]),
            vec![MetaValue::I8(-1), MetaValue::I8(7)],
        ),
        (NumArray::U16(vec![65535]), vec![MetaValue::U16(65535)]),
        (NumArray::I16(vec![-300]), vec![MetaValue::I16(-300)]),
        (
            NumArray::U32(vec![4_000_000_000]),
            vec![MetaValue::U32(4_000_000_000)],
        ),
        (
            NumArray::I32(vec![-5, 3, 1]),
            [-5, 3, 1].map(MetaValue::I32).to_vec(),
        ),
        (
            NumArray::F32(vec![-1.5, 0.25]),
            vec![MetaValue::F32(-1.5), MetaValue::F32(0.25)],
        ),
        (
            NumArray::Bool(vec![true, false]),
            vec![MetaValue::Bool(true), MetaValue::Bool(false)],
        ),
        (NumArray::U64(vec![1 << 40]), vec![MetaValue::U64(1 << 40)]),
        (
            NumArray::I64(vec![-(1 << 40)]),
            vec![MetaValue::I64(-(1 << 40))],
        ),
        (NumArray::F64(vec![0.125]), vec![MetaValue::F64(0.125)]),
    ];
    for (n, items) in cases {
        let typed = one("k", MetaValue::Nums(n.clone()));
        assert_eq!(typed, one("k", MetaValue::Array(items.clone())), "{n:?}");
        let g = Gguf::parse(typed).unwrap();
        assert_eq!(g.meta("k"), Some(&MetaValue::Nums(n.clone())));
        assert_eq!(n.iter().collect::<Vec<_>>(), items);
    }
}

#[test]
fn empty_and_string_arrays_keep_the_array_representation() {
    let g = Gguf::parse(one("e", NumArray::I32(vec![]).into_meta())).unwrap();
    assert_eq!(g.meta("e"), Some(&MetaValue::Array(vec![])));
    let strs = MetaValue::Array(vec![
        MetaValue::String("a".into()),
        MetaValue::String("bc".into()),
    ]);
    let g = Gguf::parse(one("s", strs.clone())).unwrap();
    assert_eq!(g.meta("s"), Some(&strs));
}

#[test]
fn tokenizer_scores_and_types_roundtrip_with_slice_accessors() {
    let mut b = GgufBuilder::new();
    b.meta(
        "tokenizer.ggml.scores",
        MetaValue::Nums(NumArray::F32(vec![0.0, -1.5, -2.25])),
    );
    b.meta(
        "tokenizer.ggml.token_type",
        MetaValue::Nums(NumArray::I32(vec![3, 1, 1])),
    );
    let g = Gguf::parse(b.into_bytes()).unwrap();
    assert_eq!(
        g.meta("tokenizer.ggml.scores").unwrap().as_f32_slice(),
        Some(&[0.0, -1.5, -2.25][..])
    );
    let t = g.meta("tokenizer.ggml.token_type").unwrap();
    assert_eq!(t.as_i32_slice(), Some(&[3, 1, 1][..]));
    assert_eq!(
        (t.array_len(), t.array_get(1)),
        (Some(3), Some(MetaValue::I32(1)))
    );
}

#[test]
fn a_huge_array_count_with_a_short_body_is_rejected_before_allocating() {
    let t = std::time::Instant::now();
    // 100M u8 (and 100M f32: 400 MB) claimed, 3 bytes present.
    let e = Gguf::parse(hostile(100_000_000)).err().unwrap();
    assert!(e.to_string().contains("array count exceeds"), "{e}");
    let e = Gguf::parse(hostile(u64::MAX)).err().unwrap();
    assert!(e.to_string().contains("array count exceeds"), "{e}");
    let mut f32s = hostile(100_000_000);
    let at = f32s.len() - 3 - 12;
    f32s[at..at + 4].copy_from_slice(&6u32.to_le_bytes()); // elem type F32
    assert!(Gguf::parse(f32s).is_err());
    assert!(t.elapsed().as_secs() < 2);
}
