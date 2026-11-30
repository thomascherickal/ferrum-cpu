use super::*;

// A hostile dims table must degrade to a clean error, never an overflow
// panic (debug builds) or a wrapped size (release builds).
#[test]
fn hostile_dims_error_instead_of_panicking() {
    let t = TensorInfo {
        name: "x".into(),
        dims: vec![u64::MAX, 8],
        ggml_type: GGML_F32,
        offset: 0,
    };
    assert_eq!(t.num_elements(), usize::MAX); // saturated, not wrapped
    assert!(type_nbytes(GGML_F32, t.num_elements()).is_err());
    assert!(type_nbytes(GGML_F16, t.num_elements()).is_err());
}

#[test]
fn a_general_alignment_key_sets_the_data_offset() {
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.meta("general.alignment", crate::gguf::MetaValue::U32(64));
    let bytes = b.into_bytes();
    let (_, _, _, data_offset) = super::super::parse_header(&bytes, bytes.len()).unwrap();
    assert_eq!(data_offset % 64, 0);
    assert!(data_offset >= bytes.len());
}

#[test]
fn parse_rejects_truncation() {
    let mut bytes = synth_llama();
    bytes.truncate(bytes.len() - 20); // chop tensor data
                                      // The directory is intact, but the last tensor's data ran off the end:
                                      // the extent check refuses the file at parse time.
    let e = Gguf::parse(bytes)
        .err()
        .expect("truncated data must not parse");
    assert!(e.to_string().contains("runs past EOF"), "{e}");
}

#[test]
fn check_extents_accepts_valid_layouts_in_any_order() {
    // Three 16-byte F32 tensors, a gap between the 2nd and 3rd, listed out
    // of offset order; the last ends exactly at `avail`.
    let ts = [
        ti("c", &[4], GGML_F32, 48),
        ti("a", &[4], GGML_F32, 0),
        ti("b", &[4], GGML_F32, 16),
    ];
    check_extents(&ts, 64).unwrap();
    check_extents(&[], 0).unwrap();
}

#[test]
fn check_extents_rejects_overlap_and_out_of_range() {
    let a = ti("a", &[4], GGML_F32, 0);
    // One byte of overlap, an identical offset, and containment.
    assert!(extents_err(&[a.clone(), ti("b", &[4], GGML_F32, 15)], 64).contains("overlap"));
    assert!(extents_err(&[a.clone(), ti("b", &[4], GGML_F32, 0)], 64).contains("overlap"));
    assert!(extents_err(
        &[ti("big", &[8], GGML_F32, 0), ti("in", &[1], GGML_F32, 8)],
        64
    )
    .contains("overlap"));
    // Past the data section, and an offset that overflows u64 when the
    // length is added.
    assert!(extents_err(&[ti("a", &[4], GGML_F32, 52)], 64).contains("past EOF"));
    assert!(extents_err(&[ti("a", &[4], GGML_F32, u64::MAX)], 64).contains("past EOF"));
    // Many tensors sharing one offset: the sum exceeds `avail` by far but
    // each is individually in range - still rejected, without allocating.
    let many: Vec<_> = (0..5000)
        .map(|i| ti(&format!("t{i}"), &[16], GGML_F32, 0))
        .collect();
    assert!(extents_err(&many, 64).contains("overlap"));
}

#[test]
fn check_extents_skips_tensors_it_cannot_size() {
    // Unsupported type, ragged quantized count, and the legal 1-D empty
    // tensor: none has a byte extent, so none is extent-checked here,
    // even where they collide with a real tensor or lie past `avail`.
    let ts = [
        ti("real", &[4], GGML_F32, 0),
        ti("unsupported", &[4], 99, 0),
        ti("ragged", &[33], GGML_Q8_0, 0),
        ti("empty", &[0], GGML_F32, 4),
    ];
    check_extents(&ts, 16).unwrap();
    // ...and each still errors when actually read.
    let mut b = crate::gguf_write::GgufBuilder::new();
    b.tensor("x", &[4], 99, vec![0; 16]);
    let g = Gguf::parse(b.into_bytes()).unwrap();
    assert!(g.dequantize(&g.tensors[0]).is_err());
}
