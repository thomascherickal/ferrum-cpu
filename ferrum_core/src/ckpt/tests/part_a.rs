use super::*;

#[test]
fn roundtrip_scalars_and_bit_exact_tensors() {
    let g = open(&sample(), b"OLDM", ARCH).unwrap();
    assert_eq!(g.architecture(), Some(ARCH));
    assert_eq!(get_usize(&g, "dim").unwrap(), 7);
    assert_eq!(get_u64(&g, "step").unwrap(), u64::MAX - 1);
    assert!(get_bool(&g, "flag").unwrap());
    assert_eq!(get_f32(&g, "p0.data", 2).unwrap(), vec![1.0, -2.5]);
    let m = get_f32(&g, "p0.m", 2).unwrap();
    assert_eq!(m[0].to_bits(), f32::MIN_POSITIVE.to_bits());
    assert_eq!(get_f32(&g, "p0.v", 2).unwrap(), vec![3.0, 4.0]);
}

#[test]
fn old_magic_is_a_pointed_error() {
    let e = open(b"OLDM\x01\x00\x00\x00", b"OLDM", ARCH).err().unwrap();
    assert!(e.to_string().contains("pre-GGUF checkpoint (OLDM)"), "{e}");
    assert!(e.to_string().contains("retrain"), "{e}");
}

#[test]
fn foreign_and_truncated_input_error() {
    assert!(open(b"", b"OLDM", ARCH).is_err());
    assert!(open(b"not a checkpoint at all", b"OLDM", ARCH).is_err());
    let bytes = sample();
    assert!(open(&bytes[..bytes.len() / 2], b"OLDM", ARCH).is_err());
}

#[test]
fn wrong_architecture_and_missing_architecture() {
    let e = open(&sample(), b"OLDM", "other").err().unwrap();
    assert!(e.to_string().contains("not a other checkpoint"), "{e}");
    let mut b = GgufBuilder::new();
    b.meta("ferrum.ckpt.version", MetaValue::U32(1));
    let e = open(&b.into_bytes(), b"OLDM", ARCH).err().unwrap();
    assert!(e.to_string().contains("None"), "{e}");
}

#[test]
fn version_is_checked() {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String(ARCH.into()));
    b.meta("ferrum.ckpt.version", MetaValue::U32(2));
    let e = open(&b.into_bytes(), b"OLDM", ARCH).err().unwrap();
    assert!(
        e.to_string().contains("unsupported checkpoint version 2"),
        "{e}"
    );
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String(ARCH.into()));
    let e = open(&b.into_bytes(), b"OLDM", ARCH).err().unwrap();
    assert!(e.to_string().contains("ferrum.ckpt.version"), "{e}");
}

#[test]
fn scalar_getters_reject_missing_and_wrongly_typed_keys() {
    let g = open(&sample(), b"OLDM", ARCH).unwrap();
    assert!(get_usize(&g, "absent").is_err());
    assert!(get_u64(&g, "absent").is_err());
    assert!(get_u64(&g, "dim").is_err()); // U32, not U64
    assert!(get_bool(&g, "absent").is_err());
    assert!(get_bool(&g, "dim").is_err());
    assert!(get_usize(&g, "flag").is_err()); // Bool is not an integer
}

#[test]
fn u64_arrays_roundtrip_and_are_optional() {
    let mut b = begin(ARCH);
    put_u64s(&mut b, "xs", &[u64::MAX, 0, 7]);
    put_u32(&mut b, "dim", 3);
    let g = open(&b.into_bytes(), b"OLDM", ARCH).unwrap();
    assert_eq!(get_u64s(&g, "xs").unwrap(), Some(&[u64::MAX, 0, 7][..]));
    assert_eq!(get_u64s(&g, "absent").unwrap(), None);
    // A U32 scalar, not a u64 array: present, so "wrong type", not "missing".
    let e = get_u64s(&g, "dim").unwrap_err();
    assert!(e.to_string().contains("has the wrong type"), "{e}");
}

#[test]
fn tensor_getter_checks_presence_shape_and_type() {
    let g = open(&sample(), b"OLDM", ARCH).unwrap();
    let e = get_f32(&g, "p9.data", 2).unwrap_err();
    assert!(e.to_string().contains("missing tensor 'p9.data'"), "{e}");
    let e = get_f32(&g, "p0.data", 3).unwrap_err();
    assert!(e.to_string().contains("expected 3 F32"), "{e}");
    // Right element count, wrong type (Q8_0 = 8): rejected, not dequantized.
    let mut b = begin(ARCH);
    b.tensor("q", &[32], 8, vec![0u8; 34]);
    let g = open(&b.into_bytes(), b"OLDM", ARCH).unwrap();
    assert!(get_f32(&g, "q", 32).is_err());
}
