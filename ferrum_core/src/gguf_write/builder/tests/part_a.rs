use super::*;

#[test]
fn builder_roundtrips_through_reader() {
    use crate::gguf::{Gguf, MetaValue, GGML_F32};

    // Two f32 tensors + scalar/string/array metadata.
    let t0: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let t1: Vec<f32> = (0..4).map(|i| -(i as f32)).collect();

    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    b.meta("llama.block_count", MetaValue::U32(2));
    b.meta(
        "tokenizer.ggml.tokens",
        MetaValue::Array(vec![
            MetaValue::String("a".into()),
            MetaValue::String("b".into()),
        ]),
    );
    b.tensor("t0", &[8], GGML_F32, f32s_to_le_bytes(&t0));
    b.tensor("t1", &[4], GGML_F32, f32s_to_le_bytes(&t1));
    let bytes = b.into_bytes();

    let g = Gguf::parse(bytes).unwrap();
    assert_eq!(g.version, 3);
    assert_eq!(g.architecture(), Some("llama"));
    assert_eq!(g.meta("llama.block_count").unwrap().as_usize(), Some(2));
    // Tensors present with correct dims and decoded values.
    assert_eq!(g.dequantize(g.tensor("t0").unwrap()).unwrap(), t0);
    assert_eq!(g.dequantize(g.tensor("t1").unwrap()).unwrap(), t1);
    // Array metadata preserved.
    let tokens = g.meta("tokenizer.ggml.tokens").unwrap();
    assert_eq!(tokens.array_len(), Some(2));
    assert_eq!(tokens.array_get(0).unwrap().as_str(), Some("a"));
}

#[test]
#[should_panic(expected = "duplicate tensor name 't0'")]
fn duplicate_tensor_names_are_refused() {
    let mut b = GgufBuilder::new();
    b.tensor("t0", &[1], crate::gguf::GGML_F32, vec![0; 4]);
    b.tensor("t0", &[1], crate::gguf::GGML_F32, vec![0; 4]);
}

#[test]
fn every_metadata_kind_and_array_roundtrips_through_the_reader() {
    use crate::gguf::{Gguf, MetaValue};
    let kinds = [
        ("k.u8", MetaValue::U8(200)),
        ("k.i8", MetaValue::I8(-7)),
        ("k.u16", MetaValue::U16(60000)),
        ("k.i16", MetaValue::I16(-300)),
        ("k.u32", MetaValue::U32(4_000_000_000)),
        ("k.i32", MetaValue::I32(-5)),
        ("k.f32", MetaValue::F32(2.5)),
        ("k.bool", MetaValue::Bool(true)),
        ("k.str", MetaValue::String("hi".into())),
        ("k.u64", MetaValue::U64(1 << 40)),
        ("k.i64", MetaValue::I64(-(1 << 40))),
        ("k.f64", MetaValue::F64(-0.125)),
    ];
    let mut b = GgufBuilder::default();
    for (k, v) in &kinds {
        b.meta(k, v.clone());
        // The same scalar as a one-element array exercises the element writers.
        b.meta(&format!("{k}.arr"), MetaValue::Array(vec![v.clone()]));
    }
    let g = Gguf::parse(b.into_bytes()).unwrap();
    for (k, v) in &kinds {
        assert_eq!(g.meta(k), Some(v), "{k}");
        // Strings stay `Array`; numeric/bool arrays read back as compact `Nums`.
        let a = g.meta(&format!("{k}.arr")).unwrap();
        assert_eq!(a.array_len(), Some(1), "{k}.arr");
        assert_eq!(a.array_get(0).as_ref(), Some(v), "{k}.arr");
        assert_eq!(
            matches!(a, MetaValue::Array(_)),
            matches!(v, MetaValue::String(_)),
            "{k}.arr"
        );
    }
}

#[test]
fn nested_arrays_are_written_but_refused_by_the_reader() {
    use crate::gguf::{Gguf, MetaValue};
    let mut b = GgufBuilder::new();
    b.meta(
        "k.nested",
        MetaValue::Array(vec![MetaValue::Array(vec![MetaValue::U8(1)])]),
    );
    assert!(Gguf::parse(b.into_bytes()).is_err());
}
