use super::to_usize;
use crate::gguf::format::{GGUF_MAGIC, VT_ARRAY};
use crate::gguf::test_support::{put_str, put_u32, put_u64};
use crate::gguf::{Gguf, MetaValue};

#[test]
fn parse_rejects_nested_arrays_and_unknown_types() {
    // metadata kv: key, value_type=ARRAY, elem_type=ARRAY → rejected.
    let mut bytes = Vec::new();
    put_u32(&mut bytes, GGUF_MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 0);
    put_u64(&mut bytes, 1);
    put_str(&mut bytes, "k");
    put_u32(&mut bytes, VT_ARRAY);
    put_u32(&mut bytes, VT_ARRAY); // nested
    put_u64(&mut bytes, 1);
    assert!(Gguf::parse(bytes).is_err());
}

#[test]
fn parse_rejects_a_scalar_of_an_unknown_value_type() {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, GGUF_MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 0);
    put_u64(&mut bytes, 1);
    put_str(&mut bytes, "k");
    put_u32(&mut bytes, 99);
    let e = Gguf::parse(bytes).err().unwrap();
    assert!(
        e.to_string().contains("unknown metadata value type 99"),
        "{e}"
    );
}

#[test]
fn parse_rejects_an_array_of_an_unknown_element_type() {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, GGUF_MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 0);
    put_u64(&mut bytes, 1);
    put_str(&mut bytes, "k");
    put_u32(&mut bytes, VT_ARRAY);
    put_u32(&mut bytes, 99); // no such element type
    put_u64(&mut bytes, 1);
    bytes.push(0);
    let e = Gguf::parse(bytes).err().unwrap();
    assert!(
        e.to_string().contains("unknown metadata value type 99"),
        "{e}"
    );
}

#[test]
fn to_usize_passes_values_through_and_saturates() {
    assert_eq!(to_usize(0), 0);
    assert_eq!(to_usize(12345), 12345);
    assert_eq!(
        to_usize(u64::MAX),
        usize::try_from(u64::MAX).unwrap_or(usize::MAX)
    );
    // as_usize on 64-bit integers uses the same checked conversion.
    assert_eq!(MetaValue::U64(7).as_usize(), Some(7));
    assert_eq!(MetaValue::I64(7).as_usize(), Some(7));
    assert_eq!(MetaValue::I64(-7).as_usize(), None);
}
