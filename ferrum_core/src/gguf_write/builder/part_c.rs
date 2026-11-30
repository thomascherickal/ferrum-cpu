use super::*;

pub(super) fn put_str(o: &mut Vec<u8>, s: &str) {
    put_u64(o, s.len() as u64);
    o.extend_from_slice(s.as_bytes());
}

/// Serialize one metadata value (type tag + payload). Mirrors `read_value`.
pub(super) fn put_value(o: &mut Vec<u8>, v: &MetaValue) {
    match v {
        MetaValue::U8(x) => {
            put_u32(o, VT_U8);
            o.push(*x);
        }
        MetaValue::I8(x) => {
            put_u32(o, VT_I8);
            o.push(*x as u8);
        }
        MetaValue::U16(x) => {
            put_u32(o, VT_U16);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::I16(x) => {
            put_u32(o, VT_I16);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::U32(x) => {
            put_u32(o, VT_U32);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::I32(x) => {
            put_u32(o, VT_I32);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::F32(x) => {
            put_u32(o, VT_F32);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Bool(x) => {
            put_u32(o, VT_BOOL);
            o.push(*x as u8);
        }
        MetaValue::String(s) => {
            put_u32(o, VT_STRING);
            put_str(o, s);
        }
        MetaValue::U64(x) => {
            put_u32(o, VT_U64);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::I64(x) => {
            put_u32(o, VT_I64);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::F64(x) => {
            put_u32(o, VT_F64);
            o.extend_from_slice(&x.to_le_bytes());
        }
        MetaValue::Array(items) => {
            put_u32(o, VT_ARRAY);
            // Element type tag from the first item (empty arrays default to STRING,
            // matching the common tokenizer-metadata case).
            let elem_tag = items.first().map(value_type_tag).unwrap_or(VT_STRING);
            put_u32(o, elem_tag);
            put_u64(o, items.len() as u64);
            for it in items {
                put_value_payload(o, it);
            }
        }
        MetaValue::Nums(n) => {
            put_u32(o, VT_ARRAY);
            put_u32(o, n.elem_tag());
            put_u64(o, n.len() as u64);
            n.write_payload(o);
        }
    }
}

/// The GGUF type tag for a value (without writing it).
pub(super) fn value_type_tag(v: &MetaValue) -> u32 {
    match v {
        MetaValue::U8(_) => VT_U8,
        MetaValue::I8(_) => VT_I8,
        MetaValue::U16(_) => VT_U16,
        MetaValue::I16(_) => VT_I16,
        MetaValue::U32(_) => VT_U32,
        MetaValue::I32(_) => VT_I32,
        MetaValue::F32(_) => VT_F32,
        MetaValue::Bool(_) => VT_BOOL,
        MetaValue::String(_) => VT_STRING,
        MetaValue::U64(_) => VT_U64,
        MetaValue::I64(_) => VT_I64,
        MetaValue::F64(_) => VT_F64,
        MetaValue::Array(_) | MetaValue::Nums(_) => VT_ARRAY,
    }
}
