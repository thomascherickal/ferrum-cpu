use super::*;

pub(in super::super) fn read_value(c: &mut Cur, vtype: u32) -> Result<MetaValue> {
    Ok(match vtype {
        VT_U8 => MetaValue::U8(c.u8()?),
        VT_I8 => MetaValue::I8(c.i8()?),
        VT_U16 => MetaValue::U16(c.u16()?),
        VT_I16 => MetaValue::I16(c.i16()?),
        VT_U32 => MetaValue::U32(c.u32()?),
        VT_I32 => MetaValue::I32(c.i32()?),
        VT_F32 => MetaValue::F32(c.f32()?),
        VT_BOOL => MetaValue::Bool(c.u8()? != 0),
        VT_STRING => MetaValue::String(c.string()?),
        VT_U64 => MetaValue::U64(c.u64()?),
        VT_I64 => MetaValue::I64(c.i64()?),
        VT_F64 => MetaValue::F64(c.f64()?),
        VT_ARRAY => {
            let elem_type = c.u32()?;
            if elem_type == VT_ARRAY {
                return Err(fmt("GGUF nested arrays are not supported"));
            }
            let count = to_usize(c.u64()?);
            if count == 0 {
                return Ok(MetaValue::Array(Vec::new()));
            }
            // Every element takes at least `min` bytes (its width, or the 8-byte
            // length prefix of a string), so the count is checked against the
            // bytes left in the file before anything is allocated: beyond the
            // file is final, beyond the bytes read so far means "read more"
            // (the "GGUF EOF" prefix lets `Gguf::open` grow its prefix).
            let num_size = NumArray::elem_size(elem_type);
            let min = match elem_type {
                VT_STRING => 8,
                _ => num_size
                    .ok_or_else(|| fmt(&format!("GGUF unknown metadata value type {elem_type}")))?,
            };
            let need = count
                .checked_mul(min)
                .ok_or_else(|| fmt("GGUF array count exceeds the file size"))?;
            if need > c.total - c.pos {
                return Err(fmt("GGUF array count exceeds the file size"));
            }
            if need > c.b.len() - c.pos {
                return Err(fmt("GGUF EOF: array count exceeds the bytes read"));
            }
            if num_size.is_some() {
                return Ok(MetaValue::Nums(NumArray::read(c, elem_type, count)?));
            }
            let mut items = Vec::with_capacity(count.min(1024));
            for _ in 0..count {
                items.push(read_value(c, elem_type)?);
            }
            MetaValue::Array(items)
        }
        other => return Err(fmt(&format!("GGUF unknown metadata value type {other}"))),
    })
}
