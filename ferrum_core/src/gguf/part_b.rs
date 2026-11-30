use super::*;

impl MetaValue {
    /// Best-effort `usize` view of any integer scalar.
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            MetaValue::U8(v) => Some(v as usize),
            MetaValue::I8(v) if v >= 0 => Some(v as usize),
            MetaValue::U16(v) => Some(v as usize),
            MetaValue::I16(v) if v >= 0 => Some(v as usize),
            MetaValue::U32(v) => Some(v as usize),
            MetaValue::I32(v) if v >= 0 => Some(v as usize),
            MetaValue::U64(v) => usize::try_from(v).ok(),
            MetaValue::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }
    /// `f32` view of any float/integer scalar.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => self.as_usize().map(|u| u as f32),
        }
    }
    /// Borrow the string of a [`MetaValue::String`]; `None` for other kinds.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }
    /// Element count of an array value (either representation).
    pub fn array_len(&self) -> Option<usize> {
        match self {
            MetaValue::Array(a) => Some(a.len()),
            MetaValue::Nums(n) => Some(n.len()),
            _ => None,
        }
    }
    /// Element `i` of an array value, as a scalar/string [`MetaValue`].
    pub fn array_get(&self, i: usize) -> Option<MetaValue> {
        match self {
            MetaValue::Array(a) => a.get(i).cloned(),
            MetaValue::Nums(n) => n.get(i),
            _ => None,
        }
    }
    /// Borrow an `i32` array (e.g. `tokenizer.ggml.token_type`) without copying.
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            MetaValue::Nums(NumArray::I32(v)) => Some(v),
            _ => None,
        }
    }
    /// Borrow an `f32` array (e.g. `tokenizer.ggml.scores`) without copying.
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            MetaValue::Nums(NumArray::F32(v)) => Some(v),
            _ => None,
        }
    }
    /// Borrow a `u32` array without copying.
    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match self {
            MetaValue::Nums(NumArray::U32(v)) => Some(v),
            _ => None,
        }
    }
    /// Borrow a `u8` array without copying.
    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match self {
            MetaValue::Nums(NumArray::U8(v)) => Some(v),
            _ => None,
        }
    }
}

/// One tensor's directory entry (name, shape, element type, data offset).
#[derive(Clone, Debug)]
pub struct TensorInfo {
    /// Tensor name.
    pub name: String,
    /// Dimensions in GGML order (`dims[0]` is the fastest-varying axis).
    pub dims: Vec<u64>,
    /// Raw GGML element-type id.
    pub ggml_type: u32,
    /// Byte offset of this tensor within the tensor-data section.
    pub offset: u64,
}
