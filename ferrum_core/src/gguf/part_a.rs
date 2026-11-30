use super::*;

/// A typed GGUF metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    /// A unsigned 8-bit integer.
    U8(u8),
    /// A signed 8-bit integer.
    I8(i8),
    /// A unsigned 16-bit integer.
    U16(u16),
    /// A signed 16-bit integer.
    I16(i16),
    /// A unsigned 32-bit integer.
    U32(u32),
    /// A signed 32-bit integer.
    I32(i32),
    /// A unsigned 64-bit integer.
    U64(u64),
    /// A signed 64-bit integer.
    I64(i64),
    /// A 32-bit float.
    F32(f32),
    /// A 64-bit float.
    F64(f64),
    /// A boolean.
    Bool(bool),
    /// A UTF-8 string.
    String(String),
    /// An array of strings (or, when built by hand, of scalars).
    Array(Vec<MetaValue>),
    /// A non-empty numeric/bool array stored at its on-disk width: what the
    /// reader yields for every such array (1-8 bytes per element, not 32).
    /// The writer encodes it identically to the equivalent [`MetaValue::Array`].
    Nums(NumArray),
}
