//! Compact storage for GGUF numeric metadata arrays.
//!
//! A `Vec<MetaValue>` costs 32 bytes per element, so a hostile 400 MB file of
//! one-byte elements reached 12.8 GB of RSS. [`NumArray`] stores the elements
//! at their on-disk width (1-8 bytes) and decodes them in one bulk read whose
//! size is checked against the file first.
use crate::error::Result;
use crate::gguf::cursor::{fmt, Cur};
use crate::gguf::format::{
    VT_BOOL, VT_F32, VT_F64, VT_I16, VT_I32, VT_I64, VT_I8, VT_U16, VT_U32, VT_U64, VT_U8,
};
use crate::gguf::MetaValue;

fn le<const N: usize>(b: &[u8]) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(b);
    a
}

macro_rules! num_array {
    ($($V:ident($T:ty) $tag:ident $size:literal, $dec:expr, $enc:expr;)*) => {
        /// A homogeneous numeric (or bool) metadata array at its on-disk width.
        /// Non-empty arrays of these element types are read as `NumArray`;
        /// string arrays stay [`MetaValue::Array`].
        #[derive(Clone, Debug, PartialEq)]
        pub enum NumArray {
            $(#[doc = concat!("Elements of type `", stringify!($T), "`.")] $V(Vec<$T>),)*
        }

        impl NumArray {
            /// Number of elements.
            pub fn len(&self) -> usize {
                match self { $(NumArray::$V(v) => v.len(),)* }
            }
            /// True when there are no elements.
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }
            /// Element `i` as a scalar [`MetaValue`].
            pub fn get(&self, i: usize) -> Option<MetaValue> {
                match self { $(NumArray::$V(v) => v.get(i).map(|&x| MetaValue::$V(x)),)* }
            }
            /// The elements as scalar [`MetaValue`]s.
            pub fn iter(&self) -> impl Iterator<Item = MetaValue> + '_ {
                (0..self.len()).filter_map(|i| self.get(i))
            }
            /// GGUF element type tag.
            pub(crate) fn elem_tag(&self) -> u32 {
                match self { $(NumArray::$V(_) => $tag,)* }
            }
            /// Append the little-endian element payload (no header).
            pub(crate) fn write_payload(&self, o: &mut Vec<u8>) {
                match self {
                    $(NumArray::$V(v) => v.iter().for_each(|x| ($enc)(x, o)),)*
                }
            }
            /// On-disk bytes per element of GGUF type `tag`, `None` if not numeric.
            pub(super) fn elem_size(tag: u32) -> Option<usize> {
                match tag { $($tag => Some($size),)* _ => None }
            }
            /// Decode `count` elements of type `tag`. The caller has checked
            /// `count * elem_size` against the file, so the allocation is bounded.
            pub(super) fn read(c: &mut Cur, tag: u32, count: usize) -> Result<NumArray> {
                match tag {
                    $($tag => {
                        let raw = c.take(count * $size)?;
                        Ok(NumArray::$V(raw.chunks_exact($size).map($dec).collect()))
                    })*
                    other => Err(fmt(&format!("GGUF unknown metadata value type {other}"))),
                }
            }
        }
    };
}

num_array! {
    U8(u8) VT_U8 1, |b: &[u8]| b[0], |x: &u8, o: &mut Vec<u8>| o.push(*x);
    I8(i8) VT_I8 1, |b: &[u8]| b[0] as i8, |x: &i8, o: &mut Vec<u8>| o.push(*x as u8);
    U16(u16) VT_U16 2, |b: &[u8]| u16::from_le_bytes(le(b)),
        |x: &u16, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    I16(i16) VT_I16 2, |b: &[u8]| i16::from_le_bytes(le(b)),
        |x: &i16, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    U32(u32) VT_U32 4, |b: &[u8]| u32::from_le_bytes(le(b)),
        |x: &u32, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    I32(i32) VT_I32 4, |b: &[u8]| i32::from_le_bytes(le(b)),
        |x: &i32, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    F32(f32) VT_F32 4, |b: &[u8]| f32::from_le_bytes(le(b)),
        |x: &f32, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    Bool(bool) VT_BOOL 1, |b: &[u8]| b[0] != 0, |x: &bool, o: &mut Vec<u8>| o.push(*x as u8);
    U64(u64) VT_U64 8, |b: &[u8]| u64::from_le_bytes(le(b)),
        |x: &u64, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    I64(i64) VT_I64 8, |b: &[u8]| i64::from_le_bytes(le(b)),
        |x: &i64, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
    F64(f64) VT_F64 8, |b: &[u8]| f64::from_le_bytes(le(b)),
        |x: &f64, o: &mut Vec<u8>| o.extend_from_slice(&x.to_le_bytes());
}

impl NumArray {
    /// Wrap as a [`MetaValue`]. An empty array becomes `MetaValue::Array(vec![])`,
    /// which is what the reader yields and how the writer has always encoded it.
    pub fn into_meta(self) -> MetaValue {
        if self.is_empty() {
            MetaValue::Array(Vec::new())
        } else {
            MetaValue::Nums(self)
        }
    }
}

#[cfg(test)]
mod tests;
