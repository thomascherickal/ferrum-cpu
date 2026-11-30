use super::NumArray;
use crate::gguf::format::{GGUF_MAGIC, VT_ARRAY, VT_U8};
use crate::gguf::test_support::{put_str, put_u32, put_u64};
use crate::gguf::{Gguf, MetaValue};
use crate::gguf_write::GgufBuilder;

fn one(key: &str, v: MetaValue) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    b.meta(key, v);
    b.into_bytes()
}

/// A header that claims `count` one-byte elements and then ends.
fn hostile(count: u64) -> Vec<u8> {
    let mut o = Vec::new();
    put_u32(&mut o, GGUF_MAGIC);
    put_u32(&mut o, 3);
    put_u64(&mut o, 0);
    put_u64(&mut o, 1);
    put_str(&mut o, "k");
    put_u32(&mut o, VT_ARRAY);
    put_u32(&mut o, VT_U8);
    put_u64(&mut o, count);
    o.extend_from_slice(&[1, 2, 3]);
    o
}

mod part_a;
mod part_b;
