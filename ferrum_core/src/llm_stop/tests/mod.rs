use super::*;
use crate::gguf::Gguf;
use crate::gguf_write::GgufBuilder;
use crate::MetaValue;

/// Byte-level BPE vocabulary: `a`..`z` are ids 0..25, then `Ã` (26) and `©` (27), whose
/// two bytes together decode to `é`.
fn tok() -> GgufTokenizer {
    let mut v: Vec<MetaValue> = ('a'..='z')
        .map(|c| MetaValue::String(c.to_string()))
        .collect();
    v.push(MetaValue::String("\u{c3}".into()));
    v.push(MetaValue::String("\u{a9}".into()));
    let mut b = GgufBuilder::new();
    b.meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()));
    b.meta("tokenizer.ggml.tokens", MetaValue::Array(v));
    GgufTokenizer::from_gguf(&Gguf::parse(b.into_bytes()).unwrap()).unwrap()
}

fn ids(s: &str) -> Vec<usize> {
    s.bytes().map(|b| (b - b'a') as usize).collect()
}

fn stops(s: &[&str]) -> Vec<String> {
    s.iter().map(|s| s.to_string()).collect()
}

/// Feed `out` one token at a time, like the generate hook; the step that matched.
fn feed(m: &mut StopMatcher, out: &[usize]) -> Option<usize> {
    (1..=out.len()).find(|&n| m.check(&out[..n]))
}

mod part_a;
