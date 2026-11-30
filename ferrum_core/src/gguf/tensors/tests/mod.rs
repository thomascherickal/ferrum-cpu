use crate::gguf::format::{type_nbytes, GGML_F32, GGML_Q8_0};
use crate::gguf::format::{GGML_Q2_K, GGML_Q3_K};
use crate::gguf::test_support::parse_and_open;
use crate::gguf::test_support::synth_gguf;
use crate::gguf::Gguf;
use crate::gguf_write::GgufBuilder;
use crate::quant::QKind;

fn f32_file() -> Gguf {
    let mut b = GgufBuilder::new();
    b.tensor("w", &[2], GGML_F32, vec![0; 8]);
    Gguf::parse(b.into_bytes()).unwrap()
}

mod part_a;
mod part_b;
