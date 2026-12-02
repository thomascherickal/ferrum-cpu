use super::transpose_2d;
use crate::gguf::format::{align_up, DEFAULT_ALIGNMENT, GGML_F32, GGUF_MAGIC};

use crate::gguf::test_support::{
    kv_str, l_file, l_tensors, llama_err, llama_file, parse_and_open, put_u32, put_u64,
    synth_llama, synth_llama_cfg, TBuf, L_META,
};

use crate::gguf::{Gguf, MetaValue};
use crate::llm::RopeType;
use crate::quant::QKind;

/// synth_llama (head_dim = rope_dim = 4) with extra `llama.rope.*` metadata.
fn with_rope_meta(kv: &[(&str, MetaValue)]) -> Gguf {
    let mut g = Gguf::parse(synth_llama()).unwrap();
    for (k, v) in kv {
        g.metadata.insert(format!("llama.rope.{k}"), v.clone());
    }
    g
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
