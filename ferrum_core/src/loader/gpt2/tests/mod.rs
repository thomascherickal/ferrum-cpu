use crate::activation::Activation;
use crate::gguf::{MetaValue, GGML_F32, GGML_Q8_0};
use crate::gguf_write::size_label;
use crate::layer::{ActivationLayer, Embedding, LayerNorm, Linear, TransformerBlock};
use crate::loader::decode::from_gguf;
use crate::loader::encode::to_gguf;
use crate::loader::info::gguf_quant;

use crate::loader::test_support::{
    arch, block, bpe_layers, bpe_parts, empty_norm, fwd, load_err, parse, rebuild, seq, vals,
    LayerEdit, Layers,
};

use crate::loader::QPrec;
use crate::meta::{ModelMetadata, TaskType};
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;

/// Load `bytes` as a GPT-2 GGUF and greedily continue `prompt` by `chars` characters.
fn greedy_continuation(bytes: &[u8], prompt: &str, chars: usize) -> String {
    let (m, _, meta) = from_gguf(bytes).unwrap();
    let slm = GenerativeSLM::new(m, empty_norm(), meta);
    let greedy = crate::slm::SamplingParams {
        top_k: 1,
        ..crate::slm::SamplingParams::with_temperature(1.0)
    };
    slm.generate_continuation_with(prompt, chars, &greedy, &mut crate::rng::Rng::new(0))
        .unwrap()
}

/// Load the GPT-2 GGUF at `path` and check that greedy continuation of `prompt` is `want`.
fn check_foreign(path: &str, prompt: &str, want: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let got = greedy_continuation(&bytes, prompt, want.chars().count());
    if got == want {
        Ok(())
    } else {
        Err(format!("{path}: got {got:?}, want {want:?}"))
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
