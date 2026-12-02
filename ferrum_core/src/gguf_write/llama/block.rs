//! One transformer block's tensors: norms and projections (+ q/k/v biases).
use super::tensors::{add_norm, add_weight_2d};
use crate::gguf::{Gguf, GGML_F32};
use crate::gguf_write::blocks::encode_tensor;
use crate::gguf_write::builder::GgufBuilder;
use crate::gguf_write::quant::GgufQuant;
use crate::layer::Linear;
use crate::llm::LlamaBlock;

/// Emit block `i`'s tensors under the `blk.{i}` prefix.
pub(super) fn add_block(
    b: &mut GgufBuilder,
    i: usize,
    blk: &LlamaBlock,
    source: &Gguf,
    quant: GgufQuant,
) {
    let p = format!("blk.{i}");
    add_norm(b, &format!("{p}.attn_norm.weight"), &blk.attn_norm.weight);
    add_linear(b, &p, "attn_q", &blk.attn.wq, source, true, quant);
    add_linear(b, &p, "attn_k", &blk.attn.wk, source, true, quant);
    add_linear(b, &p, "attn_v", &blk.attn.wv, source, true, quant);
    add_linear(b, &p, "attn_output", &blk.attn.wo, source, false, quant);
    add_norm(b, &format!("{p}.ffn_norm.weight"), &blk.ffn_norm.weight);
    add_linear(b, &p, "ffn_gate", &blk.ffn.gate, source, false, quant);
    add_linear(b, &p, "ffn_up", &blk.ffn.up, source, false, quant);
    add_linear(b, &p, "ffn_down", &blk.ffn.down, source, false, quant);
}

/// A projection weight (+ optional bias) named `{prefix}.{stem}.weight`.
///
/// `can_have_bias` must be `true` only for `attn_q`/`attn_k`/`attn_v`: those are
/// the only stems [`crate::gguf::Gguf::load_llama_prec`] ever loads a bias for
/// (it passes `bias_name: None` when building the `attn_output`/`ffn_*`
/// `Linear`s). For those stems `lin.bias.data` is therefore always a zero-filled
/// placeholder, not source data — emitting it would silently synthesize a bogus
/// all-zeros bias tensor, so callers for those stems must pass `false`.
fn add_linear(
    b: &mut GgufBuilder,
    prefix: &str,
    stem: &str,
    lin: &Linear,
    source: &Gguf,
    can_have_bias: bool,
    quant: GgufQuant,
) {
    let wname = format!("{prefix}.{stem}.weight");
    add_weight_2d(b, &wname, lin, quant);
    // Emit the bias only if this stem can carry one *and* the source had it.
    if can_have_bias {
        let bname = format!("{prefix}.{stem}.bias");
        if source.tensor(&bname).is_some() {
            let bias = &lin.bias.data;
            let bytes = encode_tensor(bias, GGML_F32).unwrap();
            b.tensor(&bname, &[bias.len() as u64], GGML_F32, bytes);
        }
    }
}
