//! Serialize a LlamaModel to a GGUF file.
use crate::error::{InferError, Result};
use crate::fs_atomic::atomic_write;
use crate::gguf::{Gguf, MetaValue, GGML_F32};
use crate::gguf_write::blocks::encode_tensor;
use crate::gguf_write::builder::GgufBuilder;
use crate::gguf_write::quant::{plan_tensor_type, GgufQuant};
use crate::layer::Linear;
use crate::llm::LlamaModel;

/// Serialize a `LlamaModel` to GGUF bytes, carrying the source GGUF's metadata
/// (hyperparameters + tokenizer) forward verbatim. See module docs.
pub fn llama_gguf_bytes(model: &LlamaModel, source: &Gguf, quant: GgufQuant) -> Result<Vec<u8>> {
    let arch = source
        .architecture()
        .ok_or_else(|| InferError::Format("source GGUF missing general.architecture".into()))?
        .to_string();
    if arch != "llama" && arch != "qwen2" {
        return Err(InferError::Format(format!(
            "GGUF export supports llama/qwen2 only (source architecture = '{arch}')"
        )));
    }

    let mut b = GgufBuilder::new();

    // 1. Metadata: copy every source key verbatim, except the file-type hints we
    //    refresh to match the new target, and `general.alignment`: the builder
    //    always lays out tensor data at `DEFAULT_ALIGNMENT` (32), so carrying a
    //    source alignment (e.g. 64) forward would leave the output metadata
    //    claiming an alignment the data isn't actually packed at, and the
    //    reader would then compute every tensor offset from the wrong value
    //    (silent corruption). Dropping the key makes the reader fall back to
    //    the same default the builder used.
    for (k, v) in &source.metadata {
        if k == "general.file_type"
            || k == "general.quantization_version"
            || k == "general.alignment"
        {
            continue;
        }
        b.meta(k, v.clone());
    }
    // `general.file_type` / `general.quantization_version` are refreshed after
    // tensor emission, once we know whether the requested type was actually
    // used (block-alignment fallbacks can turn a k-quant request into F16).

    // 2. Tensors.
    let cfg = &model.cfg;
    // token_embd: Ferrum [vocab, dim] is already raw order; dims [dim, vocab].
    add_tensor(
        &mut b,
        "token_embd.weight",
        &model.tok_emb,
        cfg.model_dim, // block axis = fastest dim = model_dim
        &[cfg.model_dim as u64, cfg.vocab_size as u64],
        true,
        quant,
    );

    for (i, blk) in model.blocks.iter().enumerate() {
        let p = format!("blk.{i}");
        add_norm(
            &mut b,
            &format!("{p}.attn_norm.weight"),
            &blk.attn_norm.weight,
        );
        add_linear(&mut b, &p, "attn_q", &blk.attn.wq, source, true, quant);
        add_linear(&mut b, &p, "attn_k", &blk.attn.wk, source, true, quant);
        add_linear(&mut b, &p, "attn_v", &blk.attn.wv, source, true, quant);
        add_linear(
            &mut b,
            &p,
            "attn_output",
            &blk.attn.wo,
            source,
            false,
            quant,
        );
        add_norm(
            &mut b,
            &format!("{p}.ffn_norm.weight"),
            &blk.ffn_norm.weight,
        );
        add_linear(&mut b, &p, "ffn_gate", &blk.ffn.gate, source, false, quant);
        add_linear(&mut b, &p, "ffn_up", &blk.ffn.up, source, false, quant);
        add_linear(&mut b, &p, "ffn_down", &blk.ffn.down, source, false, quant);
    }

    add_norm(&mut b, "output_norm.weight", &model.final_norm.weight);
    // Llama 3.x RoPE frequency factors (1-D F32, never quantized). The scaling metadata
    // keys came across verbatim with the rest of the source metadata above.
    // ponytail: a linear factor changed in code (set_rope_scaling) is not written; the
    // source's keys are. Write the keys from `cfg.rope_scaling` if that use appears.
    if !cfg.rope_scaling.freq_factors.is_empty() {
        add_norm(&mut b, "rope_freqs.weight", &cfg.rope_scaling.freq_factors);
    }
    // Emit an explicit LM head only if the source had one (else tying is kept).
    if source.tensor("output.weight").is_some() {
        add_weight_2d(&mut b, "output.weight", &model.lm_head, quant);
    }

    // 3. File-type hint, decided from what was *actually* emitted: if every
    //    matrix fell back (no tensor of the requested type exists), stamping
    //    the requested ftype would mislead external tools — stamp the
    //    fallback's instead.
    let used_requested = b.tensors.iter().any(|t| t.ggml_type == quant.ggml_type());
    let effective = if used_requested {
        quant
    } else {
        GgufQuant::F16
    };
    b.meta("general.file_type", MetaValue::U32(effective.file_type()));
    b.meta("general.quantization_version", MetaValue::U32(2));

    Ok(b.into_bytes())
}

/// Write `llama_gguf_bytes` to a file (atomically — see `crate::fs_atomic`).
pub fn write_llama_gguf(
    model: &LlamaModel,
    source: &Gguf,
    quant: GgufQuant,
    path: &str,
) -> Result<()> {
    let bytes = llama_gguf_bytes(model, source, quant)?;
    atomic_write(path, &bytes)
}

/// Transpose row-major `[rows, cols]` → `[cols, rows]`.
fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// A 1-D norm weight — always F32.
fn add_norm(b: &mut GgufBuilder, name: &str, weight: &[f32]) {
    // encode_tensor(F32) is infallible for any length; unwrap is safe here.
    let bytes = encode_tensor(weight, GGML_F32).unwrap();
    b.tensor(name, &[weight.len() as u64], GGML_F32, bytes);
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

/// Emit a 2-D weight: Ferrum `[n_in, n_out]` → raw `[n_out, n_in]`, dims
/// `[n_in, n_out]`, quantized per policy.
fn add_weight_2d(b: &mut GgufBuilder, name: &str, lin: &Linear, quant: GgufQuant) {
    let (n_in, n_out) = (lin.in_features(), lin.out_features());
    let w = lin.weight_f32(); // [n_in, n_out]
    let raw = transpose(&w, n_in, n_out); // [n_out, n_in]
    add_tensor(
        b,
        name,
        &raw,
        n_in,
        &[n_in as u64, n_out as u64],
        true,
        quant,
    );
}

/// Encode `raw` (already in GGUF byte order) as a tensor of `dims`, choosing the
/// type via `plan_tensor_type` on `block_axis` (= dims[0]). `plan_tensor_type` only picks a
/// block type when `block_axis` is a multiple of its block size and every caller passes the
/// fastest dim of `raw`, so the length is always block-aligned and encoding cannot fail.
fn add_tensor(
    b: &mut GgufBuilder,
    name: &str,
    raw: &[f32],
    block_axis: usize,
    dims: &[u64],
    is_2d: bool,
    quant: GgufQuant,
) {
    let (ggml_type, fell_back) = plan_tensor_type(is_2d, block_axis, quant);
    if fell_back {
        vprintln!(
            "note: tensor '{name}' (axis {block_axis}) is not block-aligned for the chosen \
             quant; storing it as F16"
        );
    }
    // encode_tensor only fails on a ragged block length, which the plan above rules out.
    let bytes =
        encode_tensor(raw, ggml_type).expect("plan_tensor_type guarantees a block-aligned length");
    b.tensor(name, dims, ggml_type, bytes);
}

#[cfg(test)]
mod tests;
