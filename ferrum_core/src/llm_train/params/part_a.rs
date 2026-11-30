use super::*;

/// A bias is a trainable parameter only if the layer really has one. A
/// placeholder (the source GGUF had no such tensor) is a zero-length slot: the
/// slot keeps its index, so the parameter layout is stable, but nothing is
/// trained or stored, and the trained model stays exactly what the original
/// architecture (and `export-gguf`) can represent.
pub(super) fn bias_ref(l: &Linear) -> &[f32] {
    if l.has_bias() {
        &l.bias.data
    } else {
        &[]
    }
}

/// The weight and (if real) bias slots of `l`, as disjoint mutable borrows.
/// `tied` empties the weight slot too (the tied LM head, see
/// [`LlamaModel::tied_head`]): it is derived from `tok_emb`, not trained.
pub(super) fn wb_mut(l: &mut Linear, tied: bool) -> [&mut [f32]; 2] {
    let real = l.has_bias();
    let Linear { weight, bias, .. } = l;
    [
        if tied { &mut [] } else { &mut weight.data },
        if real { &mut bias.data } else { &mut [] },
    ]
}

/// Training (and applying a checkpoint's f32 masters) needs f32 projections:
/// errors naming the first quantized one.
pub(in super::super) fn ensure_f32_weights(model: &LlamaModel) -> Result<()> {
    for (i, b) in model.blocks.iter().enumerate() {
        for (name, lin) in [
            ("attn_q", &b.attn.wq),
            ("attn_k", &b.attn.wk),
            ("attn_v", &b.attn.wv),
            ("attn_output", &b.attn.wo),
            ("ffn_gate", &b.ffn.gate),
            ("ffn_up", &b.ffn.up),
            ("ffn_down", &b.ffn.down),
        ] {
            if lin.qweight().is_some() {
                return Err(InferError::DimMismatch(format!(
                    "block {i} {name} is quantized; training needs f32 weights \
                     (load with load_llama_prec(None))"
                )));
            }
        }
    }
    if model.lm_head.qweight().is_some() {
        return Err(InferError::DimMismatch(
            "lm_head is quantized; training needs f32 weights".into(),
        ));
    }
    Ok(())
}

/// `(rows, is_matrix)` per parameter in canonical order. `rows` is the number of
/// per-channel quantization groups (used by QAT); `is_matrix` flags the 2-D
/// weight matrices that decoupled weight decay applies to.
pub(in super::super) fn param_meta(model: &LlamaModel) -> Vec<(usize, bool)> {
    let dim = model.cfg.model_dim;
    let mut v: Vec<(usize, bool)> = vec![(model.tok_emb.len() / dim, true)]; // tok_emb [vocab, dim]
    for b in &model.blocks {
        v.push((1, false)); // attn_norm
        v.push((b.attn.wq.in_features(), true));
        v.push((1, false));
        v.push((b.attn.wk.in_features(), true));
        v.push((1, false));
        v.push((b.attn.wv.in_features(), true));
        v.push((1, false));
        v.push((b.attn.wo.in_features(), true));
        v.push((1, false));
        v.push((1, false)); // ffn_norm
        v.push((b.ffn.gate.in_features(), true));
        v.push((1, false));
        v.push((b.ffn.up.in_features(), true));
        v.push((1, false));
        v.push((b.ffn.down.in_features(), true));
        v.push((1, false));
    }
    v.push((1, false)); // final_norm
    v.push((model.lm_head.in_features(), true));
    v.push((1, false));
    v
}
