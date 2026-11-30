use super::*;

pub(in super::super) fn gpt2_from(r: &GgufIn) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    let k = |s: &str| r.usize(&format!("gpt2.{s}"));
    let (ctx, d, n_layer) = (
        k("context_length")?,
        k("embedding_length")?,
        k("block_count")?,
    );
    let (ff, heads) = (k("feed_forward_length")?, k("attention.head_count")?);
    // llama.cpp requires the key; Ferrum's LayerNorm is fixed at 1e-5.
    let eps = r.f32("gpt2.attention.layer_norm_epsilon")?;
    if (eps - LN_EPS).abs() > 1e-9 {
        return Err(bad(format!(
            "gpt2.attention.layer_norm_epsilon is {eps}; Ferrum's LayerNorm uses {LN_EPS}"
        )));
    }
    let string = |v: &MetaValue| v.as_str().map(String::from);
    let tokens = r.array("tokenizer.ggml.tokens", string)?;
    let merges = r.array("tokenizer.ggml.merges", string)?;
    let types = r.array("tokenizer.ggml.token_type", |v| match v {
        MetaValue::I32(x) => Some(*x),
        _ => None,
    })?;
    let (tok, perm) = ferrum_vocab(&tokens, &merges, &types)?;
    let v = perm.len();

    let tok_rows = permute_rows(&r.rows("token_embd.weight", v, d)?, &perm, d);
    // No `output.weight`: the head is the token embedding (weight tying).
    let tied = r.0.tensor("output.weight").is_none();
    let head_rows = if tied {
        tok_rows.clone()
    } else {
        permute_rows(&r.rows("output.weight", v, d)?, &perm, d)
    };
    let pos = r.rows("position_embd.weight", ctx, d)?;
    let mut model = Sequential::new().with(Box::new(Embedding::new(v, ctx, d, tok_rows, pos)?));
    for i in 0..n_layer {
        let n = |s: &str| format!("blk.{i}.{s}");
        let qkv = r.rows(&n("attn_qkv.weight"), mul_dims(3, d)?, d)?;
        let qkv_b = r.vec(&n("attn_qkv.bias"), 3 * d)?;
        // GGML rows Q, then K, then V; each block of d rows is [out, in].
        let proj = |j: usize| {
            let w = &qkv[j * d * d..(j + 1) * d * d];
            Linear::new(
                d,
                d,
                transpose_2d(w, d, d),
                qkv_b[j * d..(j + 1) * d].to_vec(),
            )
        };
        model.push(Box::new(TransformerBlock::from_parts(
            ctx,
            heads,
            d,
            r.layernorm(&n("attn_norm.weight"), &n("attn_norm.bias"), d)?,
            proj(0)?,
            proj(1)?,
            proj(2)?,
            r.linear(&n("attn_output.weight"), &n("attn_output.bias"), d, d)?,
            r.layernorm(&n("ffn_norm.weight"), &n("ffn_norm.bias"), d)?,
            r.linear(&n("ffn_up.weight"), &n("ffn_up.bias"), d, ff)?,
            r.linear(&n("ffn_down.weight"), &n("ffn_down.bias"), ff, d)?,
        )?));
    }
    model.push(Box::new(r.layernorm(
        "output_norm.weight",
        "output_norm.bias",
        d,
    )?));
    let head_w = transpose_2d(&head_rows, v, d);
    model.push(Box::new(if tied {
        Linear::tied_head(d, v, head_w)?
    } else {
        Linear::without_bias(d, v, head_w)?
    }));
    model.push(Box::new(ActivationLayer::new(Activation::Softmax)));

    let mut meta = match r.0.meta("ferrum.metadata").and_then(MetaValue::as_str) {
        Some(json) => ModelMetadata::from_json(json)?,
        // A foreign GPT-2 file: rebuild what Ferrum's trainer would record.
        None => ModelMetadata {
            dataset_name: r.str("general.name").unwrap_or("gpt2").into(),
            task: TaskType::TransformerSLM,
            feature_names: (0..ctx).map(|i| format!("c_{i}")).collect(),
            feature_ranges: vec![[0.0, v as f32]; ctx],
            class_names: vec![],
            target_name: "next_char".into(),
            target_range: [0.0, v as f32],
            input_dim: ctx,
            output_dim: v,
            tokenizer_state: String::new(),
        },
    };
    meta.tokenizer_state = tok.encode_state();
    Ok((model, r.normalizer()?, meta))
}
