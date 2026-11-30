use super::*;

pub(in super::super) fn generic_from(
    r: &GgufIn,
) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    let format = r.usize("ferrum.format")?;
    if format != 1 {
        return Err(bad(format!("unsupported ferrum.format {format} (need 1)")));
    }
    let meta = ModelMetadata::from_json(r.str("ferrum.metadata")?)?;
    let mut model = Sequential::new();
    for i in 0..r.usize("ferrum.layer_count")? {
        let k = |s: &str| r.usize(&format!("ferrum.layer.{i}.{s}"));
        let t = |s: &str| format!("l{i}.{s}");
        let layer: Box<dyn Layer> = match r.str(&format!("ferrum.layer.{i}.type"))? {
            "linear" => {
                let (a, b) = (k("in")?, k("out")?);
                Box::new(r.linear(&t("weight"), &t("bias"), a, b)?)
            }
            "activation" => {
                let tag = k("kind")?;
                let act = u8::try_from(tag)
                    .ok()
                    .and_then(Activation::from_tag)
                    .ok_or_else(|| bad(format!("bad activation kind {tag}")))?;
                Box::new(ActivationLayer::new(act))
            }
            "flatten" => Box::new(Flatten::new()),
            "embedding" => {
                let (v, s, d) = (k("vocab")?, k("seq")?, k("dim")?);
                let token = r.rows(&t("token"), v, d)?;
                Box::new(Embedding::new(v, s, d, token, r.rows(&t("pos"), s, d)?)?)
            }
            "layernorm" => Box::new(r.layernorm(&t("gamma"), &t("beta"), k("dim")?)?),
            "transformer_block" => {
                let (ctx, heads, c, h) = (k("context")?, k("heads")?, k("dim")?, k("hidden")?);
                // No tensor carries a block's context, yet it sizes the KV cache
                // (2 · ctx · dim floats): bound ctx · dim by the file. A real
                // model's F32 [dim, ctx] position table alone takes 4 · ctx · dim
                // bytes, so valid files pass.
                bounded(mul_dims(ctx, c)?, r.0.file_len(), "block context × dim")?;
                let lin = |p: &str, a: usize, b: usize| {
                    r.linear(&t(&format!("{p}.weight")), &t(&format!("{p}.bias")), a, b)
                };
                let ln =
                    |p: &str| r.layernorm(&t(&format!("{p}.gamma")), &t(&format!("{p}.beta")), c);
                Box::new(TransformerBlock::from_parts(
                    ctx,
                    heads,
                    c,
                    ln("ln1")?,
                    lin("q", c, c)?,
                    lin("k", c, c)?,
                    lin("v", c, c)?,
                    lin("out", c, c)?,
                    ln("ln2")?,
                    lin("ffn1", c, h)?,
                    lin("ffn2", h, c)?,
                )?)
            }
            other => return Err(bad(format!("unknown layer type '{other}'"))),
        };
        model.push(layer);
    }
    Ok((model, r.normalizer()?, meta))
}
