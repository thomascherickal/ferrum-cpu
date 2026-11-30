use super::*;

impl GgufOut {
    pub(in super::super) fn generic(&mut self, model: &Sequential) -> Result<()> {
        self.u32("ferrum.layer_count", model.len());
        for (i, layer) in model.layers().iter().enumerate() {
            let k = |s: &str| format!("ferrum.layer.{i}.{s}");
            let t = |s: &str| format!("l{i}.{s}");
            let any = layer.as_any();
            let ty = if let Some(lin) = any.downcast_ref::<Linear>() {
                let (a, b) = (lin.in_features(), lin.out_features());
                self.u32(&k("in"), a);
                self.u32(&k("out"), b);
                self.matrix(&t("weight"), &lin.weight_f32(), a, b);
                self.vec(&t("bias"), &lin.bias.data);
                "linear"
            } else if let Some(act) = any.downcast_ref::<ActivationLayer>() {
                self.u32(&k("kind"), act.kind.tag() as usize);
                "activation"
            } else if any.downcast_ref::<Flatten>().is_some() {
                "flatten"
            } else if let Some(emb) = any.downcast_ref::<Embedding>() {
                let (v, s, d) = (emb.vocab_size(), emb.max_seq_len(), emb.embedding_dim());
                self.u32(&k("vocab"), v);
                self.u32(&k("seq"), s);
                self.u32(&k("dim"), d);
                self.rows(&t("token"), &emb.token_weight.data, v, d);
                self.f32(&t("pos"), &[d, s], &emb.pos_weight.data);
                "embedding"
            } else if let Some(ln) = any.downcast_ref::<LayerNorm>() {
                self.u32(&k("dim"), ln.dim());
                self.vec(&t("gamma"), &ln.gamma.data);
                self.vec(&t("beta"), &ln.beta.data);
                "layernorm"
            } else if let Some(tb) = any.downcast_ref::<TransformerBlock>() {
                let (c, h) = (tb.embedding_dim(), tb.hidden_dim());
                self.u32(&k("context"), tb.context_len());
                self.u32(&k("heads"), tb.num_heads());
                self.u32(&k("dim"), c);
                self.u32(&k("hidden"), h);
                let lins = [
                    ("q", &tb.q_proj, c, c),
                    ("k", &tb.k_proj, c, c),
                    ("v", &tb.v_proj, c, c),
                    ("out", &tb.out_proj, c, c),
                    ("ffn1", &tb.ffn1, c, h),
                    ("ffn2", &tb.ffn2, h, c),
                ];
                for (p, ln) in [("ln1", &tb.ln1), ("ln2", &tb.ln2)] {
                    self.vec(&t(&format!("{p}.gamma")), &ln.gamma.data);
                    self.vec(&t(&format!("{p}.beta")), &ln.beta.data);
                }
                for (p, lin, a, b) in lins {
                    self.matrix(&t(&format!("{p}.weight")), &lin.weight_f32(), a, b);
                    self.vec(&t(&format!("{p}.bias")), &lin.bias.data);
                }
                "transformer_block"
            } else {
                return Err(bad(format!("unknown layer type: {}", layer.name())));
            };
            self.str(&k("type"), ty);
        }
        Ok(())
    }
}
