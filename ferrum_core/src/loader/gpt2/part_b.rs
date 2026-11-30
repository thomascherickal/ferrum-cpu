use super::*;

impl GgufOut {
    pub(in super::super) fn gpt2(&mut self, p: &Gpt2Parts, meta: &ModelMetadata) -> Result<()> {
        let tok = ByteBpeTokenizer::from_state(&meta.tokenizer_state)?;
        let (v, d, ctx) = (
            p.emb.vocab_size(),
            p.emb.embedding_dim(),
            p.emb.max_seq_len(),
        );
        if tok.vocab_size() != v {
            return Err(bad(format!(
                "tokenizer has {} tokens but the model vocab is {v}",
                tok.vocab_size()
            )));
        }
        let b0 = p.blocks[0];
        for (k, x) in [
            ("context_length", ctx),
            ("embedding_length", d),
            ("block_count", p.blocks.len()),
            ("feed_forward_length", b0.hidden_dim()),
            ("attention.head_count", b0.num_heads()),
        ] {
            self.u32(&format!("gpt2.{k}"), x);
        }
        self.b
            .meta("gpt2.attention.layer_norm_epsilon", MetaValue::F32(LN_EPS));
        self.str("tokenizer.ggml.model", "gpt2");
        self.str("tokenizer.ggml.pre", "gpt-2");
        let strings =
            |v: Vec<String>| MetaValue::Array(v.into_iter().map(MetaValue::String).collect());
        self.b
            .meta("tokenizer.ggml.tokens", strings(tok.gguf_tokens()));
        self.b
            .meta("tokenizer.ggml.merges", strings(tok.gguf_merges()));
        self.b.meta(
            "tokenizer.ggml.token_type",
            NumArray::I32(tok.gguf_token_types()).into_meta(),
        );
        // Without these ids llama.cpp defaults bos/eos to token 11, so refuse.
        let eos = tok.eos_id().ok_or_else(|| {
            bad(format!(
                "the tokenizer has no {} token; llama.cpp would default eos to token 11. \
                 Add it with add_special_token before exporting",
                crate::tokenizer::TOK_EOS
            ))
        })?;
        self.u32("tokenizer.ggml.bos_token_id", eos);
        self.u32("tokenizer.ggml.eos_token_id", eos);
        self.b
            .meta("tokenizer.ggml.add_bos_token", MetaValue::Bool(false));
        self.b
            .meta("tokenizer.ggml.add_eos_token", MetaValue::Bool(false));

        let tok_rows = &p.emb.token_weight.data;
        self.rows("token_embd.weight", tok_rows, v, d);
        self.f32("position_embd.weight", &[d, ctx], &p.emb.pos_weight.data);
        for (i, b) in p.blocks.iter().enumerate() {
            let n = |s: &str| format!("blk.{i}.{s}");
            let (q, k, vp) = (&b.q_proj, &b.k_proj, &b.v_proj);
            self.vec(&n("attn_norm.weight"), &b.ln1.gamma.data);
            self.vec(&n("attn_norm.bias"), &b.ln1.beta.data);
            let qkv: Vec<f32> = [q, k, vp]
                .iter()
                .flat_map(|l| transpose_2d(&l.weight_f32(), d, d))
                .collect();
            self.rows(&n("attn_qkv.weight"), &qkv, 3 * d, d);
            let qkv_b = [&q.bias.data[..], &k.bias.data, &vp.bias.data].concat();
            self.vec(&n("attn_qkv.bias"), &qkv_b);
            self.matrix(&n("attn_output.weight"), &b.out_proj.weight_f32(), d, d);
            self.vec(&n("attn_output.bias"), &b.out_proj.bias.data);
            self.vec(&n("ffn_norm.weight"), &b.ln2.gamma.data);
            self.vec(&n("ffn_norm.bias"), &b.ln2.beta.data);
            let h = b.hidden_dim();
            self.matrix(&n("ffn_up.weight"), &b.ffn1.weight_f32(), d, h);
            self.vec(&n("ffn_up.bias"), &b.ffn1.bias.data);
            self.matrix(&n("ffn_down.weight"), &b.ffn2.weight_f32(), h, d);
            self.vec(&n("ffn_down.bias"), &b.ffn2.bias.data);
        }
        self.vec("output_norm.weight", &p.lnf.gamma.data);
        self.vec("output_norm.bias", &p.lnf.beta.data);
        // Tied head: omitted, llama.cpp falls back to token_embd.
        let head = transpose_2d(&p.head.weight_f32(), d, v);
        if head != *tok_rows {
            self.rows("output.weight", &head, v, d);
        }
        Ok(())
    }
}
