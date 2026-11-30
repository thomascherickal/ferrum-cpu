use super::*;

impl TransformerNet {
    /// Export the net as an inference `Sequential` (embedding, blocks, final LayerNorm, head) from the current f32 weights, without int8 snapping.
    pub fn to_inference(&self) -> Result<Sequential> {
        let mut m = Sequential::new();
        m.push(Box::new(Embedding::new(
            self.vocab_size,
            self.context_len,
            self.embed_dim,
            self.tok_emb.data.data.clone(),
            self.pos_emb.data.data.clone(),
        )?));
        for b in &self.blocks {
            m.push(Box::new(TransformerBlock::new(
                self.context_len,
                self.num_heads,
                self.embed_dim,
                b.ln1_g.data.data.clone(),
                b.ln1_b.data.data.clone(),
                b.q_w.data.data.clone(),
                b.q_b.data.data.clone(),
                b.k_w.data.data.clone(),
                b.k_b.data.data.clone(),
                b.v_w.data.data.clone(),
                b.v_b.data.data.clone(),
                b.o_w.data.data.clone(),
                b.o_b.data.data.clone(),
                b.ln2_g.data.data.clone(),
                b.ln2_b.data.data.clone(),
                b.f1_w.data.data.clone(),
                b.f1_b.data.data.clone(),
                b.f2_w.data.data.clone(),
                b.f2_b.data.data.clone(),
            )?));
        }
        m.push(Box::new(LayerNorm::new(
            self.embed_dim,
            self.lnf_g.data.data.clone(),
            self.lnf_b.data.data.clone(),
        )?));
        // With weight tying the shipped head is the (current) transpose of the
        // token embedding; otherwise it is the independently trained head.
        let head_w_data = if self.tie_weights {
            let (vocab, embed) = (self.vocab_size, self.embed_dim);
            let mut w = vec![0.0f32; embed * vocab];
            for e in 0..embed {
                for v in 0..vocab {
                    w[e * vocab + v] = self.tok_emb.data.data[v * embed + e];
                }
            }
            w
        } else {
            self.head_w.data.data.clone()
        };
        let head = if self.tie_weights {
            Linear::tied_head
        } else {
            Linear::without_bias
        };
        m.push(Box::new(head(
            self.embed_dim,
            self.vocab_size,
            head_w_data,
        )?));
        m.push(Box::new(ActivationLayer::new(
            crate::activation::Activation::Softmax,
        )));
        Ok(m)
    }
}
