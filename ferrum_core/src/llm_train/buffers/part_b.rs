use super::*;

impl Buffers {
    pub(in super::super) fn zeros(model: &LlamaModel) -> Self {
        let blocks = model
            .blocks
            .iter()
            .map(|b| BlockBuf {
                attn_norm: vec![0.0; b.attn_norm.weight.len()],
                wq: LinBuf::zeros(&b.attn.wq),
                wk: LinBuf::zeros(&b.attn.wk),
                wv: LinBuf::zeros(&b.attn.wv),
                wo: LinBuf::zeros(&b.attn.wo),
                ffn_norm: vec![0.0; b.ffn_norm.weight.len()],
                gate: LinBuf::zeros(&b.ffn.gate),
                up: LinBuf::zeros(&b.ffn.up),
                down: LinBuf::zeros(&b.ffn.down),
            })
            .collect();
        Self {
            tok_emb: vec![0.0; model.tok_emb.len()],
            blocks,
            final_norm: vec![0.0; model.final_norm.weight.len()],
            lm_head: {
                let mut h = LinBuf::zeros(&model.lm_head);
                if model.tied_head {
                    h.w = Vec::new(); // its gradient folds into tok_emb
                }
                h
            },
        }
    }

    pub(in super::super) fn clear(&mut self) {
        self.tok_emb.iter_mut().for_each(|x| *x = 0.0);
        self.final_norm.iter_mut().for_each(|x| *x = 0.0);
        self.lm_head.clear();
        for b in &mut self.blocks {
            b.attn_norm.iter_mut().for_each(|x| *x = 0.0);
            b.ffn_norm.iter_mut().for_each(|x| *x = 0.0);
            for g in [
                &mut b.wq,
                &mut b.wk,
                &mut b.wv,
                &mut b.wo,
                &mut b.gate,
                &mut b.up,
                &mut b.down,
            ] {
                g.clear();
            }
        }
    }

    /// Flat view of every buffer in canonical order (matches [`param_data_ref`]).
    pub(in super::super) fn slices(&self) -> Vec<&[f32]> {
        let mut v: Vec<&[f32]> = vec![&self.tok_emb];
        for b in &self.blocks {
            v.push(&b.attn_norm);
            v.push(&b.wq.w);
            v.push(&b.wq.b);
            v.push(&b.wk.w);
            v.push(&b.wk.b);
            v.push(&b.wv.w);
            v.push(&b.wv.b);
            v.push(&b.wo.w);
            v.push(&b.wo.b);
            v.push(&b.ffn_norm);
            v.push(&b.gate.w);
            v.push(&b.gate.b);
            v.push(&b.up.w);
            v.push(&b.up.b);
            v.push(&b.down.w);
            v.push(&b.down.b);
        }
        v.push(&self.final_norm);
        v.push(&self.lm_head.w);
        v.push(&self.lm_head.b);
        v
    }
}
