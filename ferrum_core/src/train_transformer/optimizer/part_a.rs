use super::*;

impl TransformerNet {
    /// Rescale all gradients so their global L2 norm is at most `max_norm`,
    /// returning the pre-clip norm. Operates on the gradients currently held in
    /// every parameter (i.e. after [`TransformerNet::backward`]). Exposed for
    /// callers driving their own training loop; the built-in epoch helpers call
    /// it automatically when [`TransformerNet::set_grad_clip`] is set.
    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f32 {
        let mut grads = self.grad_tensors_mut();
        crate::optim::clip_grad_norm(&mut grads, max_norm)
    }

    /// Every `Param` (weights + Adam moments), in canonical order. Used by the
    /// checkpoint codec (T6).
    pub(in super::super) fn params_all(&self) -> Vec<&Param> {
        let mut v: Vec<&Param> = vec![&self.tok_emb, &self.pos_emb];
        for b in &self.blocks {
            v.extend(b.params());
        }
        v.push(&self.lnf_g);
        v.push(&self.lnf_b);
        v.push(&self.head_w);
        v
    }

    pub(in super::super) fn params_mut_all(&mut self) -> Vec<&mut Param> {
        let mut v: Vec<&mut Param> = vec![&mut self.tok_emb, &mut self.pos_emb];
        for b in &mut self.blocks {
            v.extend(b.params_mut());
        }
        v.push(&mut self.lnf_g);
        v.push(&mut self.lnf_b);
        v.push(&mut self.head_w);
        v
    }

    /// Every parameter tensor, in a fixed order (used by the QAT snapshot /
    /// fake-quantize / restore cycle).
    pub(in super::super) fn param_tensors_mut(&mut self) -> Vec<&mut Tensor> {
        let mut v: Vec<&mut Tensor> = vec![&mut self.tok_emb.data, &mut self.pos_emb.data];
        for b in &mut self.blocks {
            for p in b.params_mut() {
                v.push(&mut p.data);
            }
        }
        v.push(&mut self.lnf_g.data);
        v.push(&mut self.lnf_b.data);
        v.push(&mut self.head_w.data);
        v
    }

    /// Every gradient tensor, in the same fixed order as
    /// [`TransformerNet::param_tensors_mut`]. Used to reduce per-shard
    /// gradients in [`train_transformer_epoch_threaded`].
    pub(in super::super) fn grad_tensors_mut(&mut self) -> Vec<&mut Tensor> {
        let mut v: Vec<&mut Tensor> = vec![&mut self.tok_emb.grad, &mut self.pos_emb.grad];
        for b in &mut self.blocks {
            v.push(&mut b.ln1_g.grad);
            v.push(&mut b.ln1_b.grad);
            v.push(&mut b.q_w.grad);
            v.push(&mut b.q_b.grad);
            v.push(&mut b.k_w.grad);
            v.push(&mut b.k_b.grad);
            v.push(&mut b.v_w.grad);
            v.push(&mut b.v_b.grad);
            v.push(&mut b.o_w.grad);
            v.push(&mut b.o_b.grad);
            v.push(&mut b.ln2_g.grad);
            v.push(&mut b.ln2_b.grad);
            v.push(&mut b.f1_w.grad);
            v.push(&mut b.f1_b.grad);
            v.push(&mut b.f2_w.grad);
            v.push(&mut b.f2_b.grad);
        }
        v.push(&mut self.lnf_g.grad);
        v.push(&mut self.lnf_b.grad);
        v.push(&mut self.head_w.grad);
        v
    }

    /// Zero every parameter's gradient.
    pub fn zero_grad(&mut self) {
        self.tok_emb.zero_grad();
        self.pos_emb.zero_grad();
        for b in &mut self.blocks {
            for p in b.params_mut() {
                p.zero_grad();
            }
        }
        self.lnf_g.zero_grad();
        self.lnf_b.zero_grad();
        self.head_w.zero_grad();
    }
}
