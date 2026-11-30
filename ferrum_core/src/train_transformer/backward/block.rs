//! One block of the backward pass (the mirror of `forward::block`).

use crate::error::Result;
use crate::ops;
use crate::tensor::Tensor;
use crate::train_transformer::block::{BlockCache, BlockGrads, BlockT};
use crate::train_transformer::kernels::{attn_bwd, linear_bwd, ln_bwd};
use crate::train_transformer::TransformerNet;

impl TransformerNet {
    /// Backprop the block output gradient `d_out` through one block (`batch` sequences of `t`
    /// tokens): the gradient into the block's input and the block's parameter gradients.
    pub(super) fn block_bwd(
        &self,
        blk: &BlockT,
        bc: &BlockCache,
        d_out: Tensor,
        (batch, t): (usize, usize),
    ) -> Result<(Tensor, BlockGrads)> {
        // out = x_attn + ffn2(gelu(ffn1(norm2)))
        let (g_f2_w, g_f2_b, dh) = linear_bwd(&bc.h_act, &blk.f2_w.data, &d_out)?;
        // Backward through (optional) dropout then GELU. The dropout
        // mask×scale carries the inverted-dropout scaling into the gradient.
        let dh_pre = Tensor::new(
            dh.shape.clone(),
            match &bc.ffn_dropout {
                Some(mask) => dh
                    .data
                    .iter()
                    .zip(&bc.h_pre.data)
                    .zip(mask)
                    .map(|((&g, &h), &m)| g * m * crate::activation::gelu_grad(h))
                    .collect(),
                None => dh
                    .data
                    .iter()
                    .zip(&bc.h_pre.data)
                    .map(|(&g, &h)| g * crate::activation::gelu_grad(h))
                    .collect(),
            },
        )
        .expect("same element count as dh");
        let (g_f1_w, g_f1_b, d_norm2) = linear_bwd(&bc.norm2, &blk.f1_w.data, &dh_pre)?;
        let (d_xattn_ln, g_ln2_g, g_ln2_b) =
            ln_bwd(&d_norm2, &bc.xhat2, &bc.inv_std2, &blk.ln2_g.data)?;
        // residual 2: gradient flows both into the FFN branch and straight through
        let d_xattn = ops::add(&d_out, &d_xattn_ln)?;

        // x_attn = x + out_proj(concat)
        let (g_o_w, g_o_b, d_concat) = linear_bwd(&bc.concat, &blk.o_w.data, &d_xattn)?;
        let heads = self.num_heads;
        let (dq, dk, dv) = attn_bwd(&d_concat, &bc.q, &bc.k, &bc.v, &bc.probs, batch, t, heads)?;
        let (g_q_w, g_q_b, d_n1a) = linear_bwd(&bc.norm1, &blk.q_w.data, &dq)?;
        let (g_k_w, g_k_b, d_n1b) = linear_bwd(&bc.norm1, &blk.k_w.data, &dk)?;
        let (g_v_w, g_v_b, d_n1c) = linear_bwd(&bc.norm1, &blk.v_w.data, &dv)?;
        let d_norm1 = ops::add(&ops::add(&d_n1a, &d_n1b)?, &d_n1c)?;
        let (d_x_ln, g_ln1_g, g_ln1_b) =
            ln_bwd(&d_norm1, &bc.xhat1, &bc.inv_std1, &blk.ln1_g.data)?;
        // residual 1
        let dx = ops::add(&d_xattn, &d_x_ln)?;
        let grads = BlockGrads {
            ln1_g: g_ln1_g,
            ln1_b: g_ln1_b,
            q_w: g_q_w,
            q_b: g_q_b,
            k_w: g_k_w,
            k_b: g_k_b,
            v_w: g_v_w,
            v_b: g_v_b,
            o_w: g_o_w,
            o_b: g_o_b,
            ln2_g: g_ln2_g,
            ln2_b: g_ln2_b,
            f1_w: g_f1_w,
            f1_b: g_f1_b,
            f2_w: g_f2_w,
            f2_b: g_f2_b,
        };
        Ok((dx, grads))
    }
}
