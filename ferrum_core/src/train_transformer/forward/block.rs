//! One block of the caching training forward, and its inverted FFN dropout.

use crate::error::Result;
use crate::ops;
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::train_transformer::block::{BlockCache, BlockT};
use crate::train_transformer::kernels::{attn_fwd, linear_fwd, ln_fwd};
use crate::train_transformer::TransformerNet;

impl TransformerNet {
    /// Forward one block on `x_in` ([B·T, C], `batch` sequences of `t` tokens): the block's
    /// output and the activation cache `backward` needs.
    pub(super) fn block_fwd(
        &self,
        blk: &BlockT,
        x_in: Tensor,
        (batch, t): (usize, usize),
        dropout: f32,
        drng: &mut Rng,
    ) -> Result<(Tensor, BlockCache)> {
        let (norm1, xhat1, inv_std1) = ln_fwd(&x_in, &blk.ln1_g.data, &blk.ln1_b.data)?;
        let q = linear_fwd(&norm1, &blk.q_w.data, &blk.q_b.data)?;
        let k = linear_fwd(&norm1, &blk.k_w.data, &blk.k_b.data)?;
        let v = linear_fwd(&norm1, &blk.v_w.data, &blk.v_b.data)?;
        let (concat, probs) = attn_fwd(&q, &k, &v, batch, t, self.num_heads)?;
        let proj = linear_fwd(&concat, &blk.o_w.data, &blk.o_b.data)?;
        let x_attn = ops::add(&x_in, &proj)?;
        let (norm2, xhat2, inv_std2) = ln_fwd(&x_attn, &blk.ln2_g.data, &blk.ln2_b.data)?;
        let h_pre = linear_fwd(&norm2, &blk.f1_w.data, &blk.f1_b.data)?;
        let h_act = h_pre.map(crate::activation::gelu);
        let (h_ffn, ffn_dropout) = ffn_dropout(h_act, dropout, drng)?;
        let ff2 = linear_fwd(&h_ffn, &blk.f2_w.data, &blk.f2_b.data)?;
        let out = ops::add(&x_attn, &ff2)?;
        let cache = BlockCache {
            xhat1,
            inv_std1,
            norm1,
            q,
            k,
            v,
            probs,
            concat,
            xhat2,
            inv_std2,
            norm2,
            h_pre,
            h_act: h_ffn,
            ffn_dropout,
        };
        Ok((out, cache))
    }
}

/// Inverted FFN dropout: zero each hidden unit with prob `dropout`, scale survivors by
/// 1/(1-dropout) so the expectation is unchanged and inference needs no rescaling. Returns the
/// masked activations and the mask, or the input and `None` when `dropout` is 0.
fn ffn_dropout(h_act: Tensor, dropout: f32, drng: &mut Rng) -> Result<(Tensor, Option<Vec<f32>>)> {
    if dropout > 0.0 {
        let scale = 1.0 / (1.0 - dropout);
        let mask: Vec<f32> = (0..h_act.data.len())
            .map(|_| {
                if drng.next_f32() < dropout {
                    0.0
                } else {
                    scale
                }
            })
            .collect();
        let dropped: Vec<f32> = h_act.data.iter().zip(&mask).map(|(&h, &m)| h * m).collect();
        Ok((Tensor::new(h_act.shape.clone(), dropped)?, Some(mask)))
    } else {
        Ok((h_act, None))
    }
}
