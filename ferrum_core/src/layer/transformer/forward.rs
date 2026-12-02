//! The full-sequence forward pass: the `Layer` impl of the block.
use super::trace::trace_qkv;
use super::TransformerBlock;
use crate::error::Result;
use crate::layer::Layer;
use crate::tensor::Tensor;
use crate::verbose;
use std::any::Any;

impl Layer for TransformerBlock {
    fn num_params(&self) -> usize {
        [
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.out_proj,
            &self.ffn1,
            &self.ffn2,
        ]
        .iter()
        .map(|l| l.num_params())
        .sum::<usize>()
            + self.ln1.num_params()
            + self.ln2.num_params()
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let (m, c, b, t) = self.check_input(input)?;

        // ── 1. LayerNorm 1 ───────────────────────────────────────────────────────
        vprintln!("[layer::TransformerBlock::forward]   ┌─ LayerNorm1");
        let norm1 = self.ln1.forward(input)?;
        if verbose::is_verbose() {
            let (vmin, vmax, vmean) = verbose::stats(&norm1.data);
            vprintln!("[layer::TransformerBlock::forward]   │  LN1 output: min={:.6}, max={:.6}, mean={:.6}", vmin, vmax, vmean);
            verbose::check_nan_inf(&norm1.data, "TransformerBlock LN1");
        }

        // ── 2. Q, K, V Projections ────────────────────────────────────────────────
        vprintln!("[layer::TransformerBlock::forward]   ├─ Q/K/V projections");
        let q = self.q_proj.forward(&norm1)?;
        let k = self.k_proj.forward(&norm1)?;
        let v = self.v_proj.forward(&norm1)?;
        trace_qkv(&q, &k, &v);

        let attn_out = self.attention(&q, &k, &v, (m, c, b, t));

        let attn_out_tensor = Tensor::matrix(m, c, attn_out)?;
        vprintln!("[layer::TransformerBlock::forward]   ├─ Output projection");
        let projected = self.out_proj.forward(&attn_out_tensor)?;

        // Residual connection
        vprintln!(
            "[layer::TransformerBlock::forward]   ├─ Residual connection 1 (input + attention)"
        );
        let x_attn_data: Vec<f32> = input
            .data
            .iter()
            .zip(&projected.data)
            .map(|(a, b)| a + b)
            .collect();
        let x_attn = Tensor::matrix(m, c, x_attn_data)?;
        if verbose::is_verbose() {
            let (vmin, vmax, vmean) = verbose::stats(&x_attn.data);
            vprintln!("[layer::TransformerBlock::forward]   │  post-residual-1: min={:.6}, max={:.6}, mean={:.6}", vmin, vmax, vmean);
            verbose::check_nan_inf(&x_attn.data, "TransformerBlock post-residual-1");
        }

        self.ffn_residual(&x_attn, m, c)
    }

    fn name(&self) -> String {
        format!(
            "TransformerBlock(heads={}, dim={}, hidden={})",
            self.num_heads,
            self.embedding_dim,
            self.hidden_dim()
        )
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
