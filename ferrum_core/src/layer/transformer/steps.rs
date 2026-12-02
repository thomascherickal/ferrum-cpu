//! Named steps of the forward pass: input checks and the FFN half.
use super::TransformerBlock;
use crate::error::{InferError, Result};
use crate::layer::Layer;
use crate::tensor::Tensor;
use crate::verbose;

impl TransformerBlock {
    /// Step 0 of `Layer::forward`: check the input shape; returns `(m, c, b, t)`.
    pub(super) fn check_input(&self, input: &Tensor) -> Result<(usize, usize, usize, usize)> {
        let (m, c) = input.matrix_dims()?;
        if c != self.embedding_dim {
            return Err(InferError::DimMismatch(format!(
                "TransformerBlock expects dim {}, got {}",
                self.embedding_dim, c
            )));
        }
        let t = self.context_len;
        if m % t != 0 {
            return Err(InferError::DimMismatch(format!(
                "Input rows {} must be divisible by context_len {}",
                m, t
            )));
        }
        let b = m / t;

        vprintln!(
            "[layer::TransformerBlock::forward] input=[{},{}], batch={}, ctx={}, heads={}, dim={}",
            m,
            c,
            b,
            t,
            self.num_heads,
            self.embedding_dim
        );
        Ok((m, c, b, t))
    }

    /// Step 4 of `Layer::forward`: LayerNorm 2, the GELU FFN and the second residual.
    pub(super) fn ffn_residual(&self, x_attn: &Tensor, m: usize, c: usize) -> Result<Tensor> {
        // ── 4. LayerNorm 2 & FFN ─────────────────────────────────────────────────
        vprintln!("[layer::TransformerBlock::forward]   ├─ LayerNorm2");
        let norm2 = self.ln2.forward(x_attn)?;

        vprintln!("[layer::TransformerBlock::forward]   ├─ FFN (in → hidden → out)");
        let ff1 = self.ffn1.forward(&norm2)?;
        // GELU
        let ffn_hidden = ff1.map(crate::activation::gelu);
        if verbose::is_verbose() {
            let zeros = ffn_hidden.data.iter().filter(|&&v| v == 0.0).count();
            vprintln!(
                "[layer::TransformerBlock::forward]   │  FFN GELU: {}/{} exact zeros ({:.1}%)",
                zeros,
                ffn_hidden.data.len(),
                100.0 * zeros as f32 / ffn_hidden.data.len() as f32
            );
        }
        let ff2 = self.ffn2.forward(&ffn_hidden)?;

        // Residual connection
        vprintln!("[layer::TransformerBlock::forward]   └─ Residual connection 2 (attn + ffn)");
        let out_data: Vec<f32> = x_attn
            .data
            .iter()
            .zip(&ff2.data)
            .map(|(a, b)| a + b)
            .collect();
        if verbose::is_verbose() {
            let (vmin, vmax, vmean) = verbose::stats(&out_data);
            vprintln!("[layer::TransformerBlock::forward]   Final output: min={:.6}, max={:.6}, mean={:.6}", vmin, vmax, vmean);
            verbose::check_nan_inf(&out_data, "TransformerBlock final output");
        }
        Tensor::matrix(m, c, out_data)
    }
}
