//! Step 3 of the forward pass: causal multi-head self-attention.
use super::softmax::causal_softmax;
use super::TransformerBlock;
use crate::layer::matmul::{matmul_naive_helper, matmul_transpose_b_helper};
use crate::tensor::Tensor;
use crate::verbose;

impl TransformerBlock {
    /// Causal attention over every batch item and head; stores the attention
    /// maps in `last_attention` and returns the head outputs, flat `[m, c]`.
    pub(super) fn attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        dims: (usize, usize, usize, usize),
    ) -> Vec<f32> {
        let (m, c, b, t) = dims;
        // ── 3. Multi-Head Attention ──────────────────────────────────────────────
        vprintln!(
            "[layer::TransformerBlock::forward]   ├─ Multi-Head Attention ({} heads, head_dim={})",
            self.num_heads,
            self.embedding_dim / self.num_heads
        );
        let num_heads = self.num_heads;
        let head_dim = self.embedding_dim / num_heads;
        let head_scale = 1.0 / (head_dim as f32).sqrt();

        let mut attn_out = vec![0.0f32; m * c];
        let mut all_attns = vec![0.0f32; b * num_heads * t * t];

        for batch_idx in 0..b {
            for head_idx in 0..num_heads {
                // Extract Q, K, V for this head and batch item
                let mut q_head = vec![0.0f32; t * head_dim];
                let mut k_head = vec![0.0f32; t * head_dim];
                let mut v_head = vec![0.0f32; t * head_dim];

                for r in 0..t {
                    let src_row = batch_idx * t + r;
                    let head_start = head_idx * head_dim;
                    let src_idx = src_row * self.embedding_dim + head_start;
                    let dst_idx = r * head_dim;
                    q_head[dst_idx..dst_idx + head_dim]
                        .copy_from_slice(&q.data[src_idx..src_idx + head_dim]);
                    k_head[dst_idx..dst_idx + head_dim]
                        .copy_from_slice(&k.data[src_idx..src_idx + head_dim]);
                    v_head[dst_idx..dst_idx + head_dim]
                        .copy_from_slice(&v.data[src_idx..src_idx + head_dim]);
                }

                // Compute causal self-attention scores: S = Q * K^T
                let mut s = matmul_transpose_b_helper(&q_head, &k_head, t, t, head_dim);

                causal_softmax(&mut s, t, head_scale);

                if verbose::is_verbose() {
                    let (amin, amax, amean) = verbose::stats(&s);
                    vprintln!("[layer::TransformerBlock::forward]   │  batch[{}] head[{}]: attn_weights: min={:.6}, max={:.6}, mean={:.6}",
                        batch_idx, head_idx, amin, amax, amean);
                    verbose::check_nan_inf(
                        &s,
                        &format!(
                            "TransformerBlock attn_weights batch={} head={}",
                            batch_idx, head_idx
                        ),
                    );
                }

                // Store attention weights for visualization
                let attn_store_base = (batch_idx * num_heads + head_idx) * t * t;
                all_attns[attn_store_base..attn_store_base + t * t].copy_from_slice(&s);

                // Compute output of head: O = S * V
                let o = matmul_naive_helper(&s, &v_head, t, head_dim, t);

                // Copy output back to flat output matrix
                for r in 0..t {
                    let dst_row = batch_idx * t + r;
                    let head_start = head_idx * head_dim;
                    let dst_idx = dst_row * self.embedding_dim + head_start;
                    let src_idx = r * head_dim;
                    attn_out[dst_idx..dst_idx + head_dim]
                        .copy_from_slice(&o[src_idx..src_idx + head_dim]);
                }
            }
        }

        // Store attention maps
        self.last_attention.replace(all_attns);
        attn_out
    }
}
