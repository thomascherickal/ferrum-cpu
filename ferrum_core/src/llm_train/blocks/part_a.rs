pub(in super::super) struct AttnCache {
    pub(in super::super) xn: Vec<f32>, // [seq, dim] projection input (= rmsnorm1 output)
    pub(in super::super) q: Vec<f32>,  // [seq, q_dim] RoPE'd queries
    pub(in super::super) k: Vec<f32>,  // [seq, kv_dim] RoPE'd keys
    pub(in super::super) v: Vec<f32>,  // [seq, kv_dim] values
    pub(in super::super) ctx: Vec<f32>, // [seq, q_dim] attention context (wo input)
    pub(in super::super) probs: Vec<Vec<f32>>, // [seq*n_heads] softmax weights, entry (t,h) has len t+1
}

pub(in super::super) struct FfnCache {
    pub(in super::super) xn: Vec<f32>, // [seq, dim] FFN input (= rmsnorm2 output)
    pub(in super::super) g: Vec<f32>,  // [seq, ffn] gate pre-activation
    pub(in super::super) u: Vec<f32>,  // [seq, ffn] up
    pub(in super::super) h: Vec<f32>,  // [seq, ffn] down input: silu(g)·u, post-dropout when active
    /// Inverted-dropout mask×scale applied to the hidden, present only when
    /// dropout was active for this forward; `None` means no dropout.
    pub(in super::super) mask: Option<Vec<f32>>,
}

pub(in super::super) struct BlockCache {
    pub(in super::super) x: Vec<f32>,      // [seq, dim] block input
    pub(in super::super) n1_inv: Vec<f32>, // [seq]
    pub(in super::super) attn: AttnCache,
    pub(in super::super) h: Vec<f32>, // [seq, dim] x + attn output
    pub(in super::super) n2_inv: Vec<f32>, // [seq]
    pub(in super::super) ffn: FfnCache,
}

pub(in super::super) struct FwdCache {
    pub(in super::super) blocks: Vec<BlockCache>,
    pub(in super::super) xfinal: Vec<f32>, // [seq, dim] last block output (final-norm input)
    pub(in super::super) nf_inv: Vec<f32>, // [seq]
    pub(in super::super) xn: Vec<f32>,     // [seq, dim] final-norm output (lm_head input)
    pub(in super::super) logits: Vec<f32>, // [seq, vocab]
}
