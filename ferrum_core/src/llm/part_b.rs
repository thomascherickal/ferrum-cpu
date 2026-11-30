use super::*;

impl RopeScaling {
    /// The rotation angle of frequency `i` (base frequency `freq`) at `pos`. Shared
    /// by inference and the fine-tuning trainer, so both turn by the same angle.
    pub(crate) fn angle(&self, pos: usize, i: usize, freq: f32) -> f32 {
        let ff = self.freq_factors.get(i).copied().unwrap_or(1.0);
        pos as f32 * freq / ff * (1.0 / self.linear_factor)
    }

    /// Refuse factors that cannot rotate (wrong count, zero, negative, non-finite).
    pub(super) fn check(&self, rope_dim: usize) -> Result<()> {
        let n = self.freq_factors.len();
        if n != 0 && n != rope_dim / 2 {
            return Err(InferError::DimMismatch(format!(
                "rope_freqs.weight has {n} factors, expected rope_dim / 2 = {}",
                rope_dim / 2
            )));
        }
        let ok = |v: f32| v.is_finite() && v > 0.0;
        if !self.freq_factors.iter().all(|&v| ok(v)) || !ok(self.linear_factor) {
            return Err(InferError::DimMismatch(
                "RoPE scaling factors must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Apply RoPE in place to a `[n_heads · head_dim]` vector at sequence position
/// `pos`. Only the first `rope_dim` (≤ `head_dim`, even) channels of each head
/// are rotated; the rest pass through (partial-rotary models). `scaling` is the
/// file's frequency scaling ([`RopeScaling::default`] for none).
#[allow(clippy::too_many_arguments)]
pub fn apply_rope(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    base: f32,
    rope_type: RopeType,
    scaling: &RopeScaling,
) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let freq = (base as f64).powf(-2.0 * i as f64 / rope_dim as f64) as f32;
            let theta = scaling.angle(pos, i, freq);
            let (s, c) = theta.sin_cos();
            let (ia, ib) = match rope_type {
                RopeType::Norm => (off + 2 * i, off + 2 * i + 1),
                RopeType::Neox => (off + i, off + i + half),
            };
            let a = x[ia];
            let b = x[ib];
            x[ia] = a * c - b * s;
            x[ib] = a * s + b * c;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Grouped-query attention with RoPE and a KV cache
// ─────────────────────────────────────────────────────────────────────────────
/// Per-layer key/value cache: appended-to as tokens stream through.
#[derive(Clone, Debug, Default)]
pub struct KvLayer {
    /// `[len · kv_dim]` row-major (one `kv_dim`-wide row per cached position).
    pub(super) k: Vec<f32>,
    pub(super) v: Vec<f32>,
}

impl KvLayer {
    /// Drop all cached positions of this layer.
    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
    }
}
