use super::*;

impl Buffers {
    pub(in super::super) fn slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = vec![&mut self.tok_emb];
        for b in &mut self.blocks {
            v.push(&mut b.attn_norm);
            v.push(&mut b.wq.w);
            v.push(&mut b.wq.b);
            v.push(&mut b.wk.w);
            v.push(&mut b.wk.b);
            v.push(&mut b.wv.w);
            v.push(&mut b.wv.b);
            v.push(&mut b.wo.w);
            v.push(&mut b.wo.b);
            v.push(&mut b.ffn_norm);
            v.push(&mut b.gate.w);
            v.push(&mut b.gate.b);
            v.push(&mut b.up.w);
            v.push(&mut b.up.b);
            v.push(&mut b.down.w);
            v.push(&mut b.down.b);
        }
        v.push(&mut self.final_norm);
        v.push(&mut self.lm_head.w);
        v.push(&mut self.lm_head.b);
        v
    }

    pub(in super::super) fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for s in self.slices() {
            out.extend_from_slice(s);
        }
        out
    }

    /// Overwrite from a flat vector in canonical order. Panics on length mismatch.
    pub(in super::super) fn load_flat(&mut self, flat: &[f32]) {
        let mut off = 0usize;
        for s in self.slices_mut() {
            let n = s.len();
            s.copy_from_slice(&flat[off..off + n]);
            off += n;
        }
        debug_assert_eq!(off, flat.len(), "load_flat: length mismatch");
    }

    /// Add another buffer set in place (`self += other`).
    pub(in super::super) fn add_assign_flat(&mut self, flat: &[f32]) {
        let mut off = 0usize;
        for s in self.slices_mut() {
            let n = s.len();
            for (a, b) in s.iter_mut().zip(&flat[off..off + n]) {
                *a += *b;
            }
            off += n;
        }
    }

    /// Scale every element (`self *= k`).
    pub(in super::super) fn scale(&mut self, k: f32) {
        for s in self.slices_mut() {
            for x in s.iter_mut() {
                *x *= k;
            }
        }
    }
}
