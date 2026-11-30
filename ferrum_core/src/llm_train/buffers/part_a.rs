use super::*;

/// A weight+bias buffer mirroring one [`Linear`]. Used both for gradients (then
/// `w`/`b` hold dW/db) and for Adam moment buffers (then they hold m or v).
#[derive(Clone)]
pub(in super::super) struct LinBuf {
    pub(in super::super) w: Vec<f32>, // [in·out] row-major, like Linear::weight
    pub(in super::super) b: Vec<f32>, // [out], or empty when the layer has no real bias
}

impl LinBuf {
    pub(in super::super) fn zeros(lin: &Linear) -> Self {
        Self {
            w: vec![0.0; lin.in_features() * lin.out_features()],
            b: vec![
                0.0;
                if lin.has_bias() {
                    lin.out_features()
                } else {
                    0
                }
            ],
        }
    }
    pub(in super::super) fn clear(&mut self) {
        self.w.iter_mut().for_each(|x| *x = 0.0);
        self.b.iter_mut().for_each(|x| *x = 0.0);
    }
}

#[derive(Clone)]
pub(in super::super) struct BlockBuf {
    pub(in super::super) attn_norm: Vec<f32>,
    pub(in super::super) wq: LinBuf,
    pub(in super::super) wk: LinBuf,
    pub(in super::super) wv: LinBuf,
    pub(in super::super) wo: LinBuf,
    pub(in super::super) ffn_norm: Vec<f32>,
    pub(in super::super) gate: LinBuf,
    pub(in super::super) up: LinBuf,
    pub(in super::super) down: LinBuf,
}

/// One full set of buffers shaped like the model — gradients or an Adam moment.
#[derive(Clone)]
pub(in super::super) struct Buffers {
    pub(in super::super) tok_emb: Vec<f32>,
    pub(in super::super) blocks: Vec<BlockBuf>,
    pub(in super::super) final_norm: Vec<f32>,
    pub(in super::super) lm_head: LinBuf,
}
