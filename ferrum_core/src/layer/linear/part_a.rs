use super::*;

/// Fully-connected affine layer: y = x · W + b.
/// Weight shape: [in_features, out_features] — no transpose needed in forward.
///
/// The weights are held either as full f32 (`weight`) or, for inference of large
/// models, as an in-memory quantized matrix (`qweight`, int8/int4). When
/// `qweight` is `Some` the f32 `weight` is an empty placeholder — the whole
/// point of quantizing is to *not* keep the f32 copy resident — and the forward
/// pass runs the packed kernel ([`ops::qlinear`]) directly on the int8/int4
/// data. The two paths produce numerically equivalent results (within the
/// quantization error already baked in at save time).
#[derive(Clone, Debug)]
pub struct Linear {
    /// Weight matrix, shape `[in_features, out_features]`; an empty placeholder when quantized weights are held.
    pub weight: Tensor,
    /// Bias vector of length `out_features` (all zeros for a bias-free layer).
    pub bias: Tensor,
    pub(super) qweight: Option<Arc<QWeight>>,
    pub(super) in_f: usize,
    pub(super) out_f: usize,
    /// The zero `bias` only fills the shape: the layer has no bias parameters
    /// (the GPT-2 LM head), so it is not counted by `num_params`.
    pub(super) bias_free: bool,
    /// The weight is the transposed token embedding (a tied GPT-2 head): its
    /// values are not separate parameters, so `num_params` counts none of it.
    pub(super) tied: bool,
}
