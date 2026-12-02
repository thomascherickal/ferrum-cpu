//! Verbose trace of the Q/K/V projections.
use crate::tensor::Tensor;
use crate::verbose;

/// Print Q/K/V stats and check them for NaN/Inf when verbose is on.
pub(super) fn trace_qkv(q: &Tensor, k: &Tensor, v: &Tensor) {
    if verbose::is_verbose() {
        let (qmin, qmax, qmean) = verbose::stats(&q.data);
        let (kmin, kmax, kmean) = verbose::stats(&k.data);
        let (vmin, vmax, vmean) = verbose::stats(&v.data);
        vprintln!(
            "[layer::TransformerBlock::forward]   │  Q: min={:.6}, max={:.6}, mean={:.6}",
            qmin,
            qmax,
            qmean
        );
        vprintln!(
            "[layer::TransformerBlock::forward]   │  K: min={:.6}, max={:.6}, mean={:.6}",
            kmin,
            kmax,
            kmean
        );
        vprintln!(
            "[layer::TransformerBlock::forward]   │  V: min={:.6}, max={:.6}, mean={:.6}",
            vmin,
            vmax,
            vmean
        );
        verbose::check_nan_inf(&q.data, "TransformerBlock Q");
        verbose::check_nan_inf(&k.data, "TransformerBlock K");
        verbose::check_nan_inf(&v.data, "TransformerBlock V");
    }
}
