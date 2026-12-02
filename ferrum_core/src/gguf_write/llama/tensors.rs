//! Tensor emission: the transpose, norms, 2-D weights and the quant plan.
use crate::gguf::GGML_F32;
use crate::gguf_write::blocks::encode_tensor;
use crate::gguf_write::builder::GgufBuilder;
use crate::gguf_write::quant::{plan_tensor_type, GgufQuant};
use crate::layer::Linear;

/// Transpose row-major `[rows, cols]` → `[cols, rows]`.
fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// A 1-D norm weight — always F32.
pub(super) fn add_norm(b: &mut GgufBuilder, name: &str, weight: &[f32]) {
    // encode_tensor(F32) is infallible for any length; unwrap is safe here.
    let bytes = encode_tensor(weight, GGML_F32).unwrap();
    b.tensor(name, &[weight.len() as u64], GGML_F32, bytes);
}

/// Emit a 2-D weight: Ferrum `[n_in, n_out]` → raw `[n_out, n_in]`, dims
/// `[n_in, n_out]`, quantized per policy.
pub(super) fn add_weight_2d(b: &mut GgufBuilder, name: &str, lin: &Linear, quant: GgufQuant) {
    let (n_in, n_out) = (lin.in_features(), lin.out_features());
    let w = lin.weight_f32(); // [n_in, n_out]
    let raw = transpose(&w, n_in, n_out); // [n_out, n_in]
    add_tensor(
        b,
        name,
        &raw,
        n_in,
        &[n_in as u64, n_out as u64],
        true,
        quant,
    );
}

/// Encode `raw` (already in GGUF byte order) as a tensor of `dims`, choosing the
/// type via `plan_tensor_type` on `block_axis` (= dims[0]). `plan_tensor_type` only picks a
/// block type when `block_axis` is a multiple of its block size and every caller passes the
/// fastest dim of `raw`, so the length is always block-aligned and encoding cannot fail.
pub(super) fn add_tensor(
    b: &mut GgufBuilder,
    name: &str,
    raw: &[f32],
    block_axis: usize,
    dims: &[u64],
    is_2d: bool,
    quant: GgufQuant,
) {
    let (ggml_type, fell_back) = plan_tensor_type(is_2d, block_axis, quant);
    if fell_back {
        vprintln!(
            "note: tensor '{name}' (axis {block_axis}) is not block-aligned for the chosen \
             quant; storing it as F16"
        );
    }
    // encode_tensor only fails on a ragged block length, which the plan above rules out.
    let bytes =
        encode_tensor(raw, ggml_type).expect("plan_tensor_type guarantees a block-aligned length");
    b.tensor(name, dims, ggml_type, bytes);
}
