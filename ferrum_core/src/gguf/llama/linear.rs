//! Importing weight tensors as Ferrum `Linear` layers.
use super::transpose_2d;
use crate::error::Result;
use crate::gguf::cursor::fmt;
use crate::gguf::Gguf;
use crate::layer::Linear;
use crate::quant::{QKind, QWeight};

/// A `[n_in, n_out]` [`Linear`] from f32 weights, packed to `prec` when given.
pub(super) fn make_linear(
    n_in: usize,
    n_out: usize,
    w: Vec<f32>,
    bias: Vec<f32>,
    prec: Option<QKind>,
) -> Result<Linear> {
    match prec {
        Some(kind) => {
            Linear::quantized(n_in, n_out, QWeight::from_f32(&w, n_in, n_out, kind), bias)
        }
        None => Linear::new(n_in, n_out, w, bias),
    }
}

impl Gguf {
    pub(super) fn dequant_named(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensor(name)
            .ok_or_else(|| fmt(&format!("GGUF tensor '{name}' not found")))?;
        self.dequantize(t)
    }

    /// Import a 2-D weight tensor as a Ferrum [`Linear`], transposing GGUF's
    /// `[n_out, n_in]` storage into Ferrum's `[n_in, n_out]`. With `prec =
    /// Some(kind)` the matrix is packed to in-memory int4/int8; with `prec =
    /// None` it is kept full **f32** — the precision-preserving import (G-Q) that
    /// avoids re-quantizing an already-quantized GGUF onto Ferrum's coarser
    /// per-row grid, at the cost of resident RAM. An optional bias is loaded if
    /// present. The tensor must be exactly `[n_in, n_out]` (the shape the
    /// metadata implies), checked before anything is allocated, which ties
    /// every metadata dim the model later sizes buffers by to real weights.
    pub(super) fn linear_from(
        &self,
        name: &str,
        bias_name: Option<&str>,
        prec: Option<QKind>,
        n_in: usize,
        n_out: usize,
    ) -> Result<Linear> {
        let t = self
            .tensor(name)
            .ok_or_else(|| fmt(&format!("GGUF tensor '{name}' not found")))?
            .clone();
        if t.dims != [n_in as u64, n_out as u64] {
            return Err(fmt(&format!(
                "tensor '{name}' has dims {:?}, expected [{n_in}, {n_out}] from the metadata",
                t.dims
            )));
        }
        let flat = self.dequantize(&t)?; // row-major [n_out, n_in]
        let w = transpose_2d(&flat, n_out, n_in); // → [n_in, n_out]
        let bias = bias_name.and_then(|b| self.tensor(b)).cloned();
        let has_bias = bias.is_some();
        let bias = match bias {
            Some(bt) => self.dequantize(&bt)?,
            None => vec![0.0; n_out],
        };
        if bias.len() != n_out {
            return Err(fmt(&format!("bias for '{name}' has wrong length")));
        }
        let lin = make_linear(n_in, n_out, w, bias, prec)?;
        // No bias tensor in the file: the zero bias is a placeholder, never a parameter.
        Ok(if has_bias { lin } else { lin.into_bias_free() })
    }
}
