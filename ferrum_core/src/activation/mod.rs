//! Activation functions as a serialisable enum.
use crate::error::Result;
use crate::ops;
use crate::tensor::Tensor;
use crate::verbose;

/// GELU, tanh approximation — identical to llama.cpp's `ggml_gelu`, so Ferrum
/// models run unchanged in llama.cpp's GPT-2 graph.
pub fn gelu(x: f32) -> f32 {
    const K: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh())
}

/// d/dx [`gelu`].
pub fn gelu_grad(x: f32) -> f32 {
    // tanh has saturated to exactly ±1 by |x| = 10 (so this is bit-identical),
    // and the polynomial below would overflow to 0·inf = NaN for huge |x|.
    if x.abs() >= 10.0 {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    const K: f32 = 0.797_884_6;
    let u = K * (x + 0.044715 * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * K * (1.0 + 3.0 * 0.044715 * x * x)
}

/// An element-wise (or, for `Softmax`, row-wise) nonlinearity of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// `x`, unchanged.
    Identity,
    /// `max(x, 0)`.
    ReLU,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
    /// `tanh(x)`.
    Tanh,
    /// Softmax over each row of a rank-2 tensor.
    Softmax,
    /// SiLU / swish: `x · sigmoid(x)`. The gate nonlinearity in SwiGLU FFNs
    /// (Llama / Qwen / Mistral).
    SiLU,
}

impl Activation {
    /// The activation applied to `input` (a new tensor of the same shape).
    pub fn apply(&self, input: &Tensor) -> Result<Tensor> {
        vprintln!("[activation::apply] {:?} on shape={:?}", self, input.shape);
        let result = match self {
            Activation::Identity => Ok(input.clone()),
            Activation::ReLU => Ok(input.map(|x| x.max(0.0))),
            Activation::Sigmoid => Ok(input.map(|x| 1.0 / (1.0 + (-x).exp()))),
            Activation::Tanh => Ok(input.map(|x| x.tanh())),
            Activation::Softmax => ops::softmax_rows(input),
            Activation::SiLU => Ok(input.map(|x| x / (1.0 + (-x).exp()))),
        }?;
        if verbose::is_verbose() {
            let (vmin, vmax, vmean) = verbose::stats(&result.data);
            vprintln!(
                "[activation::apply] {:?} output: min={:.6}, max={:.6}, mean={:.6}",
                self,
                vmin,
                vmax,
                vmean
            );
            verbose::check_nan_inf(&result.data, &format!("Activation::{:?}", self));
        }
        Ok(result)
    }

    /// The one-byte code stored in a model file; [`Activation::from_tag`] reverses it.
    pub fn tag(&self) -> u8 {
        match self {
            Activation::Identity => 0,
            Activation::ReLU => 1,
            Activation::Sigmoid => 2,
            Activation::Tanh => 3,
            Activation::Softmax => 4,
            Activation::SiLU => 5,
        }
    }

    /// The activation of a stored [`Activation::tag`], `None` for an unknown code.
    pub fn from_tag(t: u8) -> Option<Self> {
        match t {
            0 => Some(Activation::Identity),
            1 => Some(Activation::ReLU),
            2 => Some(Activation::Sigmoid),
            3 => Some(Activation::Tanh),
            4 => Some(Activation::Softmax),
            5 => Some(Activation::SiLU),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
