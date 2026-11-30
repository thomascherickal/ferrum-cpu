use super::*;

impl Linear {
    /// Build from a row-major `[in_f, out_f]` weight and an `out_f`-long bias; errors if the lengths do not match.
    pub fn new(in_f: usize, out_f: usize, weight: Vec<f32>, bias: Vec<f32>) -> Result<Self> {
        if bias.len() != out_f {
            return Err(InferError::DimMismatch(format!(
                "bias length {} ≠ out_features {out_f}",
                bias.len()
            )));
        }
        vprintln!(
            "[layer::Linear::new] in={}, out={}, weight_len={}, bias_len={}",
            in_f,
            out_f,
            weight.len(),
            bias.len()
        );
        Ok(Self {
            weight: Tensor::matrix(in_f, out_f, weight)?,
            bias: Tensor::vector(bias),
            qweight: None,
            in_f,
            out_f,
            bias_free: false,
            tied: false,
        })
    }

    /// A Linear with no bias parameters (the output is `x · W`), as the GPT-2
    /// LM head. Stores a zero bias to keep the forward path uniform.
    pub fn without_bias(in_f: usize, out_f: usize, weight: Vec<f32>) -> Result<Self> {
        let mut l = Self::new(in_f, out_f, weight, vec![0.0; out_f])?;
        l.bias_free = true;
        Ok(l)
    }

    /// Mark this layer as having no bias parameters: the zero `bias` only fills the
    /// shape (an imported GGUF projection whose file has no bias tensor). The
    /// fine-tune trainer then leaves it out of the trainable set, so a trained
    /// model stays exactly representable by the file it came from.
    pub fn into_bias_free(mut self) -> Self {
        self.bias_free = true;
        self
    }

    /// Whether the layer has real bias parameters (see [`Linear::into_bias_free`]).
    pub fn has_bias(&self) -> bool {
        !self.bias_free
    }

    /// A bias-free head whose weight is shared with the token embedding
    /// (weight tying). Behaves like [`Linear::without_bias`] but contributes no
    /// parameters, so `Sequential::num_params` counts the shared matrix once.
    pub fn tied_head(in_f: usize, out_f: usize, weight: Vec<f32>) -> Result<Self> {
        let mut l = Self::without_bias(in_f, out_f, weight)?;
        l.tied = true;
        Ok(l)
    }

    /// Build a Linear whose weights are kept **quantized in memory** (int8/int4).
    /// `qw` must be the `[in_f, out_f]` quantization of the weight matrix. No f32
    /// weight copy is retained.
    pub fn quantized(in_f: usize, out_f: usize, qw: QWeight, bias: Vec<f32>) -> Result<Self> {
        if bias.len() != out_f {
            return Err(InferError::DimMismatch(format!(
                "bias length {} ≠ out_features {out_f}",
                bias.len()
            )));
        }
        if qw.rows != in_f || qw.cols != out_f {
            return Err(InferError::DimMismatch(format!(
                "quantized weight [{},{}] ≠ Linear [{in_f},{out_f}]",
                qw.rows, qw.cols
            )));
        }
        vprintln!(
            "[layer::Linear::quantized] in={}, out={}, kind={:?}, resident={} bytes",
            in_f,
            out_f,
            qw.kind,
            qw.resident_bytes()
        );
        Ok(Self {
            weight: Tensor {
                shape: vec![0],
                data: vec![],
            },
            bias: Tensor::vector(bias),
            qweight: Some(Arc::new(qw)),
            in_f,
            out_f,
            bias_free: false,
            tied: false,
        })
    }
}
