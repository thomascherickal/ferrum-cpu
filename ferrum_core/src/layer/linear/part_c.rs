use super::*;

impl Linear {
    /// Convert an f32 Linear into a quantized one in place, dropping the f32
    /// weight. Returns `self` for chaining. No-op if already quantized.
    pub fn quantize(mut self, kind: QKind) -> Self {
        if self.qweight.is_none() {
            let qw = QWeight::from_f32(&self.weight.data, self.in_f, self.out_f, kind);
            self.weight = Tensor {
                shape: vec![0],
                data: vec![],
            };
            self.qweight = Some(Arc::new(qw));
        }
        self
    }

    /// The in-memory quantized weight, if this Linear holds one.
    pub fn qweight(&self) -> Option<&QWeight> {
        self.qweight.as_deref()
    }

    /// The weight matrix as row-major f32, dequantizing from `qweight` if the
    /// f32 copy was dropped. Used by serialization (not the hot path).
    pub fn weight_f32(&self) -> Vec<f32> {
        match &self.qweight {
            Some(qw) => qw.to_f32(),
            None => self.weight.data.clone(),
        }
    }

    /// Input width of the layer.
    pub fn in_features(&self) -> usize {
        self.in_f
    }

    /// Output width of the layer.
    pub fn out_features(&self) -> usize {
        self.out_f
    }
}

impl Layer for Linear {
    fn num_params(&self) -> usize {
        if self.tied {
            return 0;
        }
        self.in_f * self.out_f + if self.bias_free { 0 } else { self.bias.numel() }
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let (_, cols) = input.matrix_dims()?;
        if cols != self.in_f {
            return Err(InferError::DimMismatch(format!(
                "Linear expects width {}, got {cols}",
                self.in_f
            )));
        }
        vprintln!(
            "[layer::Linear::forward] input={:?}, weight=[{},{}]",
            input.shape,
            self.in_f,
            self.out_f
        );
        let result = match &self.qweight {
            Some(qw) => ops::qlinear(input, qw, &self.bias.data)?,
            None => ops::linear_forward(input, &self.weight, &self.bias.data)?,
        };
        if verbose::is_verbose() {
            let (vmin, vmax, vmean) = verbose::stats(&result.data);
            vprintln!(
                "[layer::Linear::forward]   output={:?}, stats: min={:.6}, max={:.6}, mean={:.6}",
                result.shape,
                vmin,
                vmax,
                vmean
            );
            verbose::check_nan_inf(
                &result.data,
                &format!("Linear({}→{}) output", self.in_f, self.out_f),
            );
        }
        Ok(result)
    }
    fn name(&self) -> String {
        format!("Linear({}→{})", self.in_f, self.out_f)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
