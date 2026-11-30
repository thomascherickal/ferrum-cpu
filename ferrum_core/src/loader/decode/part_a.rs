use super::*;

/// Typed, error-reporting reads from a parsed GGUF.
pub(in super::super) struct GgufIn<'a>(pub(in super::super) &'a Gguf);

impl GgufIn<'_> {
    pub(in super::super) fn usize(&self, key: &str) -> Result<usize> {
        self.0
            .meta(key)
            .and_then(MetaValue::as_usize)
            .ok_or_else(|| bad(format!("GGUF key '{key}' missing or not an integer")))
    }
    pub(in super::super) fn str(&self, key: &str) -> Result<&str> {
        self.0
            .meta(key)
            .and_then(MetaValue::as_str)
            .ok_or_else(|| bad(format!("GGUF key '{key}' missing or not a string")))
    }
    pub(in super::super) fn f32(&self, key: &str) -> Result<f32> {
        self.0
            .meta(key)
            .and_then(MetaValue::as_f32)
            .ok_or_else(|| bad(format!("GGUF key '{key}' missing or not a number")))
    }
    pub(in super::super) fn array<T>(
        &self,
        key: &str,
        item: impl Fn(&MetaValue) -> Option<T>,
    ) -> Result<Vec<T>> {
        let m = self.0.meta(key);
        let n = m.and_then(MetaValue::array_len);
        n.and_then(|n| (0..n).map(|i| item(&m?.array_get(i)?)).collect())
            .ok_or_else(|| bad(format!("GGUF key '{key}' missing or of the wrong type")))
    }
    /// Tensor `name` dequantized to f32, after checking its GGML dims.
    pub(in super::super) fn tensor(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let t = self
            .0
            .tensor(name)
            .ok_or_else(|| bad(format!("missing tensor '{name}'")))?;
        if !t.dims.iter().copied().eq(dims.iter().map(|&d| d as u64)) {
            return Err(bad(format!(
                "tensor '{name}' has dims {:?}, expected {dims:?}",
                t.dims
            )));
        }
        self.0.dequantize(t)
    }
    pub(in super::super) fn vec(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        self.tensor(name, &[n])
    }
    pub(in super::super) fn rows(&self, name: &str, rows: usize, ne0: usize) -> Result<Vec<f32>> {
        self.tensor(name, &[ne0, rows])
    }
    /// Inverse of [`GgufOut::matrix`]: back to Ferrum's `[rows_in, cols_out]`.
    pub(in super::super) fn matrix(
        &self,
        name: &str,
        rows_in: usize,
        cols_out: usize,
    ) -> Result<Vec<f32>> {
        let g = self.rows(name, cols_out, rows_in)?;
        Ok(transpose_2d(&g, cols_out, rows_in))
    }
    pub(in super::super) fn linear(
        &self,
        w: &str,
        b: &str,
        rows_in: usize,
        cols_out: usize,
    ) -> Result<Linear> {
        Linear::new(
            rows_in,
            cols_out,
            self.matrix(w, rows_in, cols_out)?,
            self.vec(b, cols_out)?,
        )
    }
    pub(in super::super) fn layernorm(&self, g: &str, b: &str, d: usize) -> Result<LayerNorm> {
        LayerNorm::new(d, self.vec(g, d)?, self.vec(b, d)?)
    }
    /// `ferrum.normalizer`; absent (foreign file) or empty = identity.
    pub(in super::super) fn normalizer(&self) -> Result<Normalizer> {
        match self.0.meta("ferrum.normalizer").and_then(MetaValue::as_str) {
            None | Some("") => Ok(Normalizer {
                means: vec![],
                stds: vec![],
            }),
            Some(s) => Normalizer::decode(s),
        }
    }
}

/// Load a model written by `to_gguf`, or a foreign GPT-2 GGUF (e.g. one
/// converted by llama.cpp). Weights are dequantized to f32 in memory.
// ponytail: Q8_0/Q4_0 matrices are expanded to f32 (4×/8× the file's size in
// RAM); keep them packed once a Q8_0 kernel lands, if large models need it.
pub fn from_gguf(bytes: &[u8]) -> Result<(Sequential, Normalizer, ModelMetadata)> {
    from_gguf_vec(bytes.to_vec())
}
