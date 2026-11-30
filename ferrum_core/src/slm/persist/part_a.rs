use super::*;

impl GenerativeSLM {
    /// Serialize the trained Generative SLM model to self-contained GGUF bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        vprintln!("[slm::GenerativeSLM::to_bytes] Serializing model...");
        let bytes = to_bytes(&self.model, &self.norm, &self.meta)?;
        vprintln!(
            "[slm::GenerativeSLM::to_bytes] Serialized to {} bytes",
            bytes.len()
        );
        Ok(bytes)
    }

    /// Serialize to Ferrum GGUF with int8-quantised weights (≈4× smaller files).
    pub fn to_bytes_quantized(&self) -> Result<Vec<u8>> {
        vprintln!("[slm::GenerativeSLM::to_bytes_quantized] Serializing quantized model...");
        let bytes = crate::loader::to_bytes_quantized(&self.model, &self.norm, &self.meta)?;
        vprintln!(
            "[slm::GenerativeSLM::to_bytes_quantized] Serialized to {} bytes",
            bytes.len()
        );
        Ok(bytes)
    }

    /// Serialize to Ferrum GGUF with **int4** weights (~8× smaller than f32). The
    /// recommended on-disk format for large (≥1B) models: files are ⅛ the
    /// size on disk (weights are dequantized to f32 on load).
    pub fn to_bytes_quantized_int4(&self) -> Result<Vec<u8>> {
        vprintln!("[slm::GenerativeSLM::to_bytes_quantized_int4] Serializing int4 model...");
        let bytes = crate::loader::to_bytes_quantized_int4(&self.model, &self.norm, &self.meta)?;
        vprintln!(
            "[slm::GenerativeSLM::to_bytes_quantized_int4] Serialized to {} bytes",
            bytes.len()
        );
        Ok(bytes)
    }

    /// Save the trained model to `model_path` as int8-quantized Ferrum GGUF
    /// (the default on-disk format — ≈4× smaller than f32). Parent
    /// directories are created as needed; the write is atomic (temp file + rename).
    pub fn save(&self, model_path: &str) -> Result<()> {
        let bytes = self.to_bytes_quantized()?;
        write_model(model_path, &bytes)?;
        vprintln!(
            "[slm::GenerativeSLM::save] Wrote {} bytes → {}",
            bytes.len(),
            model_path
        );
        Ok(())
    }

    /// Save as **int4** Ferrum GGUF (~8× smaller than f32; the matrices load back
    /// as f32). Note:
    /// for the small QAT-trained SLMs produced here, weights are int8-snapped
    /// during training, so [`GenerativeSLM::save`] (int8) is bit-faithful to the
    /// in-memory model whereas int4 adds extra quantization drift — int4 pays off
    /// where file size matters more than the last bit of small-model accuracy.
    pub fn save_int4(&self, model_path: &str) -> Result<()> {
        let bytes = self.to_bytes_quantized_int4()?;
        write_model(model_path, &bytes)?;
        vprintln!(
            "[slm::GenerativeSLM::save_int4] Wrote {} bytes → {}",
            bytes.len(),
            model_path
        );
        Ok(())
    }

    /// Save as full-precision (f32) Ferrum GGUF: exact weights, ≈4× the int8
    /// size. Parent directories are created as needed.
    pub fn save_f32(&self, model_path: &str) -> Result<()> {
        let bytes = self.to_bytes()?;
        write_model(model_path, &bytes)?;
        vprintln!(
            "[slm::GenerativeSLM::save_f32] Wrote {} bytes → {}",
            bytes.len(),
            model_path
        );
        Ok(())
    }

    /// Load a previously saved model (Ferrum GGUF) from `model_path`.
    pub fn load(model_path: &str) -> Result<Self> {
        Self::from_vec(std::fs::read(model_path)?)
    }
}
