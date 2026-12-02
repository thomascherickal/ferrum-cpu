//! Typed metadata reads and the RoPE scaling settings.
use crate::error::Result;
use crate::gguf::cursor::fmt;
use crate::gguf::Gguf;
use crate::llm::RopeScaling;

impl Gguf {
    pub(super) fn meta_usize(&self, key: &str) -> Result<usize> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| fmt(&format!("GGUF missing/invalid metadata '{key}'")))
    }

    pub(super) fn meta_opt_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| v.as_usize())
    }

    pub(super) fn meta_f32_or(&self, key: &str, default: f32) -> f32 {
        self.metadata
            .get(key)
            .and_then(|v| v.as_f32())
            .unwrap_or(default)
    }

    /// RoPE scaling as llama.cpp reads it: the `rope_freqs.weight` factors (Llama 3.x) and
    /// `linear` scaling (`{arch}.rope.scaling.factor`, legacy `{arch}.rope.scale_linear`; a
    /// factor with no type is linear, as in llama.cpp). Every other type (`yarn`, `longrope`,
    /// ...) and a non-1 `attn_factor` are refused: running them unscaled would be silently wrong.
    pub(super) fn rope_scaling(&self, arch: &str, rope_dim: usize) -> Result<RopeScaling> {
        let key = |k: &str| format!("{arch}.rope.{k}");
        let factor = self
            .metadata
            .get(&key("scaling.factor"))
            .or_else(|| self.metadata.get(&key("scale_linear")))
            .and_then(|v| v.as_f32());
        let ty = match self.metadata.get(&key("scaling.type")) {
            Some(v) => v
                .as_str()
                .ok_or_else(|| fmt(&format!("'{}' is not a string", key("scaling.type"))))?,
            None => "linear",
        };
        // llama.cpp: a factor of 0 (or none) means no scaling.
        let factor = factor.filter(|&f| f != 0.0).unwrap_or(1.0);
        let linear_factor = match ty {
            "linear" => factor,
            "none" if factor == 1.0 => 1.0,
            "none" => {
                return Err(fmt(&format!(
                    "'{}' is \"none\" but the scaling factor is {factor}",
                    key("scaling.type")
                )))
            }
            other => {
                return Err(fmt(&format!(
                    "RoPE scaling type '{other}' is not supported: Ferrum implements \
                     none, linear and rope_freqs.weight (yarn and longrope are refused)"
                )))
            }
        };
        let attn = self.meta_f32_or(&key("scaling.attn_factor"), 1.0);
        if attn != 1.0 {
            return Err(fmt(&format!(
                "RoPE scaling attn_factor {attn} is not supported (only 1.0)"
            )));
        }
        let freq_factors = match self.tensor("rope_freqs.weight") {
            Some(t) if t.dims != [(rope_dim / 2) as u64] => {
                return Err(fmt(&format!(
                    "rope_freqs.weight has dims {:?}, expected [{}] (rope_dim / 2)",
                    t.dims,
                    rope_dim / 2
                )))
            }
            Some(t) => self.dequantize(t)?,
            None => Vec::new(),
        };
        Ok(RopeScaling {
            freq_factors,
            linear_factor,
        })
    }
}
