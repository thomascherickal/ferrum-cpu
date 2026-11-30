use super::*;

impl GenerativeSLM {
    /// Load the model from `model_path` if it exists; otherwise train a
    /// transformer SLM on `corpus` with `cfg` (QAT, int8), save it to
    /// `model_path`, and return it.
    ///
    /// The returned `bool` is `true` when the model was loaded from disk
    /// (no training happened) and `false` when it was freshly trained.
    pub fn load_or_train<F>(
        model_path: &str,
        corpus: &str,
        cfg: &TransformerConfig,
        rng: &mut Rng,
        progress_callback: F,
    ) -> Result<(Self, bool)>
    where
        F: FnMut(usize, f32),
    {
        if std::path::Path::new(model_path).exists() {
            vprintln!(
                "[slm::load_or_train] Found {} — loading instead of retraining",
                model_path
            );
            return Ok((Self::load(model_path)?, true));
        }
        let slm = Self::train_transformer_config(corpus, cfg, rng, progress_callback)?;
        slm.save(model_path)?;
        Ok((slm, false))
    }

    /// Load a trained Generative SLM model from self-contained GGUF bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_vec(bytes.to_vec())
    }

    /// [`GenerativeSLM::from_bytes`] taking ownership of the bytes: the file is
    /// parsed in place instead of copied ([`GenerativeSLM::load`] uses this).
    pub fn from_vec(bytes: Vec<u8>) -> Result<Self> {
        vprintln!(
            "[slm::GenerativeSLM::from_bytes] Deserializing from {} bytes...",
            bytes.len()
        );
        let (model, norm, meta) = from_vec(bytes)?;
        crate::loader::check_slm_consistency(&model, &meta)?;
        vprintln!(
            "[slm::GenerativeSLM::from_bytes] Loaded: {} layers, input_dim={}, output_dim={}",
            model.len(),
            meta.input_dim,
            meta.output_dim
        );
        Ok(Self {
            model,
            norm,
            meta,
            tokenizer: TokenizerCache::default(),
        })
    }
}

/// Create the parent directories of `model_path`, then write `bytes` atomically.
pub(super) fn write_model(model_path: &str, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = std::path::Path::new(model_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    crate::fs_atomic::atomic_write(model_path, bytes)
}
