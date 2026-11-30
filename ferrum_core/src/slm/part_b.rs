use super::*;

impl GenerativeSLM {
    /// The BPE tokenizer for this model (`None` for character-level models),
    /// parsed from `meta.tokenizer_state` on first use and shared afterwards.
    pub(super) fn bpe(&self) -> Result<Option<Arc<ByteBpeTokenizer>>> {
        let state = &self.meta.tokenizer_state;
        if state.is_empty() {
            return Ok(None);
        }
        let mut slot = self.tokenizer.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((built_from, tok)) = slot.as_ref() {
            if built_from == state {
                return Ok(Some(Arc::clone(tok)));
            }
        }
        let tok = Arc::new(ByteBpeTokenizer::from_state(state)?);
        *slot = Some((state.clone(), Arc::clone(&tok)));
        Ok(Some(tok))
    }

    /// Construct a new instance manually from sequential layers, normalizer, and metadata.
    pub fn new(model: Sequential, norm: Normalizer, meta: ModelMetadata) -> Self {
        vprintln!(
            "[slm::GenerativeSLM::new] Creating SLM with {} layers, input_dim={}, output_dim={}",
            model.len(),
            meta.input_dim,
            meta.output_dim
        );
        Self {
            model,
            norm,
            meta,
            tokenizer: TokenizerCache::default(),
        }
    }

    /// The conditioning token placed before the first scored or generated
    /// token: the tokenizer's EOS id when it has one (document boundary), else 0.
    pub fn bos_id(&self) -> usize {
        self.bpe()
            .ok()
            .flatten()
            .and_then(|t| t.eos_id())
            .unwrap_or(0)
    }

    /// Token ids for `text`. BPE models use the document-aware encoder;
    /// character-level models map each char (CR dropped) and error on a char
    /// outside the model vocabulary instead of silently using id 0.
    pub fn encode_text(&self, text: &str) -> Result<Vec<usize>> {
        if let Some(tok) = self.bpe()? {
            return Ok(tok.encode_docs(text));
        }
        self.require_token_id_model()?;
        let index: std::collections::HashMap<&str, usize> = self
            .meta
            .class_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        text.chars()
            .filter(|&c| c != '\r')
            .map(|ch| {
                index.get(char_to_hex(ch).as_str()).copied().ok_or_else(|| {
                    InferError::DimMismatch(format!(
                        "character {ch:?} is not in the model vocabulary"
                    ))
                })
            })
            .collect()
    }

    /// Error unless this is a token-ID model (`TaskType::TransformerSLM`).
    /// Legacy one-hot MLP SLM files (flattened one-hot input) are no longer
    /// supported for generation or evaluation.
    pub(super) fn require_token_id_model(&self) -> Result<()> {
        if self.meta.task == TaskType::TransformerSLM {
            Ok(())
        } else {
            Err(InferError::DimMismatch(format!(
                "not a token-ID SLM (task {:?}); legacy one-hot MLP models are not supported",
                self.meta.task
            )))
        }
    }
}
