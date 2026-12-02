use crate::token_model::TokenModel;
use crate::{js_val, TransformerSLMModel};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl TransformerSLMModel {
    /// Construct from GGUF bytes.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<TransformerSLMModel, JsValue> {
        Ok(Self(TokenModel::new(bytes).map_err(js_val)?))
    }

    /// Return model metadata JSON (vocab, context length, architecture details).
    pub fn metadata(&self) -> String {
        self.0.metadata()
    }

    /// Number of attention heads.
    pub fn num_heads(&self) -> usize {
        self.0.num_heads()
    }

    /// Vocabulary size (number of distinct tokens).
    pub fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    /// Context length (number of characters the model sees at once).
    pub fn context_len(&self) -> usize {
        self.0.context_len()
    }

    /// Number of Transformer blocks.
    pub fn num_layers(&self) -> usize {
        self.0.num_layers()
    }

    /// Run inference on a context of token indices.
    ///
    /// `context` must have exactly `context_len` elements (Float32Array of usize-as-f32).
    /// Returns a Float32Array of length `vocab_size` with next-token probabilities.
    pub fn predict_next(&self, context: &[f32]) -> Result<Vec<f32>, JsValue> {
        self.0.predict_next(context).map_err(js_val)
    }

    /// Reset the KV caches and prime them with a context of token IDs.
    ///
    /// After priming, call `predict_next_cached` to extend the sequence one
    /// token at a time at O(T) per token instead of re-running the full
    /// O(T²) context. Returns the next-token probabilities after the last
    /// context token (same as `predict_next` on the full context).
    pub fn prime(&mut self, context: &[f32]) -> Result<Vec<f32>, JsValue> {
        self.0.prime(context).map_err(js_val)
    }

    /// Feed one token through the KV-cached path and return the next-token
    /// probabilities. Requires a prior `prime()`. Errors when the cache is
    /// full (`context_len` positions) — re-`prime` with a fresh window then.
    pub fn predict_next_cached(&mut self, token_id: usize) -> Result<Vec<f32>, JsValue> {
        self.0.predict_next_cached(token_id).map_err(js_val)
    }

    /// Number of positions currently held in the KV caches.
    pub fn cached_len(&self) -> usize {
        self.0.cached_len()
    }

    /// Return the self-attention weights from the LAST Transformer block's last forward pass.
    ///
    /// Returns a flat Float32Array of shape [num_heads × context_len × context_len].
    /// For `num_heads=4` and `context_len=32`, this is 4096 floats.
    ///
    /// In JavaScript, index as: `attn[h * T * T + i * T + j]` where h=head, i=query pos, j=key pos.
    pub fn get_last_attention_weights(&self) -> Vec<f32> {
        self.0.get_last_attention_weights()
    }

    /// Sample a next token index from probabilities using temperature scaling.
    /// `probs` = output of `predict_next`. `temperature` = 1.0 is neutral.
    /// Lower temperature → more deterministic. Higher → more random.
    pub fn sample_from_probs(&self, probs: &[f32], temperature: f32, random_value: f32) -> usize {
        self.0.sample_from_probs(probs, temperature, random_value)
    }

    /// Compute Shannon entropy of a probability distribution (0 = certain, ln(V) = uniform).
    pub fn entropy(&self, probs: &[f32]) -> f32 {
        self.0.entropy(probs)
    }

    /// Return the top-k token indices sorted by probability (descending).
    pub fn top_k_indices(&self, probs: &[f32], k: usize) -> Vec<usize> {
        self.0.top_k_indices(probs, k)
    }
}
