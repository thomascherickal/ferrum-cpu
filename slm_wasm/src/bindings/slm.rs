use crate::text::{GenParams, TextSlm};
use crate::{js_err, Slm};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl Slm {
    /// Load a Ferrum GGUF text model from bytes.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<Slm, JsError> {
        Ok(Slm(TextSlm::from_bytes(bytes).map_err(js_err)?))
    }

    /// Model facts as JSON: `{"params","vocab","context","quant","tokenizer"}`.
    pub fn info(&self) -> String {
        self.0.info()
    }

    /// Token ids for `text`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsError> {
        self.0.encode(text).map_err(js_err)
    }

    /// Text for token ids.
    pub fn decode(&self, ids: &[u32]) -> Result<String, JsError> {
        self.0.decode(ids).map_err(js_err)
    }

    /// Generate up to `max_tokens` tokens after `prompt`; stops early at any `stop` string (not
    /// included) or the end-of-text token. `temperature` 0 is greedy, `top_k` 0 and `top_p` 1
    /// disable those filters, `repetition_penalty` 1 disables the penalty. `seed` fixes the draw.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        seed: u32,
        stop: Vec<String>,
    ) -> Result<String, JsError> {
        let p = GenParams::new(
            max_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            u64::from(seed),
            stop,
        )
        .map_err(js_err)?;
        self.0.generate(prompt, &p).map_err(js_err)
    }
}
