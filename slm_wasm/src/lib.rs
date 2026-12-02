//! WASM bindings for ferrum Transformer SLMs.
//!
//! `TransformerSLMModel` loads a GGUF transformer SLM and exposes next-token
//! prediction (full forward or KV-cached), sampling helpers, and the last
//! attention map for visualization — so a trained model runs in any browser.
//!
//! `Slm` is the text API: encode, decode, generate and score with the same tokenizer and sampler
//! as the CLI, for BPE and character-level models. Its logic lives in `text.rs` so it is tested
//! natively.

#![forbid(unsafe_code)]

mod bindings;
mod text;
mod token_model;

#[cfg(test)]
mod test_support;

use text::TextSlm;
use token_model::TokenModel;
use wasm_bindgen::prelude::*;

/// A text model in the browser: `new Slm(bytes)`, then `encode`, `decode`, `generate`, `score`.
///
/// ```js
/// const bytes = new Uint8Array(await (await fetch('model.gguf')).arrayBuffer());
/// const slm = new Slm(bytes);
/// const info = JSON.parse(slm.info());   // { params, vocab, context, quant, tokenizer }
/// const ids = slm.encode('the cat');     // Uint32Array
/// const text = slm.decode(ids);          // 'the cat'
/// const out = slm.generate('the cat', 40, 0.8, 0, 1.0, 1.0, 42, ['\n']);
/// const logp = slm.score('the cat sat'); // rolling log-probability
///
/// // Streaming: pull the text piece by piece (run it in a Web Worker, see demo/worker.js).
/// slm.start('the cat', 40, 0.8, 0, 1.0, 1.0, 42, []);  // same arguments as generate
/// for (let c; (c = slm.next_chunk()) !== undefined; ) console.log(c);
/// slm.cancel();                          // abandon a generation early
/// ```
///
/// `generate` returns only the continuation (the prompt is not repeated) and equals
/// `train_transformer generate <model> <prompt> --max-tokens N --temp T --top-k K --top-p P
/// --repetition-penalty R --gen-seed SEED --stop S` minus the prompt. Errors are thrown as
/// JavaScript `Error`s.
/// Core errors are strings; the browser sees them as `Error`s.
fn js_err(e: String) -> JsError {
    JsError::new(&e)
}

#[wasm_bindgen]
pub struct Slm(TextSlm);

/// Edge Small Language Model — causal Transformer running in WASM.
///
/// JavaScript usage:
/// ```js
/// const resp = await fetch('model.gguf');
/// const bytes = new Uint8Array(await resp.arrayBuffer());
/// const slm = new TransformerSLMModel(bytes);
///
/// const meta = JSON.parse(slm.metadata());
/// const vocab = meta.class_names;           // idx → char mapping
/// const contextLen = meta.input_dim;
///
/// // Feed a context of integer token IDs
/// const context = new Float32Array([12, 5, 3, ...]);
/// const probs = slm.predict_next(context);  // Float32Array length vocab_size
///
/// // After inference, read attention weights for visualization
/// const attn = slm.get_last_attention_weights(); // Float32Array [heads × T × T]
/// const numHeads = slm.num_heads();
/// const contextLength = slm.context_len();
/// ```
#[wasm_bindgen]
pub struct TransformerSLMModel(TokenModel);

fn js_val(e: String) -> JsValue {
    JsValue::from_str(&e)
}
