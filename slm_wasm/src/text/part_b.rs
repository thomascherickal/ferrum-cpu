use super::*;

impl TextSlm {
    /// Load a Ferrum GGUF (a `gpt2` or `ferrum` text model) from bytes. No file system.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let slm = GenerativeSLM::from_bytes(bytes).map_err(|e| e.to_string())?;
        if slm.meta.task != TaskType::TransformerSLM {
            return Err(format!(
                "not a text model (task {:?}); expected a Ferrum transformer SLM",
                slm.meta.task
            ));
        }
        // ponytail: `from_bytes` above parsed these same bytes, so this cannot fail.
        let quant = ferrum_core::gguf_quant(bytes).unwrap_or_default();
        let state = &slm.meta.tokenizer_state;
        let tok = if state.is_empty() {
            None
        } else {
            // ponytail: the loader above already parsed this state, so `.ok()` never drops an error.
            ByteBpeTokenizer::from_state(state).ok()
        };
        Ok(Self {
            slm,
            quant,
            tok,
            run: None,
            tokens: 0,
        })
    }

    /// `{"params":N,"vocab":N,"context":N,"quant":"int8","tokenizer":"bpe"}` (`"char"` for a
    /// character-level model).
    pub fn info(&self) -> String {
        let m = &self.slm.meta;
        format!(
            "{{\"params\":{},\"vocab\":{},\"context\":{},\"quant\":\"{}\",\"tokenizer\":\"{}\"}}",
            self.slm.model.num_params(),
            m.output_dim,
            m.input_dim,
            self.quant,
            if self.tok.is_some() { "bpe" } else { "char" }
        )
    }

    /// Token ids for `text` (a character outside a character-level vocabulary is an error).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let ids = self.slm.encode_text(text).map_err(|e| e.to_string())?;
        Ok(ids.into_iter().map(|i| i as u32).collect())
    }

    /// Text for token ids; ids outside the vocabulary and special tokens vanish.
    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        let ids: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        if let Some(tok) = &self.tok {
            return Ok(tok.decode(&ids));
        }
        Ok(ids
            .iter()
            .filter_map(|&i| self.slm.meta.class_names.get(i))
            .map(|hex| hex_to_char(hex))
            .collect())
    }

    /// The continuation of `prompt` (the prompt itself is not repeated), exactly what
    /// `train_transformer generate --max-tokens N --stop S ... --gen-seed SEED` prints after the
    /// prompt.
    pub fn generate(&self, prompt: &str, p: &GenParams) -> Result<String, String> {
        let mut rng = Rng::new(p.seed);
        self.slm
            .generate_tokens(prompt, p.max_tokens, &p.stop, &p.sampling, &mut rng)
            .map(|g| g.text)
            .map_err(|e| e.to_string())
    }

    /// Begin a generation that is pulled with [`TextSlm::next_chunk`]; the chunks add up to what
    /// [`TextSlm::generate`] returns for the same arguments. Replaces any generation in progress.
    pub fn start(&mut self, prompt: &str, p: &GenParams) -> Result<(), String> {
        self.run = None;
        self.tokens = 0;
        let stream = self
            .slm
            .token_stream(prompt, p.max_tokens, &p.stop, &p.sampling)
            .map_err(|e| e.to_string())?;
        self.run = Some((stream, Rng::new(p.seed)));
        Ok(())
    }
}
