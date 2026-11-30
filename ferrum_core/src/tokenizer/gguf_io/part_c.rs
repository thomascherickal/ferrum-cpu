use super::*;

impl ByteBpeTokenizer {
    /// Read a [`to_gguf_bytes`](Self::to_gguf_bytes) file. The state string is
    /// authoritative and is cross-checked against the vocab arrays; a file
    /// without it is rebuilt from the arrays alone. The pre-GGUF text form is
    /// rejected with a pointed error.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |m: String| InferError::Format(m);
        if bytes.len() < 4 {
            return Err(bad("empty or truncated tokenizer file".into()));
        }
        if !bytes.starts_with(b"GGUF") {
            return Err(bad(
                "old tokenizer file (pre-GGUF); delete it to retrain the tokenizer".into(),
            ));
        }
        let g = Gguf::parse(bytes.to_vec())?;
        if g.architecture() != Some("ferrum-tokenizer") {
            return Err(bad(format!(
                "not a ferrum-tokenizer file (general.architecture = {:?})",
                g.architecture()
            )));
        }
        let array = |key: &str| match g.meta(key) {
            Some(MetaValue::Array(a)) => Ok(a),
            _ => Err(bad(format!(
                "tokenizer file key '{key}' missing or not an array"
            ))),
        };
        let strings = |key: &str| -> Result<Vec<String>> {
            // The reader yields `Array` only for string arrays (numbers become `Nums`, nested
            // arrays are rejected at parse), so every element is a string here.
            Ok(array(key)?
                .iter()
                .filter_map(MetaValue::as_str)
                .map(str::to_string)
                .collect())
        };
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types: Vec<i32> = match g.meta("tokenizer.ggml.token_type") {
            Some(MetaValue::Nums(NumArray::I32(v))) => v.clone(),
            Some(MetaValue::Array(a)) if a.is_empty() => Vec::new(),
            Some(MetaValue::Array(_) | MetaValue::Nums(_)) => {
                return Err(bad("tokenizer file token_type is not an i32 array".into()))
            }
            _ => {
                return Err(bad(
                    "tokenizer file key 'tokenizer.ggml.token_type' missing or not an array".into(),
                ))
            }
        };
        let Some(state) = g.meta("tokenizer.ferrum.state").and_then(MetaValue::as_str) else {
            return Self::from_gguf_vocab(&tokens, &merges, &types);
        };
        let tok = Self::from_state(state)?;
        if tok.gguf_tokens() != tokens
            || tok.gguf_merges() != merges
            || tok.gguf_token_types() != types
        {
            return Err(bad(
                "tokenizer file is corrupt: tokenizer.ferrum.state and the tokenizer.ggml.* arrays disagree"
                    .into(),
            ));
        }
        Ok(tok)
    }
}
