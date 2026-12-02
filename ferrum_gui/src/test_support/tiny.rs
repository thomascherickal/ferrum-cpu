//! The tiny llama GGUF fixture: its shape and the ways a test breaks it.

/// A valid `llama` GGUF (gpt2-style tokenizer metadata, F32 weights,
/// deterministic values, context length 128) of the given size. Returns the
/// file's bytes. The default test size is `(8, 2, 2, 16, 32)`.
pub fn tiny_llama_gguf(
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    ffn: usize,
    vocab: usize,
) -> Vec<u8> {
    Tiny {
        dim,
        n_layers,
        n_heads,
        ffn,
        vocab,
        ..Tiny::default()
    }
    .build()
}

/// A tiny llama GGUF and the ways a test breaks it on purpose.
pub struct Tiny {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn: usize,
    /// Embedding rows (and output rows).
    pub vocab: usize,
    /// Tokenizer entries; `None` = as many as `vocab`, `Some(0)` = no tokenizer at all. More
    /// entries than rows makes a token id the weights cannot embed.
    pub tok_count: Option<usize>,
    /// `false`: a header that opens but has no tensors to load.
    pub with_tensors: bool,
    /// `tokenizer.chat_template`, when the file should look like an instruct model.
    pub chat_template: Option<&'static str>,
    /// Special pieces stored at the given token ids (e.g. `<|im_end|>`), so chat markers resolve.
    pub pieces: &'static [(usize, &'static str)],
    /// `tokenizer.ggml.add_bos_token`, when the file states it.
    pub add_bos: Option<bool>,
}

impl Default for Tiny {
    fn default() -> Self {
        Tiny {
            dim: 8,
            n_layers: 2,
            n_heads: 2,
            ffn: 16,
            vocab: 32,
            tok_count: None,
            with_tensors: true,
            chat_template: None,
            pieces: &[],
            add_bos: None,
        }
    }
}

impl Tiny {
    /// The file's bytes: the metadata, then (unless `with_tensors` is off) the F32 tensors.
    pub fn build(&self) -> Vec<u8> {
        let mut b = ferrum_core::GgufBuilder::new();
        self.write_meta(&mut b);
        if !self.with_tensors {
            return b.into_bytes();
        }
        self.write_tensors(&mut b);
        b.into_bytes()
    }
}
