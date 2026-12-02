//! The tiny llama GGUF's metadata: the llama hyperparameters and the tokenizer.

use super::Tiny;
use ferrum_core::{GgufBuilder, MetaValue};

impl Tiny {
    pub(super) fn write_meta(&self, b: &mut GgufBuilder) {
        let Tiny {
            dim,
            n_layers,
            n_heads,
            ffn,
            vocab,
            ..
        } = *self;
        let tok_count = self.tok_count.unwrap_or(vocab);
        b.meta("general.architecture", MetaValue::String("llama".into()));
        b.meta("llama.embedding_length", MetaValue::U32(dim as u32));
        b.meta("llama.block_count", MetaValue::U32(n_layers as u32));
        b.meta("llama.attention.head_count", MetaValue::U32(n_heads as u32));
        b.meta(
            "llama.attention.head_count_kv",
            MetaValue::U32(n_heads as u32),
        );
        b.meta("llama.feed_forward_length", MetaValue::U32(ffn as u32));
        b.meta("llama.context_length", MetaValue::U32(128));
        b.meta(
            "llama.attention.layer_norm_rms_epsilon",
            MetaValue::F32(1e-5),
        );
        if tok_count > 0 {
            self.write_tokenizer(b, tok_count);
        }
    }

    fn write_tokenizer(&self, b: &mut GgufBuilder, tok_count: usize) {
        b.meta("tokenizer.ggml.model", MetaValue::String("gpt2".into()));
        // A usable tokenizer: single-character tokens for "hi abcdefg" first, filler after,
        // no merges, BOS = 0, EOS = 9 (so text fine-tuning and prompts work on the fixture).
        let chars = ["h", "i", " ", "a", "b", "c", "d", "e", "f", "g"];
        let piece = |i: usize| match self.pieces.iter().find(|(id, _)| *id == i) {
            Some((_, p)) => p.to_string(),
            None => chars.get(i).map_or(format!("t{i}"), |c| c.to_string()),
        };
        b.meta(
            "tokenizer.ggml.tokens",
            MetaValue::Array(
                (0..tok_count)
                    .map(|i| MetaValue::String(piece(i)))
                    .collect(),
            ),
        );
        b.meta("tokenizer.ggml.merges", MetaValue::Array(vec![]));
        b.meta("tokenizer.ggml.bos_token_id", MetaValue::U32(0));
        b.meta("tokenizer.ggml.eos_token_id", MetaValue::U32(9));
        if let Some(f) = self.add_bos {
            b.meta("tokenizer.ggml.add_bos_token", MetaValue::Bool(f));
        }
        if let Some(t) = self.chat_template {
            b.meta("tokenizer.chat_template", MetaValue::String(t.into()));
        }
    }
}
